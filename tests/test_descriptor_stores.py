# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""No store is left out of a build's descriptors, or recorded under another name (#384)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest

from dynamic_call_tree_resolution.cli import descriptors
from dynamic_call_tree_resolution.gcc_dumps import DUMP_FLAG, dump_descriptors
from tests.dumped_builds import build_units, dumped_build, written_source
from tests.toolchains import FIXTURES, host_cc

if TYPE_CHECKING:
	from pathlib import Path

_DUMPED: Final = ("-O2", "-g", DUMP_FLAG)
_STORE: Final = (
	"struct ops {\n\tvoid (*run)(void);\n};\n"
	"void three(void);\n"
	"void install(struct ops * p);\n"
	"void install(struct ops * p) {\n\tp->run = three;\n}\n"
)


def _host_unit(*flags: str) -> tuple[str, ...]:
	return host_cc("-c", *flags)


@pytest.mark.parametrize(
	("name", "text"),
	[
		pytest.param("install.i", _STORE, id="preprocessed"),
		pytest.param("install.cpp", f'extern "C" {{\n{_STORE}}}\n', id="C++"),
	],
)
def test_a_unit_that_is_neither_c_nor_assembly_fails(tmp_path: Path, name: str, text: str) -> None:
	build = build_units(
		tmp_path / "build",
		(written_source(tmp_path, "a.c", _STORE), written_source(tmp_path, name, text)),
		*_DUMPED,
		"-Wno-error",
	)
	with pytest.raises(ValueError, match=rf"1 units are neither C nor assembly, such as .*{name}"):
		dump_descriptors(build, tmp_path)


def test_a_c_source_compiled_as_cpp_fails(tmp_path: Path) -> None:
	source = written_source(tmp_path, "a.c", _STORE)
	build = build_units(tmp_path / "build", (source,), *_DUMPED, "-xc++", "-Wno-error")
	with pytest.raises(ValueError, match=r"a\.c\.obj was not compiled from C"):
		dump_descriptors(build, tmp_path)


@pytest.mark.parametrize("version", ["-gdwarf-4", "-gdwarf-5"])
def test_an_object_with_its_debug_information_in_another_file_fails(
	tmp_path: Path, version: str
) -> None:
	source = written_source(tmp_path, "a.c", _STORE)
	build = build_units(tmp_path / "build", (source,), *_DUMPED, "-gsplit-dwarf", version)
	with pytest.raises(ValueError, match=r"a\.c\.obj has its debug information in another file"):
		dump_descriptors(build, tmp_path)


def test_unwind_tables_alone_are_no_debug_information(tmp_path: Path) -> None:
	build = build_units(
		tmp_path / "build",
		(written_source(tmp_path, "a.c", _STORE),),
		*("-O2", DUMP_FLAG, "-fasynchronous-unwind-tables"),
		compiler=_host_unit,
	)
	with pytest.raises(ValueError, match=r"a\.c\.obj has no debug information"):
		dump_descriptors(build, tmp_path)


@pytest.mark.parametrize(
	("flag", "text"),
	[
		pytest.param("-flto", _STORE, id="link-time optimization"),
		pytest.param("-O2", '__asm__(".text\\nnop\\n");\n', id="file-scope assembly"),
		pytest.param(
			"-O2", '__asm__(".text\\n.short 0x4b01\\n");\n', id="assembly written as data"
		),
	],
)
def test_code_without_a_dump_fails(tmp_path: Path, flag: str, text: str) -> None:
	build = build_units(
		tmp_path / "build",
		(written_source(tmp_path, "a.c", text),),
		*_DUMPED,
		"-ffunction-sections",
		flag,
	)
	with pytest.raises(ValueError, match=r"1 units have code and no alias dump, such as .*/a\.c"):
		dump_descriptors(build, tmp_path)


def test_data_in_a_code_section_is_no_code(tmp_path: Path) -> None:
	assembly = written_source(
		tmp_path, "asm.c", '__asm__(".text\\n.thumb\\nnop\\n");\nextern int elsewhere;\n'
	)
	table = written_source(
		tmp_path,
		"table.c",
		"void three(void);\n"
		'void (*const table[1])(void) __attribute__((section(".text.table"))) = {three};\n',
	)
	build = build_units(tmp_path / "build", (assembly, table), *_DUMPED)
	with pytest.raises(ValueError, match=r"1 units have code and no alias dump, such as .*asm\.c"):
		dump_descriptors(build, tmp_path)


def test_the_command_names_each_unit_that_may_store_what_no_dump_shows(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	build = dumped_build(
		tmp_path / "build",
		written_source(tmp_path, "a.c", _STORE),
		written_source(tmp_path, "missing.c", "int data;\n"),
		written_source(
			tmp_path, "takes.S", ".thumb\n.text\nldr r0, =install\nldr r1, =other\nbx lr\n"
		),
		written_source(tmp_path, "calls.S", ".thumb\n.text\nbl install\nbx lr\n"),
		written_source(tmp_path, "table.S", '.section .vectors, "ax"\n.word install\n'),
	)
	(build / "CMakeFiles/app.dir/missing.c.obj").unlink()
	descriptors(build, root=tmp_path, output=tmp_path / "descriptors.txt")
	assert capsys.readouterr().err.splitlines()[:-1] == [
		"CMakeFiles/app.dir/missing.c has no object: what it stores is not recorded",
		(
			"CMakeFiles/app.dir/takes.S is assembly that takes the address of install: what it stores "
			"is not recorded"
		),
	]


_FUNCTIONS: Final = "void one(void);\nvoid three(void);\nint volatile sink;\n"
_USES: Final = (
	"void install({0} * p);\n"
	"void install({0} * p) {{\n\tp->run = three;\n}}\n"
	"void count({0} * p);\n"
	"void count({0} * p) {{\n\tp->count = 3;\n}}\n"
	"void call({0} * p);\n"
	"void call({0} * p) {{\n\tp->run();\n}}\n"
)
_FIELDS: Final = "void (*run)(void);\n\tint count;"
_OTHER_FIELDS: Final = "int run;\n\t\tint more[4];"


def _records(build: Path, root: Path) -> tuple[str, ...]:
	"""Every line but ``writes complete``, without its unit, then the function and line of each gap."""
	described = dump_descriptors(build, root)
	return (
		*("\t".join((line.split("\t")[0], *line.split("\t")[2:])) for line in described.lines),
		*(
			line
			if line.startswith("taken")
			else "\t".join((line.split("\t")[0], *line.split("\t")[2:]))
			for line in described.writes[:-1]
		),
		*(f"gap\t{gap.at.function}\t{gap.at.line}" for gap in described.gaps),
	)


@pytest.mark.parametrize(
	("declared", "used", "elsewhere"),
	[
		pytest.param(
			f"struct a {{\n\t{_FIELDS}\n}};\nstruct b {{\n\t{_OTHER_FIELDS}\n}};\ntypedef struct a ops;\n",
			"ops",
			"typedef struct b ops;\n\tsink = ((ops const *)p)->run;",
			id="a typedef of two tagged records",
		),
		pytest.param(
			f"typedef struct {{\n\t{_FIELDS}\n}} ops;\n",
			"ops",
			f"typedef struct {{\n\t\t{_OTHER_FIELDS}\n\t}} ops;\n\tsink = ((ops const *)p)->run;",
			id="a typedef of two unnamed records",
		),
		pytest.param(
			f"typedef struct {{\n\t{_FIELDS}\n}} ops;\n",
			"ops",
			"typedef int ops;\n\tsink = *(ops const *)p;",
			id="a typedef of a record and a scalar",
		),
		pytest.param(
			f"struct ops {{\n\t{_FIELDS}\n}};\n",
			"struct ops",
			f"struct ops {{\n\t\t{_OTHER_FIELDS}\n\t}};\n\tsink = ((struct ops const *)p)->run;",
			id="a tag of two records",
		),
		pytest.param(
			f"struct ops {{\n\t{_FIELDS}\n}};\ntypedef struct {{\n\t{_OTHER_FIELDS}\n}} ops;\n",
			"struct ops",
			"sink = ((ops const *)p)->run;",
			id="a tag, and a typedef of an unnamed record",
		),
	],
)
def test_a_type_name_with_two_meanings_names_no_record(
	tmp_path: Path, declared: str, used: str, elsewhere: str
) -> None:
	source = written_source(
		tmp_path,
		"a.c",
		f"{_FUNCTIONS}{declared}{_USES.format(used)}"
		f"void peek(void const * p);\nvoid peek(void const * p) {{\n\t{elsewhere}\n}}\n",
	)
	kinds = tuple(
		tuple(field for index, field in enumerate(line.split("\t")) if index not in (2, 3, 4))
		for line in _records(dumped_build(tmp_path / "build", source), tmp_path)
	)
	assert kinds == (
		("site", "call", "other", "void (*<Txxxx>) (void)"),
		("write", "count", "unknown"),
		("write", "install", "unknown"),
		("write", "peek", "variable", "sink"),
		("gap", "install"),
	)


def test_a_locals_name_that_is_a_file_scope_variables_too_names_neither(tmp_path: Path) -> None:
	assert tuple(
		line.replace("install\thidden_variables.c\t", "")
		for line in _records(
			dumped_build(tmp_path / "build", FIXTURES / "hidden_variables.c"), FIXTURES
		)
	) == (
		"store\t18\t7\tvariable\thook\tfunction\tthree",
		"store\t18\t7\tvariable\thook.0\tfunction\tthree",
		"store\t26\t7\tvariable\thook\tparameter\tnext",
		"store\t26\t7\tvariable\thook.0\tparameter\tnext",
		"pass\t19\t2\tkeep\t0\tunknown",
		"pass\t27\t2\tkeep\t0\tunknown",
		"pass\t28\t2\tkeep\t0\tunknown",
		"pass\t29\t2\tkeep\t0\tunknown",
		"write\t16\t13\tunknown",
		"write\t17\t8\tunknown",
		"write\t18\t7\tunknown",
		"write\t23\t15\tunknown",
		"write\t24\t15\tunknown",
		"write\t26\t7\tunknown",
		"taken\tunknown",
		"gap\tinstall\t16",
	)


def test_a_file_scope_name_like_a_version_of_a_local_is_stored_into(tmp_path: Path) -> None:
	source = written_source(
		tmp_path,
		"a.c",
		"void three(void);\nint next(int);\nvoid (*hook_1)(void);\nint hook_2;\n"
		"int install(int hook);\n"
		"int install(int hook) {\n"
		"\twhile (hook--) {\n\t\thook = next(hook);\n\t}\n"
		"\thook_1 = three;\n\thook_2 = 4;\n\treturn hook;\n}\n",
	)
	lines = _records(dumped_build(tmp_path / "build", source), tmp_path)
	assert frozenset(
		{
			"store\tinstall\ta.c\t10\t9\tvariable\thook_1\tfunction\tthree",
			"write\tinstall\ta.c\t10\t9\tvariable\thook_1",
			"write\tinstall\ta.c\t11\t9\tvariable\thook_2",
		}
	) <= frozenset(lines)


def test_a_name_with_a_label_is_recorded_by_its_symbol(tmp_path: Path) -> None:
	assert _records(dumped_build(tmp_path / "build", FIXTURES / "labels.c"), FIXTURES) == (
		"site\tcall\tlabels.c\t35\t2\tvariable\touter_symbol",
		*(
			f"{kind}\tinstall_symbol\tlabels.c\t{rest}"
			for kind, rest in (
				("store", "23\t13\tfield\tstruct ops\trun\tfunction\ttwo"),
				("store", "24\t14\tfield\tstruct ops\trun\tfunction\tone"),
				("store", "25\t13\tfield\tstruct ops\trun\tfunction\tthree_symbol"),
				("store", "26\t8\tvariable\touter_symbol\tfunction\tthree_symbol"),
				("pass", "29\t2\ttaken\t0\tvariable\tplain_symbol"),
				("pass", "30\t2\ttaken\t0\tvariable\tkept_symbol"),
				("pass", "31\t2\tsink_symbol\t0\trecord\tstruct ops"),
				("write", "23\t13\tfield\tstruct ops\trun"),
				("write", "24\t14\tfield\tstruct ops\trun"),
				("write", "25\t13\tfield\tstruct ops\trun"),
				("write", "26\t8\tvariable\touter_symbol"),
				("write", "27\t8\tvariable\tplain_symbol"),
				("write", "28\t7\tvariable\tkept_symbol"),
			)
		),
		"taken\tvariable\tkept_symbol",
		"taken\tvariable\tplain_symbol",
	)


def test_a_function_name_with_two_meanings_is_no_known_function(tmp_path: Path) -> None:
	source = written_source(
		tmp_path,
		"a.c",
		"struct ops {\n\tvoid (*run)(void);\n};\n"
		'void three(void);\nvoid three(void) {\n\t__asm__ volatile("nop");\n}\n'
		"void install(struct ops * p);\nvoid install(struct ops * p) {\n\tp->run = three;\n}\n"
		"void other(void);\nvoid other(void) {\n"
		'\t__attribute__((noinline)) void three(void) {\n\t\t__asm__ volatile("nop");\n\t}\n'
		"\tthree();\n}\n",
	)
	assert _records(dumped_build(tmp_path / "build", source), tmp_path)[:1] == (
		"store\tinstall\ta.c\t10\t9\tfield\tstruct ops\trun\tother\t<unknown>",
	)


def test_a_call_hands_nothing_on_only_when_its_callee_is_surely_dumped(tmp_path: Path) -> None:
	declared = (
		"struct ops {\n\tint count;\n};\n"
		"void strong(struct ops *);\nvoid weak(struct ops *);\nvoid hidden(struct ops *);\n"
	)
	caller = written_source(
		tmp_path,
		"caller.c",
		f'{declared}void labelled(struct ops *) __asm__("strong");\n'
		'void renamed(struct ops *) __asm__("elsewhere");\nvoid sink(int, struct ops *);\n'
		"[[gnu::noinline]] static void cloned(int a, struct ops * p) {\n"
		"\tsink(a, p);\n\tsink(a, p);\n}\n"
		"void call(struct ops * p);\nvoid call(struct ops * p) {\n"
		"\tstrong(p);\n\tweak(p);\n\thidden(p);\n\tlabelled(p);\n\trenamed(p);\n"
		"\tcloned(7, p);\n\tcloned(7, p);\n}\n",
	)
	callee = written_source(
		tmp_path,
		"callee.c",
		f"{declared.replace('void hidden', 'static void hidden')}"
		"void renamed(struct ops * p);\n"
		"void strong(struct ops * p) {\n\tp->count = 1;\n\thidden(p);\n}\n"
		"[[gnu::weak]] void weak(struct ops * p) {\n\tp->count = 2;\n}\n"
		"[[gnu::noinline]] static void hidden(struct ops * p) {\n\tp->count = 3;\n}\n"
		"void renamed(struct ops * p) {\n\tp->count = 4;\n}\n",
	)
	records = _records(dumped_build(tmp_path / "build", caller, callee), tmp_path)
	assert sorted(line.split("\t")[5] for line in records if line.startswith("pass")) == [
		"elsewhere",
		"hidden",
		"sink",
		"sink",
		"weak",
	]
