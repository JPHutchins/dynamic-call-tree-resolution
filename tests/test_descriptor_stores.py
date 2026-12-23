# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""No store is left out of a build's descriptors, or recorded under another name (#384)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest

from dynamic_call_tree_resolution.cli import descriptors
from dynamic_call_tree_resolution.gcc_dumps import DUMP_FLAG, dump_descriptors
from tests.dumped_builds import build_units, dumped_build
from tests.toolchains import host_cc

if TYPE_CHECKING:
	from pathlib import Path

_DUMPED: Final = ("-O2", "-g", DUMP_FLAG)
_STORE: Final = (
	"struct ops {\n\tvoid (*run)(void);\n};\n"
	"void three(void);\n"
	"void install(struct ops * p);\n"
	"void install(struct ops * p) {\n\tp->run = three;\n}\n"
)


def _source(directory: Path, name: str, text: str) -> Path:
	(directory / name).write_text(text)
	return directory / name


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
		(_source(tmp_path, "a.c", _STORE), _source(tmp_path, name, text)),
		*_DUMPED,
		"-Wno-error",
	)
	with pytest.raises(ValueError, match=rf"1 units are neither C nor assembly, such as .*{name}"):
		dump_descriptors(build, tmp_path)


def test_a_c_source_compiled_as_cpp_fails(tmp_path: Path) -> None:
	source = _source(tmp_path, "a.c", _STORE)
	build = build_units(tmp_path / "build", (source,), *_DUMPED, "-xc++", "-Wno-error")
	with pytest.raises(ValueError, match=r"a\.c\.obj was not compiled from C"):
		dump_descriptors(build, tmp_path)


@pytest.mark.parametrize("version", ["-gdwarf-4", "-gdwarf-5"])
def test_an_object_with_its_debug_information_in_another_file_fails(
	tmp_path: Path, version: str
) -> None:
	source = _source(tmp_path, "a.c", _STORE)
	build = build_units(tmp_path / "build", (source,), *_DUMPED, "-gsplit-dwarf", version)
	with pytest.raises(ValueError, match=r"a\.c\.obj has its debug information in another file"):
		dump_descriptors(build, tmp_path)


def test_unwind_tables_alone_are_no_debug_information(tmp_path: Path) -> None:
	build = build_units(
		tmp_path / "build",
		(_source(tmp_path, "a.c", _STORE),),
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
		tmp_path / "build", (_source(tmp_path, "a.c", text),), *_DUMPED, "-ffunction-sections", flag
	)
	with pytest.raises(ValueError, match=r"1 units have code and no alias dump, such as .*/a\.c"):
		dump_descriptors(build, tmp_path)


def test_data_in_a_code_section_is_no_code(tmp_path: Path) -> None:
	assembly = _source(
		tmp_path, "asm.c", '__asm__(".text\\n.thumb\\nnop\\n");\nextern int elsewhere;\n'
	)
	table = _source(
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
		_source(tmp_path, "a.c", _STORE),
		_source(tmp_path, "missing.c", "int data;\n"),
		_source(tmp_path, "takes.S", ".thumb\n.text\nldr r0, =install\nldr r1, =other\nbx lr\n"),
		_source(tmp_path, "calls.S", ".thumb\n.text\nbl install\nbx lr\n"),
		_source(tmp_path, "table.S", '.section .vectors, "ax"\n.word install\n'),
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
