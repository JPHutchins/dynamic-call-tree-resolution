# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Each descriptor names the record or variable that the C source means by the name (#384)."""

from __future__ import annotations

from itertools import product
from typing import TYPE_CHECKING, Final

import pytest

from tests.dumped_builds import described_build

if TYPE_CHECKING:
	from pathlib import Path

_THREE: Final = "void three(void);\n"
_INSTALL: Final = (
	"void install({0} * p);\nvoid install({0} * p) {{\n\tp->run = three;\n\tp->count = 1;\n}}\n"
)


def _users(declared: str) -> dict[str, str]:
	"""One header, and a unit for each of the typedefs it gives one record."""
	return {
		"ops.h": declared,
		**{
			f"{used}.c": f'{_THREE}#include "ops.h"\n{_INSTALL.format(used)}'
			for used in ("zeta", "ops")
		},
	}


_ONE_RECORD: Final = frozenset(
	{
		"store\tinstall\tfield\tstruct ops\trun\tfunction\tthree",
		"write\tinstall\tfield\tstruct ops\tcount",
		"write\tinstall\tfield\tstruct ops\trun",
	}
)


_OPS: Final = "typedef struct {\n\tvoid (*run)(void);\n\tint count;\n} zeta, ops;\n"


def test_an_ambiguous_record_stays_so_behind_another_typedef(tmp_path: Path) -> None:
	described = described_build(
		tmp_path,
		{
			"a.c": f"{_THREE}extern void (*volatile sink)(void);\n"
			"struct ops {\n\tvoid (*run)(void);\n\tint count;\n};\ntypedef struct ops ops_t;\n"
			f"{_INSTALL.format('ops_t')}"
			"void peek(void const * p);\nvoid peek(void const * p) {\n"
			"\tstruct ops {\n\t\tint run;\n\t\tvoid (*a)(void);\n\t};\n"
			"\tsink = ((struct ops const *)p)->a;\n}\n"
			"void offset(ops_t * p);\nvoid offset(ops_t * p) {\n\t*(int *)((char *)p + 4) = 1;\n}\n"
		},
	)
	assert {
		"gap\tinstall",
		"write\tinstall\tunknown",
		"write\toffset\tunknown",
	} <= described


def test_a_taken_member_has_the_type_its_own_unit_gives_it(tmp_path: Path) -> None:
	described = described_build(
		tmp_path,
		{
			"ops.h": "struct inner {\n\tint x;\n};\n"
			"typedef struct {\n\tint first;\n\tint count;\n\tstruct inner in;\n} zeta, ops;\nvoid use(void *);\n",
			"ops.c": '#include "ops.h"\nvoid write(ops * p);\n'
			"void write(ops * p) {\n\tp->count = 1;\n}\n",
			"zeta.c": '#include "ops.h"\nvoid hand(zeta * p);\n'
			"void hand(zeta * p) {\n\tuse(&p->in);\n\tuse(&p->count);\n}\n",
			"box.c": '#include "ops.h"\nstruct box {\n\tint first;\n\tint lid;\n};\n'
			"typedef struct {\n\tint first;\n\tstruct inner lid;\n} box;\n"
			"struct outer {\n\tstruct box held;\n};\nbox kept;\nvoid hand(struct outer * p);\n"
			"void hand(struct outer * p) {\n\tuse(&p->held.lid);\n}\n",
		},
	)
	assert frozenset(line for line in described if line.startswith("taken")) == {
		"taken\tfield\tstruct ops\tcount",
		"taken\tfield\tstruct box\tlid",
	}


@pytest.mark.parametrize("version", ["-gdwarf-4", "-gdwarf-5"])
def test_types_in_units_of_their_own_fail(tmp_path: Path, version: str) -> None:
	with pytest.raises(ValueError, match=r"has its types in units of their own"):
		described_build(tmp_path, _users(_OPS), version, "-fdebug-types-section")


def test_an_assembly_output_like_a_version_of_a_local_is_written(tmp_path: Path) -> None:
	assert "write\tinstall\tvariable\thook_1" in described_build(
		tmp_path,
		{
			"a.c": "int next(int);\nint hook_1;\nint install(int hook);\n"
			"int install(int hook) {\n\twhile (hook--) {\n\t\thook = next(hook);\n\t}\n"
			'\t__asm__ volatile("str r0, %0" : "=m"(hook_1));\n\treturn hook;\n}\n'
		},
	)


def test_a_store_into_a_variable_defines_no_version_of_a_local(tmp_path: Path) -> None:
	versions = tuple(range(1, 10))
	described = described_build(
		tmp_path,
		{
			"a.c": "struct other {\n\tint a;\n\tint b;\n};\nstruct other o;\nint * next(void);\n"
			+ "".join(
				f"int * q_{version};\nint * install_{version}(int * q);\n"
				f"int * install_{version}(int * q) {{\n"
				f"\tq_{version} = &o.a;\n\tq = next();\n\t*q = 3;\n\treturn q;\n}}\n"
				for version in versions
			)
		},
	)
	assert {f"write\tinstall_{version}\tnone" for version in versions} <= described


def test_a_call_through_a_local_is_not_through_a_static_of_its_name(tmp_path: Path) -> None:
	described = described_build(
		tmp_path,
		{
			"a.c": "static inline void set(void (*code)(void)) {\n"
			"\tstatic void (*volatile hook)(void);\n\thook = code;\n\thook();\n}\n"
			"void call(void (*code)(void));\nvoid call(void (*code)(void)) {\n"
			"\tvoid (*volatile hook)(void) = code;\n\thook();\n\tset(code);\n}\n"
		},
	)
	assert frozenset(line for line in described if line.startswith("site")) == {
		"site\tcall\tother\tvoid (*<Txxxx>) (void)"
	}


def test_a_label_is_read_before_dwarf_4_too(tmp_path: Path) -> None:
	assert described_build(
		tmp_path,
		{
			"a.c": "struct ops {\n\tvoid (*run)(void);\n\tint count;\n};\n"
			'extern void three(void) __asm__("two");\nvoid two(void) __asm__("three");\n'
			'void two(void) {\n\t__asm__ volatile("nop");\n}\n'
			'extern int volatile here __asm__("here_symbol");\n'
			f"void set(void);\nvoid set(void) {{\n\there = 1;\n}}\n{_INSTALL.format('struct ops')}"
		},
		"-gdwarf-3",
		"-gstrict-dwarf",
	) == {
		"store\tinstall\tfield\tstruct ops\trun\tfunction\ttwo",
		"write\tinstall\tfield\tstruct ops\tcount",
		"write\tinstall\tfield\tstruct ops\trun",
		"write\tset\tvariable\there_symbol",
	}


@pytest.mark.parametrize(
	("label", "symbol"), [("", "a_lock"), (' __asm__("lock_symbol")', "lock_symbol")]
)
def test_a_variable_of_an_empty_type_is_not_the_next_one(
	tmp_path: Path, label: str, symbol: str
) -> None:
	assert described_build(
		tmp_path,
		{
			"a.c": "struct lock {};\nvoid use(struct lock *);\nvoid keep(int volatile *);\n"
			f"static struct lock a_lock{label};\n"
			'static int volatile first __asm__("first_symbol");\n'
			'static int volatile second __asm__("second_symbol");\n'
			"void set(void);\nvoid set(void) {\n\tuse(&a_lock);\n\tfirst = 1;\n\tsecond = 2;\n"
			"\tkeep(&first);\n\tkeep(&second);\n}\n"
		},
	) == {
		f"pass\tset\tuse\t0\tvariable\t{symbol}",
		*(
			line.format(name)
			for name, line in product(
				("first_symbol", "second_symbol"),
				(
					"pass\tset\tkeep\t0\tvariable\t{}",
					"taken\tvariable\t{}",
					"write\tset\tvariable\t{}",
				),
			)
		),
	}


def test_a_variable_declared_in_a_function_is_stored_into(tmp_path: Path) -> None:
	assert described_build(
		tmp_path,
		{
			"a.c": f"{_THREE}void install(void);\nvoid install(void) {{\n"
			"\textern void (*hook)(void);\n"
			'\textern void (*labelled)(void) __asm__("symbol");\n'
			"\thook = three;\n\tlabelled = three;\n}\n"
		},
	) == {
		"store\tinstall\tvariable\thook\tfunction\tthree",
		"store\tinstall\tvariable\tsymbol\tfunction\tthree",
		"write\tinstall\tvariable\thook",
		"write\tinstall\tvariable\tsymbol",
	}


def test_a_labelled_array_is_called_through_by_its_symbol(tmp_path: Path) -> None:
	assert "site\tcall\tarray\ttable_symbol" in described_build(
		tmp_path,
		{
			"a.c": 'extern void (*table[4])(void) __asm__("table_symbol");\n'
			"void call(int i);\nvoid call(int i) {\n\ttable[i]();\n}\n"
		},
	)


def test_a_call_through_an_array_that_a_parameter_may_be_is_through_neither(tmp_path: Path) -> None:
	assert "site\tcall\tother\tvoid (*<Txxxx>) (void)" in described_build(
		tmp_path,
		{
			"a.c": 'extern void (*table[4])(void) __asm__("table_symbol");\n'
			"static inline void through(int i) {\n\ttable[i]();\n}\n"
			"void call(int table);\nvoid call(int table) {\n\tthrough(table);\n}\n"
		},
	)


@pytest.mark.parametrize(
	("parameter", "body", "symbols"),
	[
		pytest.param("void (*hook)(void)", "\tinto_file();\n", ("hook",), id="a file's"),
		pytest.param("int hook", "\tinto_file();\n", ("hook",), id="a file's, behind an integer"),
		pytest.param("void (*hook)(void)", "\tinto_static();\n", ("hook.0",), id="a static"),
		pytest.param(
			"int hook", "\tinto_static();\n", ("hook.0",), id="a static, behind an integer"
		),
		pytest.param(
			"int hook", "\tinto_static();\n\tinto_file();\n", ("hook", "hook.0"), id="either"
		),
	],
)
def test_a_parameter_hides_no_store_into_a_variable(
	tmp_path: Path, parameter: str, body: str, symbols: tuple[str, ...]
) -> None:
	described = described_build(
		tmp_path,
		{
			"a.c": f"{_THREE}extern void (*volatile hook)(void);\nvoid use(void *);\n"
			"static inline void into_file(void) {\n\thook = three;\n}\n"
			"static inline void into_static(void) {\n\tstatic void (*volatile hook)(void);\n"
			"\thook = three;\n\tuse((void *)hook);\n}\n"
			f"void install({parameter});\nvoid install({parameter}) {{\n{body}\tuse((void *)hook);\n}}\n"
		},
		"-Wno-error",
	)
	assert frozenset(line for line in described if line.startswith(("store", "gap"))) == {
		f"store\tinstall\tvariable\t{symbol}\tfunction\tthree" for symbol in symbols
	}


@pytest.mark.parametrize(
	("parameter", "value"),
	[
		pytest.param("void", "three", id="a function"),
		pytest.param("void (*code)(void)", "code", id="a parameter"),
		pytest.param("void", "get()", id="a result"),
	],
)
def test_a_function_stored_into_a_variable_without_a_type_is_reported(
	tmp_path: Path, parameter: str, value: str
) -> None:
	assert described_build(
		tmp_path,
		{
			"a.c": f"{_THREE}extern void (*hook)(void);\nextern int count;\nvoid (*get(void))(void);\n"
			f"void install({parameter});\nvoid install({parameter}) {{\n"
			f"\thook = {value};\n\tcount = 1;\n}}\n"
		},
		"-g1",
	) == {"gap\tinstall", "write\tinstall\tvariable\thook", "write\tinstall\tvariable\tcount"}


_LABELLED_EXTERN: Final = (
	'void fire(void);\nvoid fire(void) {\n\textern void (*volatile hook)(void) __asm__("label");\n'
	"\thook();\n}\n"
)
_ANOTHER_STATIC: Final = (
	"void fire(void);\nvoid fire(void) {\n\tstatic void (*volatile hook)(void);\n"
	"\tif (hook) {\n\t\thook();\n\t}\n}\n"
)


@pytest.mark.parametrize(
	("beside", "stored", "expected"),
	[
		pytest.param(
			_LABELLED_EXTERN,
			"three",
			{
				"site\tfire\tvariable\tlabel",
				"site\tinstall\tother\tvoid (*<Txxxx>) (void)",
				"store\tinstall\tvariable\thook.0\tfunction\tthree",
				"store\tinstall\tvariable\tlabel\tfunction\tthree",
				"write\tinstall\tunknown",
			},
			id="beside a labelled extern",
		),
		pytest.param(
			_ANOTHER_STATIC,
			"three",
			{
				"site\tfire\tother\tvoid (*<Txxxx>) (void)",
				"site\tinstall\tother\tvoid (*<Txxxx>) (void)",
				"gap\tinstall",
				"write\tinstall\tvariable\thook",
			},
			id="beside another static of its name",
		),
		pytest.param(
			_ANOTHER_STATIC,
			"0",
			{
				"site\tfire\tother\tvoid (*<Txxxx>) (void)",
				"site\tinstall\tother\tvoid (*<Txxxx>) (void)",
				"write\tinstall\tvariable\thook",
			},
			id="set to null beside another",
		),
	],
)
def test_a_static_has_its_own_name_or_none(
	tmp_path: Path, beside: str, stored: str, expected: set[str]
) -> None:
	assert (
		described_build(
			tmp_path,
			{
				"a.c": f"{_THREE}{beside}void install(int n);\nvoid install(int n) {{\n"
				f"\tstatic void (*volatile hook)(void);\n\tif (n) {{\n\t\thook = {stored};\n\t}}\n"
				"\tif (hook) {\n\t\thook();\n\t}\n}\n"
			},
		)
		== expected
	)


@pytest.mark.parametrize(
	("before", "body", "variable"),
	[
		pytest.param(
			"",
			"\tstatic void (*volatile hook)(void);\n\tif (hook) {\n\t\thook();\n\t}\n\thook = three;\n",
			"hook.0",
			id="a static",
		),
		pytest.param(
			"static void (*volatile hook)(void);\nstatic inline void set(void) {\n\thook = three;\n}\n",
			"\tif (hook) {\n\t\tset();\n\t}\n",
			"hook",
			id="a file's, behind a parameter",
		),
		pytest.param(
			"static void (*volatile hook_1)(void);\n"
			"static inline void set(void) {\n\thook_1 = three;\n}\n",
			"\tif (hook) {\n\t\tset();\n\t}\n",
			"hook_1",
			id="a file's, like a version of a parameter",
		),
		pytest.param(
			"void (*volatile hook$a)(void);\n",
			"\tif (hook) {\n\t\thook$a = three;\n\t}\n",
			"hook$a",
			id="a file's, with a dollar sign",
		),
	],
)
def test_debug_information_without_locals_places_no_function_in_a_variable(
	tmp_path: Path, before: str, body: str, variable: str
) -> None:
	parameter = "void" if variable == "hook.0" else "int hook"
	sources = {
		"a.c": f"{_THREE}{before}void install({parameter});\nvoid install({parameter}) {{\n{body}}}\n"
	}
	(tmp_path / "typed").mkdir()
	(tmp_path / "untyped").mkdir()
	assert (
		f"store\tinstall\tvariable\t{variable}\tfunction\tthree"
		in described_build(tmp_path / "typed", sources),
		{
			line
			for line in described_build(tmp_path / "untyped", sources, "-g1")
			if line.startswith(("gap", "store"))
		},
	) == (True, {"gap\tinstall"})


def test_a_static_keeps_its_number_without_types(tmp_path: Path) -> None:
	assert described_build(
		tmp_path,
		{
			"a.c": "void one(void);\nvoid call(void);\nvoid call(void) {\n"
			"\tstatic void (*volatile hook)(void) = one;\n\tstatic int volatile count;\n"
			"\tcount = 1;\n\tvoid (*code)(void) = hook;\n\tif (count && code) {\n\t\tcode();\n\t}\n}\n"
		},
		"-g1",
	) == {"site\tcall\tvariable\thook.0", "write\tcall\tvariable\tcount.1"}


def test_a_static_behind_a_files_own_is_neither_without_types(tmp_path: Path) -> None:
	assert described_build(
		tmp_path,
		{
			"a.c": "static void (*volatile hook)(void);\nstatic inline void run(void) {\n"
			"\tvoid (*code)(void) = hook;\n\tif (code) {\n\t\tcode();\n\t}\n}\n"
			"void call(void);\nvoid call(void) {\n"
			"\tstatic void (*volatile hook)(void);\n\tif (hook) {\n\t\thook();\n\t}\n\trun();\n"
			'\t__asm__ volatile("" : "=m"(hook));\n}\n'
			"void fire(void);\nvoid fire(void) {\n\trun();\n}\n"
		},
		"-g1",
	) == {
		"site\tcall\tother\tvoid (*<Txxxx>) (void)",
		"site\tfire\tvariable\thook",
		"pass\tcall\t<asm>\t0\tnone",
		"write\tcall\tvariable\thook",
	}


def test_a_static_with_an_initializer_is_stored_into(tmp_path: Path) -> None:
	assert described_build(
		tmp_path,
		{
			"a.c": f"{_THREE}void one(void);\nvoid install(void);\nvoid install(void) {{\n"
			"\tstatic void (*volatile hook)(void) = one;\n\thook();\n\thook = three;\n}\n"
		},
	) == {
		"site\tinstall\tvariable\thook.0",
		"store\tinstall\tvariable\thook.0\tfunction\tthree",
		"write\tinstall\tvariable\thook.0",
	}


def test_a_call_that_two_functions_of_one_name_may_answer_hands_its_pointers_on(
	tmp_path: Path,
) -> None:
	declared = "struct ops {\n\tint count;\n};\nvoid take(struct ops *);\nint sink(int);\n"
	described = described_build(
		tmp_path,
		{
			"a.c": f"{declared}[[gnu::noinline]] static void cloned(int a, struct ops * p) {{\n"
			"\tp->count = sink(a) + sink(a);\n}\n"
			"void clones(struct ops * p);\nvoid clones(struct ops * p) {\n"
			"\tcloned(7, p);\n\tcloned(7, p);\n\tcloned(9, p);\n\tcloned(9, p);\n}\n"
			"void nested(struct ops * p);\nvoid nested(struct ops * p) {\n"
			"\t[[gnu::noinline]] void take(struct ops * q) {\n\t\tq->count = 2;\n\t}\n\ttake(p);\n}\n"
			"void other(struct ops * p);\nvoid other(struct ops * p) {\n\ttake(p);\n}\n",
			"b.c": f"{declared}void take(struct ops * p) {{\n\tp->count = 3;\n}}\n",
		},
		"-fipa-cp-clone",
		"--param=ipa-cp-eval-threshold=1",
	)
	assert frozenset(line for line in described if line.startswith("pass")) == {
		"pass\tclones\tcloned.constprop\t0\trecord\tstruct ops",
		"pass\tnested\ttake\t0\trecord\tstruct ops",
		"pass\tother\ttake\t0\trecord\tstruct ops",
	}
	assert {
		"write\tcloned.constprop.0\tfield\tstruct ops\tcount",
		"write\tcloned.constprop.1\tfield\tstruct ops\tcount",
		"write\ttake\tfield\tstruct ops\tcount",
		"write\ttake.0\tfield\tstruct ops\tcount",
	} <= described


def test_a_local_in_a_register_of_its_own_has_its_name_and_type(tmp_path: Path) -> None:
	described = described_build(
		tmp_path,
		{
			"a.c": f"{_THREE}struct ops {{\n\tvoid (*run)(void);\n}};\n"
			"void install(struct ops * given);\nvoid install(struct ops * given) {\n"
			'\tregister struct ops * held __asm__("r3") = given;\n'
			'\t__asm__ volatile("" : : "r"(held));\n}\n'
			"void call(void (*code)(void));\nvoid call(void (*code)(void)) {\n"
			'\tregister void (*held)(void) __asm__("r3") = code;\n'
			'\t__asm__ volatile("blx %0" : : "r"(held) : "lr");\n}\n'
		},
	)
	assert {
		"pass\tinstall\t<asm>\t0\trecord\tstruct ops",
		"store\tcall\tvariable\theld\tparameter\tcode",
	} <= described
	assert not any(line.startswith("gap") for line in described)
