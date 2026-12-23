# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Each descriptor names the record or variable that the C source means by the name (#384)."""

from __future__ import annotations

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
