# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""A build gives an unnamed record one name, whichever typedef a unit uses (#384)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest

from tests.dumped_builds import described_build

if TYPE_CHECKING:
	from pathlib import Path

_THREE: Final = "void three(void);\n"
_OPS: Final = "typedef struct {{\n\tvoid (*run)(void);\n\tint count;\n}} {};\n"
_ALPHA_IS_ANOTHER: Final = (
	"void other(void);\nvoid other(void) {\n"
	"\tstruct alpha {\n\t\tint x;\n\t} a = {1};\n"
	"\tstruct alpha * volatile p = &a;\n\tp->x = 2;\n}\n"
)


def _calling(header: str, used: str = "ops") -> str:
	return (
		f'#include "{header}"\nvoid call({used} * p);\nvoid call({used} * p) {{\n\tp->run();\n}}\n'
	)


def _storing(header: str, *used: str) -> str:
	return f'{_THREE}#include "{header}"\n' + "".join(
		f"void set_{name}({name} * p);\nvoid set_{name}({name} * p) {{\n\tp->run = three;\n}}\n"
		for name in used
	)


def _code_records(described: frozenset[str]) -> frozenset[str]:
	"""The records that the calls and the stores of functions name, and each gap."""
	return frozenset(
		line if line.startswith("gap") else line.split("\t")[3]
		for line in described
		if line.startswith(("site", "store", "gap"))
	)


@pytest.mark.parametrize(
	("called", "stored", "beside", "name"),
	[
		pytest.param("ops", "alpha, ops", "", "struct alpha", id="the copy has a second typedef"),
		pytest.param("ops", "ops, alpha", "", "struct alpha", id="in the other order"),
		pytest.param("alpha, ops", "alpha, ops", "", "struct alpha", id="both have both"),
		pytest.param(
			"alpha, ops",
			"alpha, ops",
			_ALPHA_IS_ANOTHER,
			"struct alpha",
			id="another record has one of the names",
		),
	],
)
def test_a_copied_header_declares_one_record(
	tmp_path: Path, called: str, stored: str, beside: str, name: str
) -> None:
	described = described_build(
		tmp_path,
		{
			"ops.h": _OPS.format(called),
			"copy.h": _OPS.format(stored),
			"call.c": f"{_calling('ops.h')}{beside}",
			"store.c": _storing("copy.h", "alpha", "ops"),
		},
	)
	assert _code_records(described) == {name}


def test_the_calling_units_header_may_have_the_second_typedef(tmp_path: Path) -> None:
	described = described_build(
		tmp_path,
		{
			"ops.h": _OPS.format("alpha, ops"),
			"copy.h": _OPS.format("ops"),
			"call.c": f"{_calling('ops.h')}extern alpha used;\nalpha used;\n",
			"store.c": _storing("copy.h", "ops"),
		},
	)
	assert _code_records(described) == {"struct alpha"}


_UNION: Final = "typedef union {{\n\tvoid (*run)(void);\n\tint count;\n}} {};\n"


@pytest.mark.parametrize(
	("header", "copy", "used", "place"),
	[
		pytest.param(
			_UNION.format("ops"),
			_UNION.format("alpha, ops"),
			"alpha",
			"p->run",
			id="a union",
		),
		pytest.param(
			f"{_OPS.format('ops')}struct box {{\n\tint n;\n\tops in;\n}};\n",
			f"{_OPS.format('alpha, ops')}struct box {{\n\tint n;\n\talpha in;\n}};\n",
			"ops",
			"((struct box *)p)->in.run",
			id="a member of a tagged record",
		),
		pytest.param(
			f"{_OPS.format('ops')}struct box {{\n\tint n;\n\tops in;\n}};\n",
			"typedef int ops;\nstruct box {\n\tint n;\n"
			"\tstruct {\n\t\tvoid (*run)(void);\n\t\tint count;\n\t} in;\n};\n",
			"ops",
			"((struct box *)p)->in.run",
			id="a member without a typedef in one unit",
		),
	],
)
def test_a_store_has_the_name_that_the_call_has(
	tmp_path: Path, header: str, copy: str, used: str, place: str
) -> None:
	described = described_build(
		tmp_path,
		{
			"ops.h": header,
			"copy.h": copy,
			"call.c": _calling("ops.h"),
			"store.c": f'{_THREE}#include "copy.h"\nvoid set({used} * p);\n'
			f"void set({used} * p) {{\n\t{place} = three;\n}}\n",
		},
	)
	assert len(_code_records(described)) == 1
	assert not any(line.startswith("gap") for line in described)


def test_a_chain_of_typedefs_links_records_of_different_layouts(tmp_path: Path) -> None:
	described = described_build(
		tmp_path,
		{
			"ops.h": _OPS.format("ops"),
			"both.h": "typedef struct {\n\tint first;\n\tvoid (*run)(void);\n} ops, zeta;\n",
			"zeta.h": "typedef struct {\n\tlong long wide;\n\tvoid (*run)(void);\n} zeta;\n",
			"call.c": _calling("ops.h"),
			"both.c": f"{_storing('both.h', 'ops', 'zeta')}",
			"store.c": _storing("zeta.h", "zeta"),
		},
	)
	assert _code_records(described) == {"struct ops"}


@pytest.mark.parametrize(
	("called", "stored"),
	[
		pytest.param(
			"typedef union {\n\tvoid (*run)(void);\n\tint x;\n} ops;\n",
			"typedef union {\n\tvoid (*run)(void);\n\tint x;\n} alpha;\n",
			id="a union",
		),
		pytest.param(_OPS.format("ops"), _OPS.format("alpha"), id="a struct"),
		pytest.param(
			"typedef struct {\n\tunion {\n\t\tvoid (*run)(void);\n\t\tint x;\n\t};\n} ops;\n",
			"typedef struct {\n\tunion {\n\t\tvoid (*run)(void);\n\t\tint x;\n\t};\n} alpha;\n",
			id="with an unnamed union inside",
		),
		pytest.param(
			"typedef struct {\n\tvoid (*more[2])(void);\n} ops;\n",
			"typedef struct {\n\tvoid (*more[2])(void);\n} alpha;\n",
			id="with an array inside",
		),
		pytest.param(
			"typedef struct {\n\tint count;\n\tvoid (*more[])(void);\n} ops;\n",
			"typedef struct {\n\tint count;\n\tvoid (*more[])(void);\n} alpha;\n",
			id="with a flexible array inside",
		),
	],
)
def test_the_layout_alone_links_two_records_that_hold_code(
	tmp_path: Path, called: str, stored: str
) -> None:
	described = described_build(
		tmp_path,
		{
			"ops.h": called,
			"alpha.h": stored,
			"call.c": '#include "ops.h"\nvoid set(ops * p, ops const * q);\n'
			"void set(ops * p, ops const * q) {\n\t*p = *q;\n}\n",
			"store.c": '#include "alpha.h"\nvoid set_all(alpha * p, alpha const * q);\n'
			"void set_all(alpha * p, alpha const * q) {\n\t*p = *q;\n}\n",
		},
	)
	assert (
		len(frozenset(line.split("\t")[3] for line in described if line.startswith("write"))) == 1
	)


@pytest.mark.parametrize(
	"declared",
	[
		pytest.param(
			"#define RECORD(a, b) typedef struct { struct { int head; } at; "
			"void (*run)(void); int count; } a, b;\nRECORD(zeta, ops)\n",
			id="by a macro, with a record inside",
		),
		pytest.param(
			"typedef volatile struct {\n\tvoid (*run)(void);\n\tint count;\n} zeta, ops;\n",
			id="qualified",
		),
		pytest.param(
			"typedef struct {\n\tvoid (*run)(void);\n#ifdef zeta_unit\n\tint extra;\n#endif\n"
			"\tint count;\n} zeta, ops;\n",
			id="with a layout that a macro decides",
		),
	],
)
def test_the_typedefs_of_one_record_name_it_alike(tmp_path: Path, declared: str) -> None:
	assert described_build(
		tmp_path,
		{
			"ops.h": declared,
			"zeta.c": f"#define zeta_unit\n{_storing('ops.h', 'zeta')}",
			"ops.c": _storing("ops.h", "ops"),
		},
	) == frozenset(
		line
		for used in ("zeta", "ops")
		for line in (
			f"store\tset_{used}\tfield\tstruct ops\trun\tfunction\tthree",
			f"write\tset_{used}\tfield\tstruct ops\trun",
		)
	)


def test_a_place_that_declares_two_records_gives_them_one_name(tmp_path: Path) -> None:
	described = described_build(
		tmp_path,
		{
			"record.h": "typedef struct {\n\tvoid (*run)(void);\n\tMORE\n} NAME;\n",
			"a.c": f'{_THREE}#define NAME alpha\n#define MORE\n#include "record.h"\n#undef NAME\n'
			'#undef MORE\n#define NAME beta\n#define MORE int x;\n#include "record.h"\n'
			"void set(alpha * p, beta * q);\nvoid set(alpha * p, beta * q) {\n"
			"\tp->run = three;\n\tq->run = three;\n\tq->x = 1;\n}\n",
		},
	)
	assert described == {
		"store\tset\tfield\tstruct alpha\trun\tfunction\tthree",
		"write\tset\tfield\tstruct alpha\trun",
		"write\tset\tfield\tstruct alpha\tx",
	}


@pytest.mark.parametrize(
	"tagged",
	[
		pytest.param(
			f"{_THREE}struct ops {{\n\tvoid (*run)(void);\n}};\nvoid tagged(struct ops * p);\n"
			"void tagged(struct ops * p) {\n\tp->run = three;\n}\n",
			id="defined",
		),
		pytest.param(
			"struct ops;\nvoid use(struct ops *);\nvoid tagged(struct ops * p);\n"
			"void tagged(struct ops * p) {\n\tuse(p);\n}\n",
			id="only declared",
		),
	],
)
def test_a_record_takes_the_name_of_a_tag_that_prints_alike(tmp_path: Path, tagged: str) -> None:
	described = described_build(
		tmp_path,
		{
			"ops.h": _OPS.format("alpha, ops"),
			"store.c": _storing("ops.h", "alpha", "ops"),
			"tagged.c": tagged,
		},
	)
	assert _code_records(described) == {"struct ops"}


def test_a_record_with_the_names_of_two_tags_has_neither(tmp_path: Path) -> None:
	described = described_build(
		tmp_path,
		{
			"ops.h": _OPS.format("alpha, ops"),
			"store.c": f"{_storing('ops.h', 'alpha', 'ops')}void sink(void *);\n"
			"void hand(ops * p);\nvoid hand(ops * p) {\n\tsink(p);\n}\n",
			"tagged.c": "struct ops;\nstruct alpha;\nvoid use(struct ops *, struct alpha *);\n"
			"void tagged(struct ops * p, struct alpha * q);\n"
			"void tagged(struct ops * p, struct alpha * q) {\n\tuse(p, q);\n}\n",
		},
	)
	assert {line for line in described if not line.startswith("pass\ttagged")} == {
		"gap\tset_alpha",
		"gap\tset_ops",
		"pass\thand\tsink\t0\tunknown",
		"write\tset_alpha\tunknown",
		"write\tset_ops\tunknown",
	}


def test_a_typedef_that_a_unit_gives_a_scalar_names_no_record(tmp_path: Path) -> None:
	described = described_build(
		tmp_path,
		{
			"ops.h": _OPS.format("ALPHA, ops"),
			"store.c": f"#define ALPHA alpha\n{_storing('ops.h', 'alpha', 'ops')}",
			"call.c": "typedef int alpha;\n#define ALPHA zeta\n"
			f"{_calling('ops.h')}alpha read(zeta * p);\n"
			"alpha read(zeta * p) {\n\treturn p->count;\n}\n",
		},
	)
	assert _code_records(described) == {"struct ops"}
