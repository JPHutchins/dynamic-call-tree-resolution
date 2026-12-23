# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""C units that describe one object, or one structure name, in two ways each."""

from __future__ import annotations

from enum import Enum, auto
from itertools import product
from typing import TYPE_CHECKING, Final, assert_never

from salix import Struct

if TYPE_CHECKING:
	from collections.abc import Callable


class Sharing(Enum):
	"""What the two units share."""

	STRUCTURE_AND_VARIABLE = auto()
	STRUCTURE_ONLY = auto()
	TYPEDEF_AND_VARIABLE = auto()
	NESTED_STRUCTURE_AND_VARIABLE = auto()
	ARRAY_OF_STRUCTURES = auto()
	LABEL_OF_THE_FIRST = auto()
	LABEL_OF_THE_SECOND = auto()
	VARIABLE_OF_ANY_TYPE = auto()


class Body(Struct):
	"""The members of a structure, and values for them."""

	members: str
	values: str
	within: str | None = None
	"""Values where the structure is a member or an element, if C allows fewer of them there."""


class Units(Struct):
	first: str
	second: str


_BODIES: Final = (
	Body("int n; int m;", "1, 2"),
	Body("int n; int (*run)(int);", "1, f"),
	Body("int (*run)(int); int n;", "f, 1"),
	Body("int (*run)(int);", "f"),
	Body("int (*run)(int); int (*stop)(int);", "f, g"),
	Body("int (*runs[2])(int);", "{f, g}"),
	Body("int (**table)(int); int n;", "table, 1"),
	Body("int n; int (**table)(int);", "1, table"),
	Body("int (**table)(int); int (*stop)(int);", "table, f"),
	Body("int n; int (*e)(int);", "1, f"),
	Body("int n; int (*(*row)[2])(int);", "1, &row"),
	Body("int n; int (*e[])(int);", "1, {f, g, f}", "1"),
	Body("int n; int (*e[0])(int);", "1, {}", "1"),
	Body("int (*e[0])(int);", "{}"),
	Body("int n; int (**e[])(int);", "1, {table, table}", "1"),
	Body("int n; struct leaf * e[];", "1, {&leaf, &leaf}", "1"),
	Body("int n; struct { int m; int (*run)(int); } e[];", "1, {{1, f}, {2, g}}", "1"),
	Body("int n; struct leaf ** e;", "1, 0"),
	Body("union { int (*run)(int); int (**table)(int); } u; int n;", "{f}, 1"),
	Body("int n; union { int (*run)(int); int m; } u;", "1, {f}"),
)
_VARIABLES: Final = (
	Body("int NAME;", "1"),
	Body("int NAME[4];", "{1, 2}"),
	Body("int (*NAME)(int);", "f"),
	Body("int (**NAME)(int);", "table"),
	Body("int (*NAME[3])(int);", "{f, g}"),
	Body("struct leaf * NAME;", "&leaf"),
	*(Body(f"struct {{ {body.members} }} NAME;", f"{{{body.values}}}") for body in _BODIES),
)
_PRELUDE: Final = """
struct leaf { int (*run)(int); };
[[maybe_unused]] static int f(int const n) { return n; }
[[maybe_unused]] static int g(int const n) { return n + 1; }
[[maybe_unused]] static int (*table[])(int) = {f, g};
[[maybe_unused]] static int (*row[2])(int) = {g, f};
[[maybe_unused]] static struct leaf leaf = {f};
"""


def units_sharing(sharing: Sharing) -> Units:
	match sharing:
		case Sharing.STRUCTURE_AND_VARIABLE:
			return _pairs(
				_BODIES,
				lambda i, body: f"struct s{i} {{ {body.members} }} v{i} = {{{body.values}}};",
				lambda i, body: f"struct s{i} {{ {body.members} }} v{i};",
			)
		case Sharing.STRUCTURE_ONLY:
			return _pairs(
				_BODIES,
				lambda i, body: f"struct s{i} {{ {body.members} }} v{i} = {{{body.values}}};",
				lambda i, body: f"struct s{i} {{ {body.members} }} w{i} = {{{body.values}}};",
			)
		case Sharing.TYPEDEF_AND_VARIABLE:
			return _pairs(
				_BODIES,
				lambda i, body: (
					f"typedef struct {{ {body.members} }} t{i}; t{i} v{i} = {{{body.values}}};"
				),
				lambda i, body: f"typedef struct {{ {body.members} }} t{i}; t{i} v{i};",
			)
		case Sharing.NESTED_STRUCTURE_AND_VARIABLE:
			return _pairs(
				_BODIES,
				lambda i, body: (
					f"{_outer(i, body)} v{i} = {{1, {{{body.within or body.values}}}}};"
				),
				lambda i, body: f"{_outer(i, body)} v{i};",
			)
		case Sharing.ARRAY_OF_STRUCTURES:
			return _pairs(
				_BODIES,
				lambda i, body: (
					f"struct s{i} {{ {body.members} }} v{i}[3] = {{{{{body.within or body.values}}}}};"
				),
				lambda i, body: f"struct s{i} {{ {body.members} }} v{i}[3];",
			)
		case Sharing.LABEL_OF_THE_FIRST:
			return _pairs(
				_BODIES,
				lambda i, body: f"struct s{i} {{ {body.members} }} v{i} = {{{body.values}}};",
				lambda i, body: f'struct t{i} {{ {body.members} }} w{i} __asm__("v{i}");',
			)
		case Sharing.LABEL_OF_THE_SECOND:
			return _pairs(
				_BODIES,
				lambda i, body: f"struct s{i} {{ {body.members} }} v{i};",
				lambda i, body: (
					f'struct t{i} {{ {body.members} }} w{i} __asm__("v{i}") = {{{body.values}}};'
				),
			)
		case Sharing.VARIABLE_OF_ANY_TYPE:
			return _pairs(
				_VARIABLES,
				lambda i, variable: f"{variable.members[:-1]} = {variable.values};".replace(
					"NAME", f"v{i}"
				),
				lambda i, variable: variable.members.replace("NAME", f"v{i}"),
			)
		case _ as unreachable:
			assert_never(unreachable)


def _outer(index: int, body: Body) -> str:
	return f"struct i{index} {{ {body.members} }}; struct s{index} {{ int n; struct i{index} in; }}"


def _pairs(
	bodies: tuple[Body, ...],
	first: Callable[[int, Body], str],
	second: Callable[[int, Body], str],
) -> Units:
	"""One pair for each two bodies."""
	return Units(
		first=_PRELUDE
		+ "\n".join(first(index, one) for index, (one, _) in enumerate(product(bodies, bodies)))
		+ "\nint main(void) { return 0; }\n",
		second=_PRELUDE
		+ "\n".join(
			second(index, other) for index, (_, other) in enumerate(product(bodies, bodies))
		),
	)
