# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Which of the variables and symbols at one address is the object there."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from salix import Struct

if TYPE_CHECKING:
	from collections.abc import Iterable, Mapping

	from dynamic_call_tree_resolution.model import Address, FunctionSignature


class DataSymbol(Struct):
	"""A symbol that may name data."""

	name: str
	address: Address
	size: int
	is_object: bool
	"""GCC -O0 gives a function's zeroed ``static`` a symbol without a type."""


class PlacedVariable(Struct):
	"""A variable whose DWARF location is an address."""

	name: str
	linkage_name: str | None
	address: Address
	type_name: str
	signature: FunctionSignature | None
	size: int


def undropped(
	symbols: Mapping[Address, tuple[DataSymbol, ...]], variables: tuple[PlacedVariable, ...]
) -> Iterable[PlacedVariable]:
	"""The variables of one address, without those the linker dropped, which keep address 0."""
	here = symbols.get(variables[0].address, ())
	return (
		variable
		for variable in variables
		if variable.address != 0 or _own_symbol(variable, here) is not None
	)


def symbol_size(symbol: DataSymbol) -> int:
	return symbol.size


def _own_symbol(variable: PlacedVariable, here: Iterable[DataSymbol]) -> DataSymbol | None:
	return max(
		(symbol for symbol in here if _names(symbol.name, variable)),
		key=symbol_size,
		default=None,
	)


def _names(symbol_name: str, variable: PlacedVariable) -> bool:
	"""Whether a compiler gives the variable a symbol of this name.

	>>> from dynamic_call_tree_resolution.model import Address
	>>> def named(name, linkage_name=None):
	...     return PlacedVariable(
	...         name=name,
	...         linkage_name=linkage_name,
	...         address=Address(0),
	...         type_name="int",
	...         signature=None,
	...         size=4,
	...     )
	>>> [_names(name, named("ops")) for name in ("ops", "ops.0", "start.ops", "_ZL3ops")]
	[True, True, True, True]
	>>> [_names(name, named("ops")) for name in ("other", "ops_table", "_ZL13ops_table_abc")]
	[False, False, False]
	>>> _names("other", named("ops", "other"))
	True
	"""
	return (
		symbol_name == variable.linkage_name
		or variable.name in symbol_name.split(".")
		or _mangles(symbol_name, variable.name)
	)


def _mangles(symbol_name: str, name: str) -> bool:
	"""Whether the name is the last in a mangled C++ one, where each name follows its length.

	>>> [
	...     _mangles(symbol_name, "calls")
	...     for symbol_name in (
	...         "_ZL5calls",
	...         "_ZN12_GLOBAL__N_15callsE",
	...         "_ZZ3useiE5calls__10_",
	...         "_ZZL3useILi7EEvvE5calls",
	...         "_ZL11calls_table",
	...         "_ZN5calls5tableE",
	...     )
	... ]
	[True, True, True, True, False, False]
	"""
	return (
		re.fullmatch(rf"_Z.*{len(name)}{re.escape(name)}E?(_[0-9]+|__[0-9]+_)?", symbol_name)
		is not None
	)
