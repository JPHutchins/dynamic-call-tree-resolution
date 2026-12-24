# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Which of the variables and symbols at one address is the object there."""

from __future__ import annotations

import re
from itertools import chain
from typing import TYPE_CHECKING

from salix import Struct

from dynamic_call_tree_resolution.composition import unanimous
from dynamic_call_tree_resolution.model import (
	Address,
	DataObject,
	FunctionSignature,
)
from dynamic_call_tree_resolution.points_to.objects import covering_object, object_index_of

if TYPE_CHECKING:
	from collections.abc import Iterable, Mapping

	from elftools.dwarf.die import DIE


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
	type_die: DIE | None
	type_size: int | None
	in_function: bool
	completes_declaration: bool


class Claim(Struct):
	"""A variable that may be the object at its address, and the symbol of its own there."""

	variable: PlacedVariable
	symbol: DataSymbol | None

	@property
	def address(self) -> Address:
		return self.variable.address

	@property
	def name(self) -> str:
		return (
			self.symbol.name
			if self.symbol is not None and self.variable.completes_declaration
			else self.variable.name
		)

	@property
	def size(self) -> int | None:
		return (self.symbol.size if self.symbol is not None else 0) or self.variable.type_size


def claims_at(
	symbols: Mapping[Address, tuple[DataSymbol, ...]], variables: tuple[PlacedVariable, ...]
) -> Iterable[Claim]:
	"""The variables of one address, without those the linker dropped, which keep address 0."""
	here = symbols.get(variables[0].address, ())
	by_name = tuple(Claim(variable, _own_symbol(variable, here)) for variable in variables)
	outside = frozenset(claim.symbol for claim in by_name if not claim.variable.in_function)
	named = frozenset(claim.symbol for claim in by_name)
	unnamed = max((symbol for symbol in here if symbol not in named), key=symbol_size, default=None)
	claims = (
		Claim(claim.variable, None)
		if claim.variable.in_function and claim.symbol in outside
		else Claim(claim.variable, unnamed)
		if unnamed is not None and _renamed(claim, unnamed)
		else claim
		for claim in by_name
	)
	return (claim for claim in claims if claim.address != 0 or claim.symbol is not None)


def unhidden(claims: tuple[Claim, ...], symbol_objects: Iterable[DataObject]) -> Iterable[Claim]:
	"""The claims without a function's locals that only name what another object holds."""
	others = object_index_of(
		chain(
			(_extent(claim) for claim in claims if not _bare_local(claim) and claim.size != 0),
			(symbol_object for symbol_object in symbol_objects if symbol_object.size > 0),
		)
	)
	locals_largest_first = object_index_of(
		sorted(map(_extent, filter(_bare_local, claims)), key=_object_size, reverse=True)
	)
	return (
		claim
		for claim in claims
		if not _bare_local(claim)
		or (
			covering_object(others, claim.address) is None
			and covering_object(locals_largest_first, claim.address) == _extent(claim)
		)
	)


def object_at(claims: tuple[Claim, ...], symbol_object: DataObject | None) -> DataObject:
	"""The object of one address, typed as its symbol's namesakes are, else as every claim is."""
	sized = tuple(claim for claim in claims if claim.size != 0)
	if not sized and symbol_object is not None and symbol_object.size > 0:
		return symbol_object
	candidates = sized or (max(claims, key=_preference),)
	named = tuple(filter(_named_as_symbol, candidates))
	deciding = named or candidates
	size_here = symbol_object.size if symbol_object is not None else 0
	return DataObject(
		name=max(deciding, key=_preference).name,
		address=claims[0].address,
		size=max(claim.size if claim.size is not None else size_here for claim in candidates),
		type_name=unanimous((claim.variable.type_name for claim in deciding), None),
		signature=unanimous((claim.variable.signature for claim in deciding), None),
	)


def symbol_size(symbol: DataSymbol) -> int:
	return symbol.size


def _renamed(claim: Claim, unnamed: DataSymbol) -> bool:
	"""Whether the symbol may be the variable's under another name, as an asm label gives it."""
	return (
		claim.symbol is None
		and not claim.variable.in_function
		and claim.address != 0
		and 0 < (claim.variable.type_size or 0) <= unnamed.size
	)


def _own_symbol(variable: PlacedVariable, here: Iterable[DataSymbol]) -> DataSymbol | None:
	return max(
		(symbol for symbol in here if is_named_for(symbol.name, variable)),
		key=symbol_size,
		default=None,
	)


def is_named_for(symbol_name: str, variable: PlacedVariable) -> bool:
	"""Whether a compiler gives the variable a symbol of this name.

	>>> def named(name, linkage_name=None, in_function=False):
	...     return PlacedVariable(
	...         name=name,
	...         linkage_name=linkage_name,
	...         address=Address(0),
	...         type_name="int",
	...         signature=None,
	...         type_die=None,
	...         type_size=4,
	...         in_function=in_function,
	...         completes_declaration=False,
	...     )
	>>> [is_named_for(name, named("ops")) for name in ("ops", "ops.0", "start.ops", "_ZL3ops")]
	[True, True, True, True]
	>>> [is_named_for(name, named("ops")) for name in ("other", "ops_table", "_ZL13ops_table_abc")]
	[False, False, False]
	>>> is_named_for("other", named("ops", "other"))
	True
	>>> [is_named_for(name, named("ops", in_function=True)) for name in ("ops", "ops.0", "start.ops")]
	[False, True, True]
	"""
	return (
		symbol_name == variable.linkage_name
		or (
			variable.name in symbol_name.split(".")
			and not (variable.in_function and variable.name == symbol_name)
		)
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
	...         "_ZZL3useILi7EEiiE5calls.0",
	...         "_ZL11calls_table",
	...         "_ZN5calls5tableE",
	...     )
	... ]
	[True, True, True, True, True, False, False]
	"""
	return (
		re.fullmatch(rf"_Z.*{len(name)}{re.escape(name)}E?(_[0-9]+|__[0-9]+_)?(\..+)?", symbol_name)
		is not None
	)


def _bare_local(claim: Claim) -> bool:
	"""Whether the variable may only name what another object holds, as a local that copies it does."""
	return claim.variable.in_function and claim.symbol is None


def _extent(claim: Claim) -> DataObject:
	return DataObject(
		name="", address=claim.address, size=claim.size or 0, type_name=None, signature=None
	)


def _object_size(data_object: DataObject) -> int:
	return data_object.size


def _named_as_symbol(claim: Claim) -> bool:
	return claim.symbol is not None and claim.symbol.name == claim.variable.name


class _Preference(Struct, order=True):
	owns_symbol: bool
	size: int
	name: str
	"""So that the order of the debug information decides nothing."""


def _preference(claim: Claim) -> _Preference:
	return _Preference(owns_symbol=claim.symbol is not None, size=claim.size or 0, name=claim.name)
