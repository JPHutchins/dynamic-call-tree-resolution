# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Whether a build's alias dumps cover the code its units compile."""

from __future__ import annotations

from itertools import chain, groupby
from typing import TYPE_CHECKING

from elftools.elf.elffile import ELFFile
from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.gcc_dumps.names import table_symbols
from dynamic_call_tree_resolution.loader.sections import elf_symbol_table

if TYPE_CHECKING:
	from collections.abc import Iterator
	from pathlib import Path

	from dynamic_call_tree_resolution.gcc_dumps.dump import DumpFunction
	from dynamic_call_tree_resolution.gcc_dumps.units import DumpedUnit


class ParsedUnit(Struct):
	"""A unit, with the functions of its alias dump and those its object defines."""

	dumped: DumpedUnit
	functions: tuple[DumpFunction, ...]
	defined: tuple[frozenset[str], ...]
	"""Each function as the names of its aliases; none for a unit the build never compiled."""


class _SymbolAddress(Struct, order=True):
	"""Where a symbol is in its object."""

	section: str
	address: int


class _FunctionSymbol(Struct, order=True):
	"""A defined function's symbol: a function's aliases share its address."""

	at: _SymbolAddress
	name: str


def check_functions(units: tuple[ParsedUnit, ...]) -> None:
	"""Check that each unit's dump has exactly the functions its object defines.

	Raises:
		ValueError: when a defined function has no dump, as GCC dumps only what it optimizes, or a
			dumped function is not defined, as in a stale dump.
	"""
	undumped = tuple(flatmap(_undumped, units))
	if undumped:
		raise ValueError(
			f"{len(undumped)} functions have no alias dump, such as {undumped[0]}: GCC dumps "
			"only the functions it optimizes"
		)
	stale = tuple(flatmap(_stale, units))
	if stale:
		raise ValueError(
			f"{len(stale)} dumped functions are not in their objects, such as {stale[0]}: the "
			"dumps are stale, rebuild"
		)


def _undumped(unit: ParsedUnit) -> Iterator[str]:
	symbols = frozenset(function.symbol for function in unit.functions)
	return (
		f"{min(aliases)} of {unit.dumped.unit}"
		for aliases in unit.defined
		if aliases.isdisjoint(symbols)
	)


def _stale(unit: ParsedUnit) -> Iterator[str]:
	return (
		f"{function.symbol} of {unit.dumped.unit}"
		for function in unit.functions
		if not any(function.symbol in aliases for aliases in unit.defined)
	)


def dumped_names(unit: ParsedUnit) -> Iterator[str]:
	symbols = frozenset(function.symbol for function in unit.functions)
	return chain.from_iterable(
		aliases for aliases in chain(unit.defined, (symbols,)) if not aliases.isdisjoint(symbols)
	)


def defined_functions(object_path: Path) -> tuple[frozenset[str], ...]:
	"""The functions an object defines, each as the names of the symbols at its address."""
	with object_path.open("rb") as stream:
		return tuple(
			frozenset(symbol.name for symbol in group)
			for _, group in groupby(
				sorted(
					_FunctionSymbol(
						at=_SymbolAddress(
							section=str(symbol["st_shndx"]), address=symbol["st_value"]
						),
						name=symbol.name,
					)
					for symbol in table_symbols(elf_symbol_table(ELFFile(stream)))
					if symbol["st_info"]["type"] == "STT_FUNC" and symbol["st_shndx"] != "SHN_UNDEF"
				),
				key=_symbol_address,
			)
		)


def _symbol_address(symbol: _FunctionSymbol) -> _SymbolAddress:
	return symbol.at
