# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Whether a build's alias dumps cover the code its units compile."""

from __future__ import annotations

from functools import partial
from itertools import chain, groupby
from typing import TYPE_CHECKING, Final

from elftools.elf.elffile import ELFFile
from elftools.elf.relocation import RelocationSection
from elftools.elf.sections import SymbolTableSection
from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.gcc_dumps.symbols import table_symbols
from dynamic_call_tree_resolution.loader.relocations import reference_types
from dynamic_call_tree_resolution.loader.sections import (
	SHF_EXECINSTR,
	elf_symbol_table,
	mapping_markers,
)
from dynamic_call_tree_resolution.model import Machine

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator
	from pathlib import Path

	from elftools.elf.sections import Section

	from dynamic_call_tree_resolution.gcc_dumps.dump import DumpFunction
	from dynamic_call_tree_resolution.gcc_dumps.units import AssemblyUnit, BuildUnits, DumpedUnit

_LINK_TIME_CODE: Final = ".gnu.lto_"


class DefinedFunction(Struct):
	"""A function an object defines, by the names of the symbols at its address."""

	names: frozenset[str]
	strong: frozenset[str]
	"""Those that no other unit's symbol can replace in the link."""
	local: frozenset[str]


class ParsedUnit(Struct):
	"""A unit, with the functions of its alias dump and those its object defines."""

	dumped: DumpedUnit
	functions: tuple[DumpFunction, ...]
	defined: tuple[DefinedFunction, ...]
	"""None for a unit the build never compiled."""


class MissingObject(Struct):
	"""A unit the build lists and has no object for."""

	unit: str


class AssemblyTakesFunctions(Struct):
	"""An assembly unit whose code takes the addresses of C functions, which it may store."""

	unit: str
	functions: tuple[str, ...]


type Uncovered = MissingObject | AssemblyTakesFunctions


class _SymbolAddress(Struct, order=True):
	"""Where a symbol is in its object."""

	section: str
	address: int


class _FunctionSymbol(Struct, order=True):
	"""A defined function's symbol: a function's aliases share its address."""

	at: _SymbolAddress
	name: str
	binding: str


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


def check_code(units: tuple[ParsedUnit, ...]) -> None:
	"""Check that no unit without a dump has code.

	Raises:
		ValueError: when an object without a dump holds code, or what the link makes code of.
	"""
	undumped = tuple(
		unit.dumped.unit
		for unit in units
		if unit.dumped.dump is None
		and unit.dumped.object.exists()
		and _has_code(unit.dumped.object)
	)
	if undumped:
		raise ValueError(
			f"{len(undumped)} units have code and no alias dump, such as {undumped[0]}: what they "
			"store would be left out"
		)


def uncovered(units: BuildUnits, dumped: frozenset[str]) -> Iterator[Uncovered]:
	"""The units that may store what no dump shows."""
	return chain(
		(MissingObject(unit.unit) for unit in units.c if not unit.object.exists()),
		(MissingObject(unit.unit) for unit in units.assembly if not unit.object.exists()),
		flatmap(partial(_taken_functions, dumped), units.assembly),
	)


def dumped_names(unit: ParsedUnit) -> Iterator[str]:
	return flatmap(_every_name, _dumped_functions(unit))


def linked_names(unit: ParsedUnit) -> Iterator[str]:
	"""The names by which any unit surely calls one of this unit's functions.

	The link may put another function in place of a weak one.
	"""
	return flatmap(_strong_names, _dumped_functions(unit))


def local_names(unit: ParsedUnit) -> Iterator[str]:
	"""The names by which only this unit calls one of its functions."""
	return flatmap(_local_names, _dumped_functions(unit))


def defined_functions(object_path: Path) -> tuple[DefinedFunction, ...]:
	"""The functions an object defines."""
	with object_path.open("rb") as stream:
		return tuple(
			_defined_function(tuple(group))
			for _, group in groupby(
				sorted(
					_FunctionSymbol(
						at=_SymbolAddress(
							section=str(symbol["st_shndx"]), address=symbol["st_value"]
						),
						name=symbol.name,
						binding=symbol["st_info"]["bind"],
					)
					for symbol in table_symbols(elf_symbol_table(ELFFile(stream)))
					if symbol["st_info"]["type"] == "STT_FUNC" and symbol["st_shndx"] != "SHN_UNDEF"
				),
				key=_symbol_address,
			)
		)


def _undumped(unit: ParsedUnit) -> Iterator[str]:
	symbols = _dumped_symbols(unit)
	return (
		f"{min(function.names)} of {unit.dumped.unit}"
		for function in unit.defined
		if function.names.isdisjoint(symbols)
	)


def _stale(unit: ParsedUnit) -> Iterator[str]:
	return (
		f"{function.symbol} of {unit.dumped.unit}"
		for function in unit.functions
		if not any(function.symbol in defined.names for defined in unit.defined)
	)


def _dumped_symbols(unit: ParsedUnit) -> frozenset[str]:
	return frozenset(function.symbol for function in unit.functions)


def _dumped_functions(unit: ParsedUnit) -> Iterator[DefinedFunction]:
	symbols = _dumped_symbols(unit)
	return (function for function in unit.defined if not function.names.isdisjoint(symbols))


def _every_name(function: DefinedFunction) -> frozenset[str]:
	return function.names


def _strong_names(function: DefinedFunction) -> frozenset[str]:
	return function.strong


def _local_names(function: DefinedFunction) -> frozenset[str]:
	return function.local


def _has_code(object_path: Path) -> bool:
	with object_path.open("rb") as stream:
		elf = ELFFile(stream)
		data = _data_sections(elf)
		return any(
			_is_code(section)
			for index, section in enumerate(elf.iter_sections())
			if index not in data or _object_bytes(elf, index) < section.header.sh_size
		)


def _object_bytes(elf: ELFFile, section: int) -> int:
	"""The size of a section's variables, counting aliases once: assembly may give it no variable."""
	return sum(
		{
			symbol["st_value"]: symbol["st_size"]
			for symbol in table_symbols(elf_symbol_table(elf))
			if symbol["st_info"]["type"] == "STT_OBJECT" and symbol["st_shndx"] == section
		}.values()
	)


def _is_code(section: Section) -> bool:
	return section.header.sh_size > 0 and (
		_executable(section) or section.name.startswith(_LINK_TIME_CODE)
	)


def _taken_functions(
	dumped: frozenset[str], unit: AssemblyUnit
) -> tuple[AssemblyTakesFunctions, ...]:
	functions = tuple(sorted(dumped & _taken_symbols(unit.object))) if unit.object.exists() else ()
	return (AssemblyTakesFunctions(unit.unit, functions),) if functions else ()


def _taken_symbols(object_path: Path) -> frozenset[str]:
	"""The symbols of other units that an object's code refers to other than by a call."""
	with object_path.open("rb") as stream:
		elf = ELFFile(stream)
		calls = reference_types(Machine(elf.header["e_machine"])).calls
		data = _data_sections(elf)
		return frozenset(
			flatmap(
				partial(_referred_symbols, elf, calls),
				(
					section
					for section in elf.iter_sections()
					if isinstance(section, RelocationSection)
					and section["sh_info"] not in data
					and _executable(elf.get_section(section["sh_info"]))
				),
			)
		)


def _referred_symbols(
	elf: ELFFile, calls: frozenset[int], section: RelocationSection
) -> Iterable[str]:
	symbols = elf.get_section(section["sh_link"])
	return (
		(
			symbol.name
			for symbol in (
				symbols.get_symbol(relocation["r_info_sym"])
				for relocation in section.iter_relocations()
				if relocation["r_info_type"] not in calls
			)
			if symbol["st_shndx"] == "SHN_UNDEF"
		)
		if isinstance(symbols, SymbolTableSection)
		else ()
	)


def _data_sections(elf: ELFFile) -> frozenset[int]:
	"""The sections whose mapping symbols mark only data, as a vector table's do."""
	markers = mapping_markers(elf_symbol_table(elf))
	return frozenset(marker.section for marker in markers) - frozenset(
		marker.section for marker in markers if marker.kind != "d"
	)


def _executable(section: Section | None) -> bool:
	return section is not None and bool(section.header.sh_flags & SHF_EXECINSTR)


def _defined_function(symbols: tuple[_FunctionSymbol, ...]) -> DefinedFunction:
	return DefinedFunction(
		names=frozenset(symbol.name for symbol in symbols),
		strong=frozenset(symbol.name for symbol in symbols if symbol.binding == "STB_GLOBAL"),
		local=frozenset(symbol.name for symbol in symbols if symbol.binding == "STB_LOCAL"),
	)


def _symbol_address(symbol: _FunctionSymbol) -> _SymbolAddress:
	return symbol.at
