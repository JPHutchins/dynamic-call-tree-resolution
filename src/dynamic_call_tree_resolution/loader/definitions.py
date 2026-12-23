# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""What the symbol table and DWARF tell of who defines each function."""

from __future__ import annotations

from collections import Counter
from enum import IntEnum, StrEnum
from functools import partial
from itertools import accumulate, chain, groupby, islice
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from salix import Struct, replace

from dynamic_call_tree_resolution.loader.dwarf import (
	attr_string,
	die_name,
	die_origin,
	int_value,
	string_value,
)
from dynamic_call_tree_resolution.loader.functions import (
	code_start,
	defines_function,
	low_pc,
	subprograms_with_code,
	subprograms_without_code,
)
from dynamic_call_tree_resolution.model import Address, SourceLocation

if TYPE_CHECKING:
	from collections.abc import Collection, Mapping

	from elftools.dwarf.compileunit import CompileUnit
	from elftools.dwarf.die import DIE, AttributeValue
	from elftools.dwarf.dwarfinfo import DWARFInfo
	from elftools.elf.sections import Symbol, SymbolTableSection

	from dynamic_call_tree_resolution.model import Machine


class CompilationUnit(Struct, order=True):
	"""One compilation, as DWARF names it."""

	source: str
	directory: str
	"""Where the compiler ran; empty when DWARF doesn't say."""
	recorded: bool
	"""``False`` when the options DWARF lists don't ask GCC for stack usage or a call graph."""
	shares_functions: bool = True
	"""Whether several units may define a function of its language, for the linker to keep one."""


class Declaration(Struct, order=True):
	"""A function's declaration, within the compilation unit that defines it."""

	unit: CompilationUnit
	location: SourceLocation
	name: str = ""
	"""What the unit calls it; empty when only the line table gives its place."""


class Binding(StrEnum):
	"""Which other units a symbol is visible to, and whether they may replace it."""

	LOCAL = "local"
	GLOBAL = "global"
	WEAK = "weak"


class FunctionSymbol(Struct, order=True):
	"""One symbol of a function."""

	start: Address
	binding: Binding
	file: str
	"""The ``STT_FILE`` symbol a local one follows; empty for any other."""


def compilation_units(dwarf: DWARFInfo | None) -> frozenset[CompilationUnit]:
	return frozenset(map(compilation_unit, dwarf.iter_CUs() if dwarf is not None else ()))


def compilation_unit(unit: CompileUnit) -> CompilationUnit:
	attributes = unit.get_top_DIE().attributes
	return CompilationUnit(
		source=_path(attributes["DW_AT_name"]) if "DW_AT_name" in attributes else "",
		directory=_path(attributes["DW_AT_comp_dir"]) if "DW_AT_comp_dir" in attributes else "",
		recorded=_records(
			string_value(attributes["DW_AT_producer"]) if "DW_AT_producer" in attributes else ""
		),
		shares_functions="DW_AT_language" not in attributes
		or int_value(attributes["DW_AT_language"]) not in _CLanguage,
	)


class _CLanguage(IntEnum):
	"""The ``DW_AT_language`` of each version of C."""

	C89 = 0x01
	C = 0x02
	C99 = 0x0C
	C11 = 0x1D
	C17 = 0x2C
	C23 = 0x3E


def _path(attribute: AttributeValue) -> str:
	"""A path as the file system has it, which need not be UTF-8."""
	return (
		attribute.value.decode(errors="surrogateescape")
		if isinstance(attribute.value, bytes)
		else string_value(attribute)
	)


def _records(producer: str) -> bool:
	"""Whether a unit's compiler may have written ``.su`` or ``.ci`` records.

	>>> _records("GNU C23 14.3.0 -mthumb -g -O2"), _records("GNU C23 14.3.0 -g -fstack-usage")
	(False, True)
	>>> _records("GNU C23 14.3.0"), _records("clang version 19.1.7")
	(True, True)
	"""
	options = frozenset(option.split("=")[0] for option in producer.split() if option[0] == "-")
	return (
		not producer.startswith("GNU ")
		or not options
		or not options.isdisjoint({"-fstack-usage", "-fcallgraph-info"})
	)


def declarations(dwarf: DWARFInfo | None) -> dict[Address, tuple[Declaration, ...]]:
	"""Every unit's declaration of each function, absent when a unit gives its copy no place.

	The linker keeps one copy of a C++ inline, and may point the entries of the others at it.
	"""
	if dwarf is None:
		return {}
	units = _units(dwarf)
	declared = {
		address: tuple(_declaration(units, die) for die in dies)
		for address, dies in groupby(sorted(subprograms_with_code(dwarf), key=low_pc), key=low_pc)
	}
	return {
		address: tuple(declaration for declaration in copies if declaration is not None)
		for address, copies in declared.items()
		if None not in copies
	}


class CodeOrigins(Struct):
	"""What tells whose copy of a function the image has."""

	files: Mapping[Address, str]
	"""The ``STT_FILE`` symbol that the Arm mapping symbol at an address follows, if it is the only
	one of its name."""
	unshared: frozenset[Address]
	"""The functions that no other unit may have a copy of, whatever their language."""


def code_origins(
	dwarf: DWARFInfo | None,
	symtab: SymbolTableSection | None,
	external: Mapping[str, frozenset[Address]],
	machine: Machine,
) -> CodeOrigins:
	symbols = tuple(symtab.iter_symbols() if symtab is not None else ())
	linked = Counter(symbol.name for symbol in symbols if symbol["st_info"]["type"] == "STT_FILE")
	functions = tuple(
		_function_symbol(symbol, "", machine) for symbol in symbols if defines_function(symbol)
	)
	bound = {
		binding: frozenset(symbol.start for symbol in functions if symbol.binding is binding)
		for binding in Binding
	}
	described = frozenset(
		code_start(low_pc(die), machine)
		for die in (subprograms_with_code(dwarf) if dwarf is not None else ())
	)
	shared = bound[Binding.WEAK] | (
		frozenset(chain.from_iterable(external.values())) - bound[Binding.GLOBAL]
	)
	return CodeOrigins(
		files={
			Address(symbol["st_value"]): file
			for symbol, file in zip(symbols, accumulate(symbols, _file, initial=""), strict=False)
			if symbol.name.startswith(("$t", "$a")) and linked[file] == 1
		},
		unshared=(bound[Binding.GLOBAL] | described) - shared,
	)


def undescribed_copy(
	origins: CodeOrigins, start: Address, copies: Collection[Declaration]
) -> tuple[Declaration, ...]:
	"""A declaration in a unit that nothing describes, unless it can't be that unit's code."""
	return (
		()
		if start in origins.unshared
		or not any(copy.unit.shares_functions for copy in copies)
		or origins.files.get(start) in {PurePosixPath(copy.unit.source).name for copy in copies}
		else tuple(
			replace(copy, unit=CompilationUnit(source="", directory="", recorded=False))
			for copy in islice(copies, 1)
		)
	)


def dropped(dwarf: DWARFInfo | None) -> frozenset[Declaration]:
	if dwarf is None:
		return frozenset()
	declared = map(partial(_declaration, _units(dwarf)), subprograms_without_code(dwarf))
	return frozenset(declaration for declaration in declared if declaration is not None)


def external_names(dwarf: DWARFInfo | None, machine: Machine) -> dict[str, frozenset[Address]]:
	if dwarf is None:
		return {}
	return {
		name: frozenset(entry.start for entry in group)
		for name, group in groupby(
			sorted(
				_External(name=die_name(die), start=code_start(low_pc(die), machine))
				for die in subprograms_with_code(dwarf)
				if _inherited(die, "DW_AT_external") is not None
			),
			key=_external_name,
		)
	}


class _External(Struct, order=True):
	"""A function's start under its external name."""

	name: str
	start: Address


def _external_name(external: _External) -> str:
	return external.name


class _Unit(Struct):
	"""One compilation, and its line table's file names by number."""

	unit: CompilationUnit
	files: Mapping[int, str]


def _units(dwarf: DWARFInfo) -> Mapping[int, _Unit]:
	return {
		unit.cu_offset: _Unit(unit=compilation_unit(unit), files=file_names(dwarf, unit))
		for unit in dwarf.iter_CUs()
	}


def _declaration(units: Mapping[int, _Unit], die: DIE) -> Declaration | None:
	location = _declared_location(units, die)
	return (
		Declaration(unit=units[die.cu.cu_offset].unit, location=location, name=die_name(die))
		if location is not None
		else None
	)


def _declared_location(units: Mapping[int, _Unit], die: DIE) -> SourceLocation | None:
	line = _inherited(die, "DW_AT_decl_line")
	file = _inherited(die, "DW_AT_decl_file")
	column = _inherited(die, "DW_AT_decl_column")
	file_name = (
		units[file.cu.cu_offset].files.get(int_value(file.attributes["DW_AT_decl_file"]))
		if file is not None
		else None
	)
	return (
		SourceLocation(
			file=file_name,
			line=int_value(line.attributes["DW_AT_decl_line"]),
			column=int_value(column.attributes["DW_AT_decl_column"]) if column is not None else 0,
		)
		if line is not None and file_name is not None
		else None
	)


def file_names(dwarf: DWARFInfo, unit: CompileUnit) -> dict[int, str]:
	program = dwarf.line_program_for_CU(unit)
	return (
		{
			index + (0 if program["version"] >= 5 else 1): PurePosixPath(
				attr_string(entry.name)
			).name
			for index, entry in enumerate(program["file_entry"])
		}
		if program is not None
		else {}
	)


def _inherited(die: DIE, attribute: str) -> DIE | None:
	"""The entry that says it: one leaves out what it shares with the one it completes."""
	origin = die_origin(die)
	return (
		die
		if attribute in die.attributes
		else _inherited(origin, attribute)
		if origin is not None
		else None
	)


class _NamedSymbol(Struct, order=True):
	"""A function symbol under its name."""

	name: str
	symbol: FunctionSymbol


def function_symbols(
	symtab: SymbolTableSection | None, machine: Machine
) -> dict[str, frozenset[FunctionSymbol]]:
	symbols = tuple(symtab.iter_symbols() if symtab is not None else ())
	named = (
		_NamedSymbol(name=symbol.name, symbol=_function_symbol(symbol, file, machine))
		for symbol, file in zip(symbols, accumulate(symbols, _file, initial=""), strict=False)
		if defines_function(symbol)
	)
	return {
		name: frozenset(entry.symbol for entry in group)
		for name, group in groupby(sorted(named), key=_name)
	}


def _file(current: str, symbol: Symbol) -> str:
	return symbol.name if symbol["st_info"]["type"] == "STT_FILE" else current


def _function_symbol(symbol: Symbol, file: str, machine: Machine) -> FunctionSymbol:
	start = code_start(Address(symbol["st_value"]), machine)
	match symbol["st_info"]["bind"]:
		case "STB_LOCAL":
			return FunctionSymbol(start=start, binding=Binding.LOCAL, file=file)
		case "STB_WEAK":
			return FunctionSymbol(start=start, binding=Binding.WEAK, file="")
		case _:
			return FunctionSymbol(start=start, binding=Binding.GLOBAL, file="")


def _name(named: _NamedSymbol) -> str:
	return named.name
