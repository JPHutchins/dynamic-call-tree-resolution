# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""The symbols of the functions and variables a unit names in C."""

from __future__ import annotations

import re
from functools import partial
from itertools import chain, groupby
from typing import TYPE_CHECKING, Final

from elftools.elf.relocation import RelocationSection
from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap, merged
from dynamic_call_tree_resolution.loader.dwarf import (
	BLOCK_FORMS,
	DW_OP_ADDR,
	die_origin,
	exprloc,
	int_value,
	string_value,
)
from dynamic_call_tree_resolution.loader.layouts import die_type, strip_qualifiers
from dynamic_call_tree_resolution.loader.sections import elf_byte_order, elf_symbol_table
from dynamic_call_tree_resolution.model import ANONYMOUS

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping

	from elftools.dwarf.die import DIE
	from elftools.elf.elffile import ELFFile
	from elftools.elf.sections import Symbol, SymbolTableSection

	from dynamic_call_tree_resolution.gcc_dumps.dump import DumpFunction

_NUMBERED: Final = re.compile(r"^[A-Za-z_][\w$]*\.\d+$")
_BUILTIN_PREFIX: Final = "__builtin_"
_OPERAND_OFFSET: Final = 2
"""From a location's offset to its address: the block's length, then ``DW_OP_addr``."""


class NamedSymbol(Struct, order=True):
	"""A symbol, by the name C code uses for it."""

	name: str
	symbol: str


def function_symbols(
	dies: Iterable[DIE], functions: Iterable[DumpFunction]
) -> Mapping[str, frozenset[str]]:
	"""The symbols each function name of the unit may stand for: a nested function can share one.

	The dump tells a definition's symbol, which the debug information leaves out for a clone, a
	nested function, and a static function with a label.
	"""
	dumped = tuple(functions)
	names = frozenset(function.name for function in dumped)
	return grouped_symbols(
		chain(
			(NamedSymbol(name=function.name, symbol=function.symbol) for function in dumped),
			flatmap(partial(_declared_function, names), dies),
		)
	)


def _declared_function(dumped: frozenset[str], die: DIE) -> tuple[NamedSymbol, ...]:
	if die.tag != "DW_TAG_subprogram" or "DW_AT_name" not in die.attributes:
		return ()
	name = c_name(die)
	symbol = label_name(die) or name
	if name in dumped and "DW_AT_declaration" not in die.attributes:
		return ()
	return (
		NamedSymbol(name=name, symbol=symbol),
		*((NamedSymbol(name=symbol, symbol=symbol),) if name.startswith(_BUILTIN_PREFIX) else ()),
	)


def c_name(die: DIE) -> str:
	"""The name C code uses, where ``die_name`` prefers a label's."""
	origin = die_origin(die)
	return (
		string_value(die.attributes["DW_AT_name"])
		if "DW_AT_name" in die.attributes
		else ANONYMOUS
		if origin is None
		else c_name(origin)
	)


def label_name(die: DIE) -> str | None:
	"""The symbol a label gives, if any: GCC writes it by another name before DWARF 4."""
	return next(
		(
			string_value(die.attributes[attribute])
			for attribute in ("DW_AT_linkage_name", "DW_AT_MIPS_linkage_name")
			if attribute in die.attributes
		),
		None,
	)


def grouped_symbols(symbols: Iterable[NamedSymbol]) -> Mapping[str, frozenset[str]]:
	return {
		name: frozenset(named.symbol for named in group)
		for name, group in groupby(sorted(symbols), key=_name)
	}


def _name(named: NamedSymbol) -> str:
	return named.name


class _Position(Struct, order=True):
	"""Where a symbol is in its object."""

	section: int
	offset: int


class _PlacedSymbol(Struct, order=True):
	"""A variable's symbol, by its position."""

	position: _Position
	name: str
	sized: bool


class _Relocation(Struct):
	"""What the linker adds to an address in the debug information."""

	symbol: int
	"""Its index in the object's symbol table."""
	added: bool
	"""Whether pyelftools adds the symbol's address itself, as it does for a RELA table."""


class ObjectVariables(Struct):
	"""An object's variables, as its debug information finds them."""

	symbols: Mapping[_Position, tuple[_PlacedSymbol, ...]]
	relocations: Mapping[int, _Relocation]
	"""By the address's offset in ``.debug_info``."""
	symtab: SymbolTableSection | None
	elf: ELFFile


def object_variables(elf: ELFFile) -> ObjectVariables:
	symtab = elf_symbol_table(elf)
	return ObjectVariables(
		symbols={
			position: tuple(group)
			for position, group in groupby(sorted(_placed_symbols(symtab)), key=_position)
		},
		relocations=_relocations(elf),
		symtab=symtab,
		elf=elf,
	)


def variable_symbol_at(variables: ObjectVariables, die: DIE) -> frozenset[str]:
	"""The symbols at the address the debug information gives a variable, if it gives one."""
	location = die.attributes.get("DW_AT_location")
	if location is None or location.form not in BLOCK_FORMS:
		return frozenset()
	expression = exprloc(location)
	relocation = variables.relocations.get(location.offset + _OPERAND_OFFSET)
	if expression[:1] != [DW_OP_ADDR] or relocation is None or variables.symtab is None:
		return frozenset()
	symbol = variables.symtab.get_symbol(relocation.symbol)
	section = symbol["st_shndx"]
	return (
		_names(
			die,
			variables.symbols.get(
				_Position(
					section=section,
					offset=(0 if relocation.added else symbol["st_value"])
					+ int.from_bytes(bytes(expression[1:]), elf_byte_order(variables.elf)),
				),
				(),
			),
		)
		if isinstance(section, int)
		else frozenset()
	)


def numbered_symbols(symtab: SymbolTableSection | None) -> Iterator[NamedSymbol]:
	"""Each symbol that GCC numbers, as it does a function-scope static's, by the name before it."""
	return (
		NamedSymbol(name=symbol.name.rsplit(".", 1)[0], symbol=symbol.name)
		for symbol in table_symbols(symtab)
		if symbol["st_info"]["type"] in ("STT_OBJECT", "STT_TLS") and _NUMBERED.match(symbol.name)
	)


def _names(die: DIE, symbols: tuple[_PlacedSymbol, ...]) -> frozenset[str]:
	"""The symbols a variable may have, of those at its address.

	A variable of an empty type is where the next one starts.
	"""
	return (
		frozenset(symbol.name for symbol in symbols if symbol.name.split(".", 1)[0] == c_name(die))
		or frozenset(symbol.name for symbol in symbols if symbol.sized != _is_empty(die))
		or frozenset(symbol.name for symbol in symbols)
	)


def _is_empty(variable: DIE) -> bool:
	declared = strip_qualifiers(die_type(variable))
	size = declared.attributes.get("DW_AT_byte_size") if declared is not None else None
	return size is not None and int_value(size) == 0


def _position(placed: _PlacedSymbol) -> _Position:
	return placed.position


def _placed_symbols(symtab: SymbolTableSection | None) -> Iterator[_PlacedSymbol]:
	return flatmap(_placed_symbol, table_symbols(symtab))


def _placed_symbol(symbol: Symbol) -> tuple[_PlacedSymbol, ...]:
	section = symbol["st_shndx"]
	return (
		(
			_PlacedSymbol(
				position=_Position(section=section, offset=symbol["st_value"]),
				name=symbol.name,
				sized=symbol["st_size"] > 0,
			),
		)
		if symbol["st_info"]["type"] == "STT_OBJECT" and isinstance(section, int)
		else ()
	)


def _relocations(elf: ELFFile) -> Mapping[int, _Relocation]:
	return merged(
		_table_relocations(table)
		for table in elf.iter_sections()
		if isinstance(table, RelocationSection)
		and table.name in (".rel.debug_info", ".rela.debug_info")
	)


def _table_relocations(table: RelocationSection) -> Mapping[int, _Relocation]:
	added = table.is_RELA()
	return {
		relocation["r_offset"]: _Relocation(symbol=relocation["r_info_sym"], added=added)
		for relocation in table.iter_relocations()
	}


def table_symbols(symtab: SymbolTableSection | None) -> Iterable[Symbol]:
	return symtab.iter_symbols() if symtab is not None else ()
