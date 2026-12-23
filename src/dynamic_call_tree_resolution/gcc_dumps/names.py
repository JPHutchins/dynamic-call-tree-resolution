# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""What one unit's object says about the names its alias dump uses."""

from __future__ import annotations

from enum import IntEnum
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING, Final

from elftools.elf.elffile import ELFFile
from salix import Struct, replace

from dynamic_call_tree_resolution.composition import flatmap, merged
from dynamic_call_tree_resolution.gcc_dumps.symbols import (
	NamedSymbol,
	c_name,
	function_symbols,
	grouped_symbols,
	label_name,
	numbered_symbols,
	object_variables,
	table_symbols,
	variable_symbol_at,
)
from dynamic_call_tree_resolution.gcc_dumps.typedefs import (
	Ambiguous,
	Record,
	ambiguous_types,
	record_typedefs,
)
from dynamic_call_tree_resolution.gcc_dumps.unnamed import UnitRecords, unnamed_records
from dynamic_call_tree_resolution.loader.dwarf import die_name, every_die, int_value
from dynamic_call_tree_resolution.loader.layouts import (
	die_type,
	layout_name,
	structure_layouts,
)
from dynamic_call_tree_resolution.model import FUNCTION_POINTER

if TYPE_CHECKING:
	from collections.abc import Iterable, Mapping
	from pathlib import Path

	from elftools.dwarf.die import DIE
	from elftools.dwarf.dwarfinfo import DWARFInfo

	from dynamic_call_tree_resolution.gcc_dumps.dump import DumpFunction
	from dynamic_call_tree_resolution.gcc_dumps.symbols import ObjectVariables
	from dynamic_call_tree_resolution.gcc_dumps.typedefs import NamedRecord
	from dynamic_call_tree_resolution.gcc_dumps.unnamed import Place, SharedName, UnnamedRecord
	from dynamic_call_tree_resolution.model import StructureLayout

_SPLIT: Final = frozenset({"DW_AT_dwo_name", "DW_AT_GNU_dwo_name"})


class _CLanguage(IntEnum):
	"""The DWARF language codes of C."""

	DW_LANG_C89 = 0x01
	DW_LANG_C = 0x02
	DW_LANG_C99 = 0x0C
	DW_LANG_C11 = 0x1D
	DW_LANG_C17 = 0x2C
	DW_LANG_C23 = 0x3E


class UnitTypes(Struct):
	"""What one unit's own debug information says about the names its dump uses."""

	layouts: Mapping[str, StructureLayout]
	typedefs: Mapping[str, Record]
	"""Each typedef of a structure or union, by the typedef's name."""
	variables: Mapping[str, str]
	"""Each file-scope variable's type, as ``DataObject.type_name`` names it."""
	functions: Mapping[str, frozenset[str]]
	"""The symbols each function name may stand for: with one, the name is certain."""
	symbols: Mapping[str, str]
	"""Each file-scope variable's symbol."""
	statics: Mapping[str, str]
	"""The symbol of each function-scope static whose name no other one in the unit shares."""
	typed: bool = True
	"""Whether the debug information describes types and locals, which ``-g1`` leaves out."""
	ambiguous: frozenset[str] = frozenset()
	"""The typedefs, tags and layout keys that can each stand for two records."""
	function_members: frozenset[str] = frozenset()
	"""The names of the members, of any record, that are function pointers."""
	unnamed: UnitRecords = UnitRecords()


def unit_types(object_path: Path, functions: Iterable[DumpFunction]) -> UnitTypes:
	"""What one unit's object says about the names its dump uses.

	Raises:
		ValueError: when the object has no debug information to name its types, holds only a
			skeleton of it, or was compiled from another language than C.
	"""
	with object_path.open("rb") as stream:
		elf = ELFFile(stream)
		if not elf.has_dwarf_info():
			raise ValueError(f"{object_path} has no debug information: build with -g")
		dwarf = elf.get_dwarf_info(
			relocate_dwarf_sections=elf.get_section_by_name(".rela.debug_info") is not None
		)
		_check_language(object_path, dwarf)
		dies = tuple(every_die(dwarf))
		_check_types(object_path, dies)
		layouts = structure_layouts(dwarf)
		located = object_variables(elf)
		typed = any("DW_AT_type" in die.attributes for die in dies)
		variables = tuple(die for die in dies if die.tag == "DW_TAG_variable")
		outermost = frozenset(
			die.offset
			for die in flatmap(lambda unit: unit.get_top_DIE().iter_children(), dwarf.iter_CUs())
		)
		file_scope = tuple(
			die
			for die in variables
			if die.offset in outermost or "DW_AT_declaration" in die.attributes
		)
		return UnitTypes(
			layouts=layouts,
			typedefs=record_typedefs(dies),
			variables={
				c_name(die): layout_name(die_type(die))
				for die in reversed(file_scope)
				if "DW_AT_name" in die.attributes
			},
			functions=function_symbols(dies, functions),
			symbols=_file_scope(file_scope, located),
			statics=_statics(
				(
					die
					for die in variables
					if die.offset not in outermost and "DW_AT_declaration" not in die.attributes
				),
				located,
				frozenset()
				if typed
				else frozenset(symbol.name for symbol in table_symbols(located.symtab)),
			),
			typed=typed,
			ambiguous=ambiguous_types(dies),
			function_members=frozenset(map(die_name, filter(_function_pointer, dies))),
			unnamed=unnamed_records(dwarf, dies, layouts),
		)


def _function_pointer(die: DIE) -> bool:
	return (
		die.tag == "DW_TAG_member"
		and "DW_AT_name" in die.attributes
		and layout_name(die_type(die)) == FUNCTION_POINTER
	)


def with_shared_names(types: UnitTypes, names: Mapping[Place, SharedName]) -> UnitTypes:
	"""The unit's types, with each unnamed record called what the whole build calls it."""
	shared = merged(
		dict.fromkeys(record.keys, _shared_record(record, names[record.place]))
		for record in types.unnamed.records
		if record.place in names
	)
	return replace(
		types,
		typedefs={
			**{
				typedef: _renamed(record, shared.get(record.key))
				for typedef, record in types.typedefs.items()
			},
			**{key: record for key, record in shared.items() if isinstance(record, Record)},
		},
		ambiguous=types.ambiguous
		| frozenset(key for key, record in shared.items() if isinstance(record, Ambiguous)),
	)


def _shared_record(record: UnnamedRecord, name: SharedName) -> NamedRecord:
	return Record(name=name, key=record.key) if isinstance(name, str) else name


def _renamed(record: Record, shared: NamedRecord | None) -> Record:
	return shared if isinstance(shared, Record) else record


def _check_language(object_path: Path, dwarf: DWARFInfo) -> None:
	units = tuple(unit.get_top_DIE() for unit in dwarf.iter_CUs())
	if not units:
		raise ValueError(f"{object_path} has no debug information: build with -g")
	if any(
		unit.tag == "DW_TAG_skeleton_unit" or not _SPLIT.isdisjoint(unit.attributes)
		for unit in units
	):
		raise ValueError(
			f"{object_path} has its debug information in another file: build without -gsplit-dwarf"
		)
	if any(int_value(unit.attributes["DW_AT_language"]) not in _CLanguage for unit in units):
		raise ValueError(f"{object_path} was not compiled from C, the only language dctr reads")


def _check_types(object_path: Path, dies: Iterable[DIE]) -> None:
	if any(
		"DW_AT_type" in die.attributes and die.attributes["DW_AT_type"].form == "DW_FORM_ref_sig8"
		for die in dies
	):
		raise ValueError(
			f"{object_path} has its types in units of their own: build without -fdebug-types-section"
		)


def _file_scope(dies: Iterable[DIE], variables: ObjectVariables) -> Mapping[str, str]:
	"""The symbol of each file-scope variable, by its name: a label can give it another one."""
	symbols = grouped_symbols(flatmap(partial(_variable_symbols, variables), dies))
	return {name: name if name in symbols[name] else min(symbols[name]) for name in symbols}


def _statics(
	dies: Iterable[DIE], variables: ObjectVariables, file_scope: frozenset[str]
) -> Mapping[str, str]:
	"""Each function-scope static's symbol, by its name: GCC numbers the symbol, ``hook.0``.

	Without a number a symbol is a file-scope variable's, whose name inlining can bring into the
	function: ``file_scope`` has those that the debug information leaves out.
	"""
	symbols = grouped_symbols(
		chain(
			numbered_symbols(variables.symtab),
			flatmap(partial(_variable_symbols, variables), dies),
		)
	)
	return {
		name: min(symbols[name])
		for name in symbols
		if len(symbols[name]) == 1 and name not in file_scope
	}


def _variable_symbols(variables: ObjectVariables, die: DIE) -> Iterable[NamedSymbol]:
	label = label_name(die)
	return (
		NamedSymbol(name=c_name(die), symbol=symbol)
		for symbol in (variable_symbol_at(variables, die) if label is None else (label,))
	)
