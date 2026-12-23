# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""What one unit's object says about the names its alias dump uses."""

from __future__ import annotations

import re
from enum import IntEnum
from itertools import groupby
from typing import TYPE_CHECKING, Final

from elftools.elf.elffile import ELFFile
from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap, merged
from dynamic_call_tree_resolution.loader.dwarf import die_name, every_die, int_value
from dynamic_call_tree_resolution.loader.layouts import (
	die_type,
	layout_name,
	strip_qualifiers,
	structure_layouts,
)
from dynamic_call_tree_resolution.loader.sections import elf_symbol_table
from dynamic_call_tree_resolution.model import ANONYMOUS

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping
	from pathlib import Path

	from elftools.dwarf.die import DIE
	from elftools.dwarf.dwarfinfo import DWARFInfo
	from elftools.elf.sections import Symbol, SymbolTableSection

	from dynamic_call_tree_resolution.model import StructureLayout

_NUMBERED: Final = re.compile(r"^([A-Za-z_]\w*)\.\d+$")
_SPLIT: Final = frozenset({"DW_AT_dwo_name", "DW_AT_GNU_dwo_name"})


class _CLanguage(IntEnum):
	"""The DWARF language codes of C."""

	DW_LANG_C89 = 0x01
	DW_LANG_C = 0x02
	DW_LANG_C99 = 0x0C
	DW_LANG_C11 = 0x1D
	DW_LANG_C17 = 0x2C
	DW_LANG_C23 = 0x3E


class Record(Struct):
	"""A structure or union: the name the plugin prints, and its layout's key."""

	name: str
	key: str


class UnitTypes(Struct):
	"""What one unit's own debug information says about the names its dump uses."""

	layouts: Mapping[str, StructureLayout]
	typedefs: Mapping[str, Record]
	"""Each typedef of a structure or union, by the typedef's name."""
	variables: Mapping[str, str]
	"""Each file-scope variable's type, as ``DataObject.type_name`` names it."""
	functions: frozenset[str]
	statics: Mapping[str, str]
	"""The symbol of each function-scope static whose name no other one in the unit shares."""


class _NumberedSymbol(Struct, order=True):
	"""A function-scope static's symbol, as GCC numbers it: ``hook.0`` for ``hook``."""

	name: str
	symbol: str


def unit_types(object_path: Path) -> UnitTypes:
	"""What one unit's object says about the types its dump names.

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
		return UnitTypes(
			layouts=structure_layouts(dwarf),
			typedefs=merged(map(_typedef, dies)),
			variables={
				die_name(die): layout_name(die_type(die))
				for die in reversed(
					tuple(
						flatmap(lambda unit: unit.get_top_DIE().iter_children(), dwarf.iter_CUs())
					)
				)
				if die.tag == "DW_TAG_variable" and "DW_AT_name" in die.attributes
			},
			functions=frozenset(
				die_name(die)
				for die in dies
				if die.tag == "DW_TAG_subprogram" and "DW_AT_name" in die.attributes
			),
			statics=_statics(elf_symbol_table(elf)),
		)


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


def _statics(symtab: SymbolTableSection | None) -> Mapping[str, str]:
	"""Each function-scope static's symbol, by its name: GCC numbers the symbol, ``hook.0``."""
	return merged(
		_unshared(group)
		for _, group in groupby(sorted(_numbered_symbols(symtab)), key=_static_name)
	)


def _numbered_symbols(symtab: SymbolTableSection | None) -> Iterator[_NumberedSymbol]:
	return flatmap(_numbered, filter(_local_object, table_symbols(symtab)))


def _local_object(symbol: Symbol) -> bool:
	return symbol["st_info"]["type"] == "STT_OBJECT" and symbol["st_info"]["bind"] == "STB_LOCAL"


def _numbered(symbol: Symbol) -> tuple[_NumberedSymbol, ...]:
	named = _NUMBERED.match(symbol.name)
	return (_NumberedSymbol(name=named.group(1), symbol=symbol.name),) if named is not None else ()


def _unshared(group: Iterable[_NumberedSymbol]) -> dict[str, str]:
	numbered = tuple(group)
	return {numbered[0].name: numbered[0].symbol} if len(numbered) == 1 else {}


def _static_name(numbered: _NumberedSymbol) -> str:
	return numbered.name


def table_symbols(symtab: SymbolTableSection | None) -> Iterable[Symbol]:
	return symtab.iter_symbols() if symtab is not None else ()


def _typedef(die: DIE) -> dict[str, Record]:
	record = (
		_record(die) if die.tag == "DW_TAG_typedef" and "DW_AT_name" in die.attributes else None
	)
	return {die_name(die): record} if record is not None else {}


def _record(typedef: DIE) -> Record | None:
	"""The structure or union a typedef names, or None."""
	target = strip_qualifiers(die_type(typedef))
	if target is None or target.tag not in ("DW_TAG_structure_type", "DW_TAG_union_type"):
		return None
	key = layout_name(typedef)
	kind = "union" if target.tag == "DW_TAG_union_type" else "struct"
	return Record(name=key if key.startswith(("struct ", "union ")) else f"{kind} {key}", key=key)


def anonymous_name(key: str) -> str:
	"""A layout key as the plugin names its record: an anonymous one loses its DIE offset.

	>>> anonymous_name("union <anonymous>@0x1a2b"), anonymous_name("struct device")
	('union <anonymous>', 'struct device')
	"""
	return key.split("@", 1)[0] if f"{ANONYMOUS}@" in key else key
