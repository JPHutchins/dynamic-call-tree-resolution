# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""The image's data objects, from its symbol table and DWARF."""

from __future__ import annotations

from functools import partial
from itertools import chain, groupby
from typing import TYPE_CHECKING, Final, assert_never

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.loader.dwarf import (
	BLOCK_FORMS,
	DW_OP_ADDR,
	every_die,
	exprloc,
	plus_uconst,
	string_value,
)
from dynamic_call_tree_resolution.loader.hidden_code import with_hidden_code
from dynamic_call_tree_resolution.loader.layouts import (
	FunctionPointer,
	Skipped,
	StructPointer,
	die_type,
	layout_name,
	pointee_kind,
	type_size,
)
from dynamic_call_tree_resolution.loader.ownership import (
	Claim,
	DataSymbol,
	PlacedVariable,
	claims_at,
	object_at,
	symbol_size,
	unhidden,
)
from dynamic_call_tree_resolution.model import (
	Address,
	DataObject,
	FunctionSignature,
)

if TYPE_CHECKING:
	from collections.abc import Iterable, Mapping

	from elftools.dwarf.die import DIE
	from elftools.dwarf.dwarfinfo import DWARFInfo
	from elftools.elf.sections import SymbolTableSection

	from dynamic_call_tree_resolution.model import ByteOrder, StructureLayout


_FUNCTION_SCOPES: Final = frozenset(
	{"DW_TAG_subprogram", "DW_TAG_lexical_block", "DW_TAG_inlined_subroutine"}
)


def objects_from_symtab(
	symtab: SymbolTableSection | None,
) -> dict[Address, tuple[DataSymbol, ...]]:
	symbols = (
		DataSymbol(
			name=symbol.name,
			address=Address(symbol["st_value"]),
			size=symbol["st_size"],
			is_object=symbol["st_info"]["type"] == "STT_OBJECT",
		)
		for symbol in (symtab.iter_symbols() if symtab is not None else ())
		if symbol["st_info"]["type"] in ("STT_OBJECT", "STT_NOTYPE")
		and symbol["st_shndx"] not in ("SHN_UNDEF", "SHN_ABS")
	)
	return _by_address(sorted(symbols, key=_untyped))


def _untyped(symbol: DataSymbol) -> bool:
	return not symbol.is_object


def objects_from_dwarf(
	dwarf: DWARFInfo | None,
	pointer_size: int,
	byte_order: ByteOrder,
) -> dict[Address, tuple[PlacedVariable, ...]]:
	if dwarf is None:
		return {}
	defined = (
		die
		for die in every_die(dwarf)
		if die.tag == "DW_TAG_variable"
		and "DW_AT_declaration" not in die.attributes
		and "DW_AT_name" in _declared(die).attributes
	)
	located = (_placed_variable(die, pointer_size, byte_order) for die in defined)
	return _by_address(variable for variable in located if variable is not None)


def _by_address[T: (DataSymbol, PlacedVariable, Claim)](
	items: Iterable[T],
) -> dict[Address, tuple[T, ...]]:
	placed = tuple(items)
	groups = {
		address: tuple(group)
		for address, group in groupby(sorted(placed, key=_address_of), key=_address_of)
	}
	return {item.address: groups[item.address] for item in placed}


def _address_of(placed: DataSymbol | PlacedVariable | Claim) -> Address:
	return placed.address


def _declared(die: DIE) -> DIE:
	"""The declaration a definition completes, which has its name; else the definition."""
	return (
		die.get_DIE_from_attribute("DW_AT_specification")
		if "DW_AT_specification" in die.attributes
		else die
	)


def _placed_variable(die: DIE, pointer_size: int, byte_order: ByteOrder) -> PlacedVariable | None:
	address = _location_address(die, pointer_size, byte_order)
	declared = _declared(die)
	typed = die if "DW_AT_type" in die.attributes else declared
	linkage_name = die.attributes.get(
		"DW_AT_linkage_name", declared.attributes.get("DW_AT_linkage_name")
	)
	return (
		PlacedVariable(
			name=string_value(declared.attributes["DW_AT_name"]),
			linkage_name=string_value(linkage_name) if linkage_name is not None else None,
			address=address,
			type_name=layout_name(die_type(typed)),
			signature=_object_signature(typed),
			type_die=die_type(typed),
			type_size=type_size(die_type(typed)),
			in_function=_in_function(die),
			completes_declaration=declared is not die,
		)
		if address is not None
		else None
	)


def _in_function(die: DIE) -> bool:
	parent = die.get_parent()
	return parent is not None and parent.tag in _FUNCTION_SCOPES


def _object_signature(die: DIE) -> FunctionSignature | None:
	type_die = die_type(die)
	if type_die is not None and type_die.tag == "DW_TAG_array_type":
		type_die = die_type(type_die)
	match pointee_kind(type_die):
		case FunctionPointer(signature):
			return signature
		case StructPointer() | Skipped() | None:
			return None
		case _ as unreachable:
			assert_never(unreachable)


def _location_address(die: DIE, pointer_size: int, byte_order: ByteOrder) -> Address | None:
	location = die.attributes.get("DW_AT_location")
	if location is None:
		return None
	if location.form not in BLOCK_FORMS:
		return None  # pragma: no cover
	operations = exprloc(location)
	if not operations or operations[0] != DW_OP_ADDR:
		return None  # pragma: no cover
	address = Address(int.from_bytes(bytes(operations[1 : 1 + pointer_size]), byte_order))
	after_address = operations[1 + pointer_size :]
	return address if not after_address else _merged_address(address, plus_uconst(after_address))


def _merged_address(block: Address, offset: int | None) -> Address | None:
	"""Where a variable LLVM merged into a block is, unless the linker dropped the block."""
	return Address(block + offset) if block != 0 and offset is not None else None


def types_of_declarations(dwarf: DWARFInfo | None) -> dict[str, str]:
	if dwarf is None:
		return {}
	return {
		string_value(die.attributes["DW_AT_name"]): layout_name(die_type(die))
		for die in every_die(dwarf)
		if die.tag == "DW_TAG_variable"
		and "DW_AT_declaration" in die.attributes
		and "DW_AT_name" in die.attributes
	}


def merge_objects(
	symbols: Mapping[Address, tuple[DataSymbol, ...]],
	variables: Mapping[Address, tuple[PlacedVariable, ...]],
	declaration_types: Mapping[str, str],
	layouts: Mapping[str, StructureLayout],
	pointer_size: int,
) -> dict[Address, DataObject]:
	symbol_objects = {
		address: _symbol_object(max(here, key=symbol_size), declaration_types)
		for address, here in _by_address(
			symbol for symbol in chain.from_iterable(symbols.values()) if symbol.is_object
		).items()
	}
	placed = tuple(flatmap(partial(claims_at, symbols), variables.values()))
	claims = _by_address(unhidden(placed, symbol_objects.values()))
	objects = {
		**symbol_objects,
		**{
			address: object_at(here, symbol_objects.get(address))
			for address, here in claims.items()
		},
	}
	undeclared = (
		address
		for address, here in claims.items()
		if not all(claim.variable.completes_declaration for claim in here)
	)
	return with_hidden_code(
		{**{address: objects[address] for address in undeclared}, **objects},
		tuple(claim.variable for claim in placed),
		symbols,
		layouts,
		pointer_size,
	)


def _symbol_object(symbol: DataSymbol, declaration_types: Mapping[str, str]) -> DataObject:
	return DataObject(
		name=symbol.name,
		address=symbol.address,
		size=symbol.size,
		type_name=declaration_types.get(symbol.name),
		signature=None,
	)
