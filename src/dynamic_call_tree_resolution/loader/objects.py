# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""The image's data objects, from its symbol table and DWARF."""

from __future__ import annotations

from itertools import chain, groupby
from typing import TYPE_CHECKING, Protocol, assert_never

from dynamic_call_tree_resolution.loader.dwarf import (
	BLOCK_FORMS,
	DW_OP_ADDR,
	every_die,
	exprloc,
	int_value,
	plus_uconst,
	string_value,
)
from dynamic_call_tree_resolution.loader.layouts import (
	FunctionPointer,
	Skipped,
	StructPointer,
	die_type,
	layout_name,
	pointee_kind,
	strip_qualifiers,
)
from dynamic_call_tree_resolution.loader.ownership import (
	DataSymbol,
	PlacedVariable,
	symbol_size,
	undropped,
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

	from dynamic_call_tree_resolution.model import ByteOrder


class _Placed(Protocol):
	@property
	def address(self) -> Address: ...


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
		and "DW_AT_name" in die.attributes
	)
	located = (_placed_variable(die, pointer_size, byte_order) for die in defined)
	return _by_address(variable for variable in located if variable is not None)


def _by_address[T: _Placed](items: Iterable[T]) -> dict[Address, tuple[T, ...]]:
	placed = tuple(items)
	groups = {
		address: tuple(group)
		for address, group in groupby(sorted(placed, key=_address_of), key=_address_of)
	}
	return {item.address: groups[item.address] for item in placed}


def _address_of(placed: _Placed) -> Address:
	return placed.address


def _placed_variable(die: DIE, pointer_size: int, byte_order: ByteOrder) -> PlacedVariable | None:
	address = _location_address(die, pointer_size, byte_order)
	linkage_name = die.attributes.get("DW_AT_linkage_name")
	return (
		PlacedVariable(
			name=string_value(die.attributes["DW_AT_name"]),
			linkage_name=string_value(linkage_name) if linkage_name is not None else None,
			address=address,
			type_name=layout_name(die_type(die)),
			signature=_object_signature(die),
			size=_byte_size_of(die),
		)
		if address is not None
		else None
	)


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


def _byte_size_of(die: DIE) -> int:
	type_die = strip_qualifiers(die_type(die))
	if type_die is None:
		return 0  # pragma: no cover
	byte_size = type_die.attributes.get("DW_AT_byte_size")
	return int_value(byte_size) if byte_size is not None else 0  # pragma: no branch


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
) -> dict[Address, DataObject]:
	symbol_objects = {
		address: _symbol_object(max(here, key=symbol_size), declaration_types)
		for address, here in _by_address(
			symbol for symbol in chain.from_iterable(symbols.values()) if symbol.is_object
		).items()
	}
	placed = _by_address(
		chain.from_iterable(undropped(symbols, here) for here in variables.values())
	)
	return {
		**{
			address: _placed_object(here[-1], symbol_objects.get(address))
			for address, here in placed.items()
		},
		**{
			address: symbol_object
			for address, symbol_object in symbol_objects.items()
			if address not in placed
		},
	}


def _placed_object(variable: PlacedVariable, symbol_object: DataObject | None) -> DataObject:
	return DataObject(
		name=variable.name,
		address=variable.address,
		size=max(variable.size, symbol_object.size if symbol_object is not None else 0),
		type_name=variable.type_name,
		signature=variable.signature,
	)


def _symbol_object(symbol: DataSymbol, declaration_types: Mapping[str, str]) -> DataObject:
	return DataObject(
		name=symbol.name,
		address=symbol.address,
		size=symbol.size,
		type_name=declaration_types.get(symbol.name),
		signature=None,
	)
