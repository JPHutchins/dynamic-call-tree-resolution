# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""The objects at whose addresses a variable may hold code that they don't show."""

from __future__ import annotations

from itertools import chain, groupby
from typing import TYPE_CHECKING, assert_never

from salix import Struct, replace

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.loader.code import (
	LEAD,
	NO_CODE,
	POINTER,
	UNSIZED_ARRAY,
	Code,
	code_of_variable,
	merged_code,
	shifted_code,
)
from dynamic_call_tree_resolution.loader.ownership import is_named_for
from dynamic_call_tree_resolution.model import (
	ARRAY_SUFFIX,
	FUNCTION_POINTER,
	ArrayMember,
	EmbeddedStructMember,
	FunctionPointerMember,
	SkippedMember,
	SkipReason,
	StructPointerMember,
	array_element_type,
	array_elements,
)
from dynamic_call_tree_resolution.points_to.objects import covering_object, object_index_of

if TYPE_CHECKING:
	from collections.abc import Iterable, Mapping

	from dynamic_call_tree_resolution.loader.ownership import DataSymbol, PlacedVariable
	from dynamic_call_tree_resolution.model import Address, DataObject, Member, StructureLayout


def with_hidden_code(
	objects: Mapping[Address, DataObject],
	variables: Iterable[PlacedVariable],
	symbols: Mapping[Address, tuple[DataSymbol, ...]],
	layouts: Mapping[str, StructureLayout],
	pointer_size: int,
) -> dict[Address, DataObject]:
	"""The objects, with those marked that a variable or a larger symbol may hold more code in."""
	placed = tuple(variables)
	index = object_index_of(objects.values())
	variables_at = {
		address: tuple(here)
		for address, here in groupby(sorted(placed, key=_address_of), key=_address_of)
	}
	holding = tuple(
		variable
		for variable in placed
		if variable.type_size is None or code_of_variable(variable.type_die, 0) != NO_CODE
	)
	holders = (
		_Held(variable, objects.get(variable.address, covering_object(index, variable.address)))
		for variable in holding
	)
	hiding = frozenset(
		chain(
			(
				held.holder.address
				for held in holders
				if held.holder is not None
				and _hides(held.holder, held.variable, layouts, pointer_size)
			),
			(
				address
				for address, here in symbols.items()
				if address in objects
				and _reaches_past(objects[address], here, variables_at.get(address, ()))
			),
		)
	)
	return {
		address: replace(data_object, may_hide_code=True) if address in hiding else data_object
		for address, data_object in objects.items()
	}


def _address_of(variable: PlacedVariable) -> Address:
	return variable.address


def _reaches_past(
	holder: DataObject, symbols: Iterable[DataSymbol], variables: tuple[PlacedVariable, ...]
) -> bool:
	"""Whether a symbol of another name goes on past what the object's type describes."""
	described = (
		holder.size
		if holder.type_name is None or holder.type_name.endswith(ARRAY_SUFFIX)
		else max(
			(
				variable.type_size
				for variable in variables
				if variable.type_name == holder.type_name and variable.type_size is not None
			),
			default=holder.size,
		)
	)
	return any(
		symbol.size > min(described, holder.size)
		and not any(is_named_for(symbol.name, variable) for variable in variables)
		for symbol in symbols
	)


class _Held(Struct):
	"""A variable, and the object its address is in."""

	variable: PlacedVariable
	holder: DataObject | None


def _hides(
	holder: DataObject,
	variable: PlacedVariable,
	layouts: Mapping[str, StructureLayout],
	pointer_size: int,
) -> bool:
	"""Whether the variable may hold code where the object shows none."""
	shown = _shown(holder, layouts, pointer_size)
	held = shifted_code(
		code_of_variable(variable.type_die, holder.size), (variable.address - holder.address,)
	)
	return (
		held.unplaced
		or not held.pointers <= shown.pointers
		or not held.unsized <= shown.unsized
		or (
			(variable.type_size is None or bool(held.unsized) or not held.leads <= shown.leads)
			and (
				variable.type_name != holder.type_name or _is_ambiguous(variable.type_name, layouts)
			)
		)
	)


def _is_ambiguous(type_name: str, layouts: Mapping[str, StructureLayout]) -> bool:
	"""Whether units define the type, or a structure in it, in different ways."""
	layout = layouts.get(type_name.removesuffix(ARRAY_SUFFIX))
	return layout is not None and (
		layout.conflicting
		or any(_is_ambiguous(name, layouts) for name in flatmap(_embedded_types, layout.members))
	)


def _embedded_types(member: Member) -> Iterable[str]:
	match member:
		case EmbeddedStructMember(type_name=type_name):
			return (type_name,)
		case ArrayMember(element=element):
			return _embedded_types(element)
		case FunctionPointerMember() | StructPointerMember() | SkippedMember():
			return ()
		case _ as unreachable:
			assert_never(unreachable)


def _shown(holder: DataObject, layouts: Mapping[str, StructureLayout], pointer_size: int) -> Code:
	"""The object's slots, and the members that ``not_enumerated`` lists."""
	if holder.type_name is None:
		return NO_CODE
	layout = layouts.get(holder.type_name)
	if layout is not None:
		return _shown_by(layout.members)
	if holder.type_name == FUNCTION_POINTER:
		return POINTER
	if not holder.type_name.endswith(ARRAY_SUFFIX):
		return NO_CODE
	element_name = array_element_type(holder.type_name)
	element = layouts.get(element_name)
	return (
		_shown_by_elements(_shown_by(element.members), element.size, holder.size)
		if element is not None
		else shifted_code(POINTER, range(0, holder.size, pointer_size))
		if element_name == FUNCTION_POINTER
		else NO_CODE
	)


def _shown_by_elements(element: Code, stride: int, size: int) -> Code:
	"""A part of an element at the end may have slots, but only whole ones have listed members."""
	whole = size // stride * stride if stride else 0
	return replace(
		shifted_code(element, range(0, whole, stride or 1)),
		pointers=shifted_code(element, range(0, size, stride or 1)).pointers,
	)


def _shown_by(members: Iterable[Member]) -> Code:
	return merged_code(map(_shown_by_member, members))


def _shown_by_member(member: Member) -> Code:
	match member:
		case FunctionPointerMember(offset=offset):
			return shifted_code(POINTER, (offset,))
		case SkippedMember(offset=offset, reason=reason):
			return shifted_code(
				UNSIZED_ARRAY if reason == SkipReason.UNSIZED_ARRAY else LEAD, (offset,)
			)
		case EmbeddedStructMember(offset=offset, members=members):
			return shifted_code(_shown_by(members), (offset,))
		case ArrayMember():
			return shifted_code(_shown_by(array_elements(member)), (member.offset,))
		case StructPointerMember():
			return NO_CODE
		case _ as unreachable:
			assert_never(unreachable)
