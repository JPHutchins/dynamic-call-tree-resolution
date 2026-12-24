# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""The function pointers that an image's debug information places, and those that dctr leaves out."""

from __future__ import annotations

from functools import partial
from itertools import chain
from typing import TYPE_CHECKING

from elftools.elf.elffile import ELFFile
from salix import Struct

from dynamic_call_tree_resolution import (
	Address,
	load,
	not_enumerated,
	null_slots,
	unresolved_slots,
)
from dynamic_call_tree_resolution.call_sites import resolve
from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.loader.dwarf import (
	BLOCK_FORMS,
	CONSTANT_FORMS,
	DW_OP_ADDR,
	declaration,
	die_name,
	every_die,
	exprloc,
	int_value,
	plus_uconst,
)
from dynamic_call_tree_resolution.loader.layouts import strip_qualifiers, type_size
from dynamic_call_tree_resolution.points_to.objects import covering_object, object_index
from dynamic_call_tree_resolution.rtos import RtosChoice, rtos_model

if TYPE_CHECKING:
	from collections.abc import Iterable
	from pathlib import Path

	from elftools.dwarf.die import DIE

	from dynamic_call_tree_resolution import NotEnumerated, Program
	from dynamic_call_tree_resolution.model import DataObject
	from dynamic_call_tree_resolution.points_to.objects import ObjectIndex


class Place(Struct, order=True):
	"""Where a type holds a function pointer."""

	offset: int
	members: tuple[str, ...] = ()
	"""The names on the way to it, without array indices."""


class PlacedPointer(Struct, order=True):
	"""A function pointer in a variable that has an address."""

	variable: str
	address: int
	place: Place


def unlisted_function_pointers(image: Path) -> tuple[PlacedPointer, ...]:
	"""Those in no slot, in objects that ``not_enumerated`` doesn't name either."""
	program = load(image)
	resolved = resolve(program, rtos_model(program, RtosChoice.AUTO)).assignments
	unresolved = unresolved_slots(program, resolved)
	slots = frozenset(
		chain(
			(assignment.slot for assignment in resolved),
			(slot.slot for slot in unresolved),
			(slot.slot for slot in null_slots(program, resolved)),
		)
	)
	index = object_index(program)
	listed = frozenset(map(_without_indices, not_enumerated(program)))
	return tuple(
		pointer
		for pointer in placed_function_pointers(image, program)
		if pointer.address + pointer.place.offset not in slots
		and not _is_listed(pointer, _holder(program, index, Address(pointer.address)), listed)
	)


def _holder(program: Program, index: ObjectIndex, address: Address) -> DataObject | None:
	"""The object at the address, even where another one overlaps it."""
	return program.objects.get(address, covering_object(index, address))


def _without_indices(item: NotEnumerated) -> tuple[str, ...]:
	return tuple(name or "" for name in item.path if name is None or not name.startswith("["))


def _is_listed(
	pointer: PlacedPointer, holder: DataObject | None, listed: frozenset[tuple[str, ...]]
) -> bool:
	return holder is not None and _lists_its_place(pointer, holder, listed)


def _lists_its_place(
	pointer: PlacedPointer, holder: DataObject, listed: frozenset[tuple[str, ...]]
) -> bool:
	"""Whether the object is, or one of its members that leads to the pointer."""
	path = (holder.name, *pointer.place.members)
	return ((holder.may_hide_code or holder.type_name is None) and (holder.name,) in listed) or (
		holder.address == pointer.address
		and any(path[:length] in listed for length in range(2, len(path) + 1))
	)


def placed_function_pointers(image: Path, program: Program) -> tuple[PlacedPointer, ...]:
	"""Those of every variable, but for the ones the linker dropped, which stay at address 0."""
	index = object_index(program)
	with image.open("rb") as stream:
		elf = ELFFile(stream)
		return (
			tuple(
				pointer
				for pointer in flatmap(
					partial(_pointers_of, program, index),
					every_die(elf.get_dwarf_info(relocate_dwarf_sections=False)),
				)
				if pointer.address != 0 or _is_object_at_0(program, pointer.variable)
			)
			if elf.has_dwarf_info()
			else ()
		)


def _is_object_at_0(program: Program, variable: str) -> bool:
	return Address(0) in program.objects and program.objects[Address(0)].name == variable


def _pointers_of(program: Program, index: ObjectIndex, die: DIE) -> Iterable[PlacedPointer]:
	address = _placed_at(die)
	type_die = _type_of(die if "DW_AT_type" in die.attributes else declaration(die))
	return (
		(
			PlacedPointer(variable=die_name(die), address=address, place=place)
			for place in _pointers_in(type_die, _room_at(program, index, Address(address)))
		)
		if address is not None and type_die is not None and not _is_empty_array(type_die)
		else ()
	)


def _is_empty_array(type_die: DIE) -> bool:
	unqualified = strip_qualifiers(type_die)
	return (
		unqualified is not None
		and unqualified.tag == "DW_TAG_array_type"
		and type_size(unqualified) == 0
	)


def _room_at(program: Program, index: ObjectIndex, address: Address) -> int:
	"""How many bytes the object there has from the address on; 1 without an object."""
	holder = _holder(program, index, address)
	return holder.address + holder.size - address if holder is not None else 1


def _placed_at(die: DIE) -> int | None:
	location = die.attributes.get("DW_AT_location")
	if (
		die.tag != "DW_TAG_variable"
		or "DW_AT_declaration" in die.attributes
		or location is None
		or location.form not in BLOCK_FORMS
	):
		return None
	operations = exprloc(location)
	width = die.cu["address_size"]
	block = int.from_bytes(bytes(operations[1 : 1 + width]), "little")
	added = plus_uconst(operations[1 + width :]) if len(operations) > 1 + width else 0
	return (
		block + added
		if operations[:1] == [DW_OP_ADDR] and added is not None and (block != 0 or added == 0)
		else None
	)


def _type_of(die: DIE) -> DIE | None:
	return die.get_DIE_from_attribute("DW_AT_type") if "DW_AT_type" in die.attributes else None


def _pointers_in(type_die: DIE, room: int) -> Iterable[Place]:
	"""An array of unknown length goes on through the room."""
	unqualified = strip_qualifiers(type_die)
	inner = strip_qualifiers(_type_of(unqualified)) if unqualified is not None else None
	match unqualified.tag if unqualified is not None else None:
		case "DW_TAG_pointer_type" | "DW_TAG_reference_type" | "DW_TAG_ptr_to_member_type":
			return (
				(Place(0),) if inner is not None and inner.tag == "DW_TAG_subroutine_type" else ()
			)
		case "DW_TAG_structure_type" | "DW_TAG_union_type" | "DW_TAG_class_type":
			return (
				flatmap(partial(_pointers_in_member, room), unqualified.iter_children())
				if unqualified is not None
				else ()
			)
		case "DW_TAG_array_type" if inner is not None:
			return flatmap(
				lambda start: (_moved(place, start) for place in _pointers_in(inner, room - start)),
				_element_starts(type_size(inner), type_size(unqualified) or room),
			)
		case _:
			return ()


def _element_starts(stride: int | None, size: int) -> range:
	"""Of each element, or of the first where an element's size isn't known."""
	return range(0, size, stride) if stride else range(1)


def _moved(place: Place, start: int, *members: str) -> Place:
	return Place(start + place.offset, (*members, *place.members))


def _pointers_in_member(room: int, child: DIE) -> Iterable[Place]:
	type_die = _type_of(child)
	location = child.attributes.get("DW_AT_data_member_location")
	start = int_value(location) if location is not None and location.form in CONSTANT_FORMS else 0
	name = die_name(child) if "DW_AT_name" in child.attributes else ""
	return (
		(_moved(place, start, name) for place in _pointers_in(type_die, room - start))
		if child.tag in ("DW_TAG_member", "DW_TAG_inheritance")
		and "DW_AT_declaration" not in child.attributes
		and type_die is not None
		else ()
	)
