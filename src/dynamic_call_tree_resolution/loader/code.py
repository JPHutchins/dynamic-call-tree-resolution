# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Where a DWARF type holds function pointers."""

from __future__ import annotations

from itertools import chain
from math import prod
from typing import TYPE_CHECKING, Final, assert_never

from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.loader.layouts import (
	FunctionPointer,
	Skipped,
	StructPointer,
	die_type,
	known_counts,
	member_offset,
	pointee_kind,
	strip_qualifiers,
	type_size,
)

if TYPE_CHECKING:
	from collections.abc import Iterable

	from elftools.dwarf.die import DIE


class Code(Struct):
	"""The offsets at which a type or an object holds code."""

	pointers: frozenset[int]
	leads: frozenset[int] = frozenset()
	"""Of pointers to function pointers."""
	unsized: frozenset[int] = frozenset()
	"""Of arrays with code in each of an unknown number of elements."""
	unplaced: bool = False
	"""It also holds some at an offset that only the running program knows."""


NO_CODE: Final = Code(pointers=frozenset())
POINTER: Final = Code(pointers=frozenset({0}))
LEAD: Final = Code(pointers=frozenset(), leads=frozenset({0}))
UNSIZED_ARRAY: Final = Code(pointers=frozenset(), unsized=frozenset({0}))


def code_of_variable(type_die: DIE | None, object_size: int) -> Code:
	"""An array without a length goes on to the object's end."""
	underlying = strip_qualifiers(type_die)
	if underlying is None or underlying.tag != "DW_TAG_array_type":
		return _code_in(underlying)
	size = type_size(underlying)
	stride = type_size(die_type(underlying)) or 1
	return shifted_code(
		_code_in(die_type(underlying)),
		range(0, size if size is not None else max(object_size, 1), stride),
	)


def merged_code(codes: Iterable[Code]) -> Code:
	parts = tuple(codes)
	return Code(
		pointers=frozenset(chain.from_iterable(part.pointers for part in parts)),
		leads=frozenset(chain.from_iterable(part.leads for part in parts)),
		unsized=frozenset(chain.from_iterable(part.unsized for part in parts)),
		unplaced=any(part.unplaced for part in parts),
	)


def shifted_code(code: Code, starts: Iterable[int]) -> Code:
	places = tuple(starts) if code.pointers or code.leads or code.unsized else ()
	return Code(
		pointers=_shifted(code.pointers, places),
		leads=_shifted(code.leads, places),
		unsized=_shifted(code.unsized, places),
		unplaced=code.unplaced,
	)


def _shifted(offsets: frozenset[int], starts: tuple[int, ...]) -> frozenset[int]:
	return frozenset(flatmap(lambda start: (start + offset for offset in offsets), starts))


def _code_in(type_die: DIE | None) -> Code:
	underlying = strip_qualifiers(type_die)
	if underlying is None:
		return NO_CODE  # pragma: no cover
	match underlying.tag:
		case "DW_TAG_pointer_type":
			return _code_of_pointer(underlying)
		case "DW_TAG_reference_type" | "DW_TAG_rvalue_reference_type" | "DW_TAG_ptr_to_member_type":
			return _code_of_reference(strip_qualifiers(die_type(underlying)))
		case "DW_TAG_structure_type" | "DW_TAG_union_type" | "DW_TAG_class_type":
			return merged_code(map(_code_of_member, underlying.iter_children()))
		case "DW_TAG_array_type":
			return _code_of_array(underlying)
		case _:
			return NO_CODE


def _code_of_pointer(pointer: DIE) -> Code:
	match pointee_kind(pointer):
		case FunctionPointer():
			return POINTER
		case Skipped():
			return LEAD
		case StructPointer() | None:
			return NO_CODE
		case _ as unreachable:
			assert_never(unreachable)


def _code_of_reference(referred: DIE | None) -> Code:
	if referred is None:
		return NO_CODE  # pragma: no cover
	match referred.tag:
		case "DW_TAG_subroutine_type":
			return POINTER
		case "DW_TAG_pointer_type" | "DW_TAG_array_type":
			return NO_CODE if _code_in(referred) == NO_CODE else LEAD
		case _:
			return NO_CODE


def _code_of_member(child: DIE) -> Code:
	if (
		child.tag not in ("DW_TAG_member", "DW_TAG_inheritance")
		or "DW_AT_declaration" in child.attributes
	):
		return NO_CODE
	code = _code_in(die_type(child))
	offset = member_offset(child)
	return (
		shifted_code(code, (offset,))
		if offset is not None
		else NO_CODE
		if code == NO_CODE
		else Code(pointers=frozenset(), unplaced=True)
	)


def _code_of_array(array: DIE) -> Code:
	element = _code_in(die_type(array))
	stride = type_size(die_type(array))
	counts = known_counts(array)
	return (
		shifted_code(element, range(0, stride * prod(counts), stride))
		if stride and counts is not None
		else NO_CODE
		if element == NO_CODE
		else UNSIZED_ARRAY
	)
