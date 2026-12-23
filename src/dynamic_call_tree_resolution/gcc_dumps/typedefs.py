# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Which record each type name of a unit names, when it can name only one."""

from __future__ import annotations

from itertools import groupby
from typing import TYPE_CHECKING

from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap, merged
from dynamic_call_tree_resolution.loader.dwarf import die_name
from dynamic_call_tree_resolution.loader.layouts import (
	die_type,
	layout_name,
	strip_qualifiers,
)
from dynamic_call_tree_resolution.model import ANONYMOUS

if TYPE_CHECKING:
	from collections.abc import Iterable, Mapping

	from elftools.dwarf.die import DIE


class Record(Struct):
	"""A structure or union: the name the plugin prints, and its layout's key."""

	name: str
	key: str


class Ambiguous(Struct):
	"""What a type name stands for when it can name two types of its unit."""


type NamedRecord = Record | Ambiguous


class _Named(Struct, order=True):
	"""One type that a name of the unit stands for."""

	name: str
	meaning: str


def record_typedefs(dies: Iterable[DIE]) -> Mapping[str, Record]:
	"""Each typedef of a structure or union, by the typedef's name."""
	return merged(map(_typedef, dies))


def ambiguous_types(dies: Iterable[DIE]) -> frozenset[str]:
	"""The typedefs and tags that each stand for two types of the unit."""
	return frozenset(
		flatmap(
			_ambiguous,
			(
				tuple(group)
				for _, group in groupby(sorted(flatmap(_meanings, dies)), key=_named_name)
			),
		)
	)


def _named_name(named: _Named) -> str:
	return named.name


def _ambiguous(group: tuple[_Named, ...]) -> frozenset[str]:
	return frozenset(
		named.name for named in group if len(frozenset(named.meaning for named in group)) > 1
	)


def _meanings(die: DIE) -> tuple[_Named, ...]:
	if "DW_AT_name" not in die.attributes or "DW_AT_declaration" in die.attributes:
		return ()
	match die.tag:
		case "DW_TAG_typedef":
			return (_Named(die_name(die), _typedef_meaning(strip_qualifiers(die_type(die)))),)
		case "DW_TAG_structure_type" | "DW_TAG_union_type":
			return (_Named(layout_name(die), str(die.offset)),)
		case _:
			return ()


def _typedef_meaning(target: DIE | None) -> str:
	"""What a typedef stands for: every type that is no record counts as one."""
	return "" if target is None or not is_record(target) else layout_name(target)


def is_record(die: DIE) -> bool:
	return die.tag in ("DW_TAG_structure_type", "DW_TAG_union_type")


def _typedef(die: DIE) -> dict[str, Record]:
	record = (
		_record(die) if die.tag == "DW_TAG_typedef" and "DW_AT_name" in die.attributes else None
	)
	return {die_name(die): record} if record is not None else {}


def _record(typedef: DIE) -> Record | None:
	"""The structure or union a typedef names, or None."""
	target = strip_qualifiers(die_type(typedef))
	if target is None or not is_record(target):
		return None
	key = layout_name(typedef)
	return Record(
		name=anonymous_name(key)
		if key.startswith(("struct ", "union "))
		else f"{record_kind(target)} {key}",
		key=key,
	)


def record_kind(aggregate: DIE) -> str:
	return "union" if aggregate.tag == "DW_TAG_union_type" else "struct"


def anonymous_name(key: str) -> str:
	"""A layout key as the plugin names its record: an anonymous one loses its DIE offset.

	>>> anonymous_name("union <anonymous>@0x1a2b"), anonymous_name("struct device")
	('union <anonymous>', 'struct device')
	"""
	return key.split("@", 1)[0] if f"{ANONYMOUS}@" in key else key
