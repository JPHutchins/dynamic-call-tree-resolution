# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""What a build calls its unnamed records: C names them by typedefs, which units may choose apart."""

from __future__ import annotations

import os.path
from itertools import chain, groupby, product
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Final, assert_never

from salix import Struct, replace

from dynamic_call_tree_resolution.composition import flatmap, merged
from dynamic_call_tree_resolution.gcc_dumps.typedefs import Ambiguous, is_record, record_kind
from dynamic_call_tree_resolution.loader.dwarf import (
	attr_string,
	die_name,
	int_value,
	string_value,
)
from dynamic_call_tree_resolution.loader.layouts import die_type, layout_name
from dynamic_call_tree_resolution.model import (
	ArrayMember,
	EmbeddedStructMember,
	FunctionPointerMember,
	SkippedMember,
	SkipReason,
	StructPointerMember,
)

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping

	from elftools.dwarf.compileunit import CompileUnit
	from elftools.dwarf.die import DIE
	from elftools.dwarf.dwarfinfo import DWARFInfo
	from elftools.dwarf.lineprogram import LineProgram

	from dynamic_call_tree_resolution.model import Member, StructureLayout

_ZERO_BASED: Final = 5


type SharedName = str | Ambiguous
"""What a build calls an unnamed record."""


class Place(Struct, order=True):
	"""Where a type is declared."""

	file: str
	line: int
	column: int


class _MemberShape(Struct, order=True):
	"""A member, as every unit that declares its record describes it."""

	name: str
	offset: int
	size: int


class _Shape(Struct):
	"""A record's layout, without the unit's own keys."""

	size: int
	members: tuple[_MemberShape, ...]


type _Link = Place | str | _Shape
"""What two declarations of one record can share: the place, a typedef or the layout."""


class UnnamedRecord(Struct):
	"""A record without a tag, as one unit declares it."""

	place: Place
	kind: str
	key: str
	"""Its own layout key, by which the unit's layouts always have it."""
	keys: frozenset[str]
	"""Its layout keys in the unit: its typedefs, and its own."""
	typedefs: frozenset[str]
	code: _Shape | None
	"""Its layout, when it holds a function pointer."""


class UnitRecords(Struct):
	"""A unit's unnamed records, with every name that the unit gives a type."""

	records: tuple[UnnamedRecord, ...] = ()
	tags: frozenset[str] = frozenset()
	"""Each with its ``struct`` or ``union``."""
	typedefs: frozenset[str] = frozenset()
	"""Those of other types."""


class _Naming(Struct, order=True):
	"""A typedef that directly names an unnamed record, or the record itself, by its DIE."""

	aggregate: int
	key: str
	typedef: bool


class _Declaration(Struct):
	"""A unit's declaration of an unnamed record, in the group with the lowest number it links to."""

	group: int
	record: UnnamedRecord
	links: frozenset[_Link]
	others: frozenset[str]
	"""The typedefs that the unit gives other types."""


def shared_records(units: Iterable[UnitRecords]) -> Mapping[Place, SharedName]:
	"""What a build calls each unnamed record: one name wherever anything links its declarations.

	One name for two records is safe, as each then holds the stores of both. Two names for one
	record are not. A record that no unit gives a typedef is left out.
	"""
	declaring = tuple(units)
	tags = frozenset[str]().union(*(unit.tags for unit in declaring))
	groups = (
		tuple(group)
		for _, group in groupby(sorted(_linked(_declarations(declaring)), key=_group), key=_group)
	)
	return merged(_shared(tags, group) for group in groups if any(map(_typedefs, group)))


def _shared(tags: frozenset[str], group: tuple[_Declaration, ...]) -> dict[Place, SharedName]:
	"""One name for a group: GCC prints a typedef like a tag, so a tag of that name decides."""
	kinds = frozenset(declaration.record.kind for declaration in group)
	typedefs = frozenset(flatmap(_typedefs, group))
	tagged = tags & frozenset(f"{kind} {typedef}" for kind, typedef in product(kinds, typedefs))
	free = typedefs - frozenset(flatmap(_others, group))
	return dict.fromkeys(
		(declaration.record.place for declaration in group),
		Ambiguous()
		if len(tagged) > 1
		else min(tagged, default=f"{min(kinds)} {min(free or typedefs)}"),
	)


def _declarations(units: tuple[UnitRecords, ...]) -> tuple[_Declaration, ...]:
	return tuple(
		replace(declaration, group=index)
		for index, declaration in enumerate(flatmap(_unit_declarations, units))
	)


def _unit_declarations(unit: UnitRecords) -> Iterator[_Declaration]:
	return (
		_Declaration(group=0, record=record, links=_links(record), others=unit.typedefs)
		for record in unit.records
	)


def _links(record: UnnamedRecord) -> frozenset[_Link]:
	return frozenset[_Link]((record.place, *record.typedefs)).union(
		(record.code,) if record.code is not None else ()
	)


def _linked(declarations: tuple[_Declaration, ...]) -> tuple[_Declaration, ...]:
	"""The declarations, each in the lowest group that a chain of links leads to."""
	lowest = merged(
		dict.fromkeys(declaration.links, declaration.group)
		for declaration in sorted(declarations, key=_group, reverse=True)
	)
	joined = tuple(
		replace(declaration, group=min(lowest[link] for link in declaration.links))
		for declaration in declarations
	)
	return (
		joined
		if tuple(map(_group, joined)) == tuple(map(_group, declarations))
		else _linked(joined)
	)


def _group(declaration: _Declaration) -> int:
	return declaration.group


def _typedefs(declaration: _Declaration) -> frozenset[str]:
	return declaration.record.typedefs


def _others(declaration: _Declaration) -> frozenset[str]:
	return declaration.others


def unnamed_records(
	dwarf: DWARFInfo, dies: Iterable[DIE], layouts: Mapping[str, StructureLayout]
) -> UnitRecords:
	"""Every record without a tag that the unit declares, and the names of its other types."""
	declared = tuple(dies)
	aggregates = {
		die.offset: die for die in declared if is_record(die) and "DW_AT_name" not in die.attributes
	}
	named = tuple(
		tuple(group)
		for _, group in groupby(sorted(flatmap(_naming, declared)), key=_named_aggregate)
	)
	files = {unit.cu_offset: _declaring_files(dwarf, unit) for unit in dwarf.iter_CUs() if named}
	return UnitRecords(
		records=tuple(
			_unnamed_record(aggregates[namings[0].aggregate], files, layouts, namings)
			for namings in named
		),
		tags=frozenset(
			layout_name(die)
			for die in declared
			if is_record(die) and "DW_AT_name" in die.attributes
		),
		typedefs=frozenset(die_name(die) for die in declared if die.tag == "DW_TAG_typedef")
		- frozenset(naming.key for naming in chain.from_iterable(named) if naming.typedef),
	)


def _naming(die: DIE) -> tuple[_Naming, ...]:
	if is_record(die) and "DW_AT_name" not in die.attributes:
		return (_Naming(aggregate=die.offset, key=layout_name(die), typedef=False),)
	target = _unqualified(die_type(die)) if die.tag == "DW_TAG_typedef" else None
	return (
		(_Naming(aggregate=target.offset, key=die_name(die), typedef=True),)
		if target is not None and is_record(target) and "DW_AT_name" not in target.attributes
		else ()
	)


def _named_aggregate(naming: _Naming) -> int:
	return naming.aggregate


def _unqualified(die: DIE | None) -> DIE | None:
	return (
		_unqualified(die_type(die))
		if die is not None
		and die.tag in ("DW_TAG_const_type", "DW_TAG_volatile_type", "DW_TAG_atomic_type")
		else die
	)


def _unnamed_record(
	aggregate: DIE,
	files: Mapping[int, Mapping[int, str]],
	layouts: Mapping[str, StructureLayout],
	namings: tuple[_Naming, ...],
) -> UnnamedRecord:
	return UnnamedRecord(
		place=Place(
			file=files[aggregate.cu.cu_offset].get(_declared_at(aggregate, "DW_AT_decl_file"), ""),
			line=_declared_at(aggregate, "DW_AT_decl_line"),
			column=_declared_at(aggregate, "DW_AT_decl_column"),
		),
		key=layout_name(aggregate),
		keys=frozenset(naming.key for naming in namings),
		typedefs=frozenset(naming.key for naming in namings if naming.typedef),
		kind=record_kind(aggregate),
		code=_code_shape(layouts, layout_name(aggregate)),
	)


def _declared_at(die: DIE, attribute: str) -> int:
	return int_value(die.attributes[attribute]) if attribute in die.attributes else 0


def _code_shape(layouts: Mapping[str, StructureLayout], key: str) -> _Shape | None:
	layout = layouts.get(key)
	return (
		_Shape(size=layout.size, members=tuple(sorted(_member_shapes(layouts, 0, layout))))
		if layout is not None and any(map(_holds_code, layout.members))
		else None
	)


def _member_shapes(
	layouts: Mapping[str, StructureLayout], start: int, layout: StructureLayout
) -> Iterator[_MemberShape]:
	"""Each named member, those of the unnamed records inside among them."""
	return chain(
		(
			_MemberShape(name=name, offset=start + extent.offset, size=extent.size or 0)
			for name, extent in layout.extents.items()
		),
		flatmap(
			lambda member: _member_shapes(layouts, start + member.offset, layouts[member.layout]),
			layout.unnamed,
		),
	)


def _holds_code(member: Member) -> bool:
	match member:
		case FunctionPointerMember():
			return True
		case EmbeddedStructMember():
			return any(map(_holds_code, member.members))
		case ArrayMember():
			return _holds_code(member.element)
		case SkippedMember():
			return member.reason is SkipReason.UNSIZED_ARRAY
		case StructPointerMember():
			return False
		case _ as unreachable:
			assert_never(unreachable)


def _declaring_files(dwarf: DWARFInfo, unit: CompileUnit) -> Mapping[int, str]:
	"""The path of each file a unit's declarations name, by its number."""
	program = dwarf.line_program_for_CU(unit)
	compiled_in = unit.get_top_DIE().attributes.get("DW_AT_comp_dir")
	root = string_value(compiled_in) if compiled_in is not None else ""
	return (
		{
			index: os.path.normpath(
				PurePosixPath(root, _directory(program, entry.dir_index), attr_string(entry.name))
			)
			for index, entry in enumerate(
				program["file_entry"], 0 if program["version"] >= _ZERO_BASED else 1
			)
		}
		if program is not None
		else {}
	)


def _directory(program: LineProgram, index: int) -> str:
	"""A directory of a line table: before version 5, 0 is where the unit was compiled."""
	position = index if program["version"] >= _ZERO_BASED else index - 1
	return attr_string(program["include_directory"][position]) if position >= 0 else ""
