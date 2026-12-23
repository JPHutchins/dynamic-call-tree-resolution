# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""The descriptors plugin's records, from the alias dumps a build's GCC wrote (#205)."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from salix import Struct

from dynamic_call_tree_resolution.composition import Pipeline, flatmap
from dynamic_call_tree_resolution.gcc_dumps.coverage import (
	ParsedUnit,
	check_code,
	check_functions,
	defined_functions,
	dumped_names,
	linked_names,
	local_names,
	uncovered,
)
from dynamic_call_tree_resolution.gcc_dumps.dump import dump_functions
from dynamic_call_tree_resolution.gcc_dumps.names import unit_types, with_shared_names
from dynamic_call_tree_resolution.gcc_dumps.records import (
	Gap,
	SiteRecord,
	StoreRecord,
	record_line,
	unit_records,
)
from dynamic_call_tree_resolution.gcc_dumps.taken import taken_line, unit_taken
from dynamic_call_tree_resolution.gcc_dumps.units import DUMP_FLAG as DUMP_FLAG
from dynamic_call_tree_resolution.gcc_dumps.units import build_units
from dynamic_call_tree_resolution.gcc_dumps.unnamed import shared_records
from dynamic_call_tree_resolution.gcc_dumps.writes import EVERY_STORE, unit_writes, write_line

if TYPE_CHECKING:
	from collections.abc import Iterator
	from pathlib import Path

	from dynamic_call_tree_resolution.descriptors import WriteTarget
	from dynamic_call_tree_resolution.gcc_dumps.coverage import Uncovered
	from dynamic_call_tree_resolution.gcc_dumps.names import UnitTypes
	from dynamic_call_tree_resolution.gcc_dumps.records import DumpRecord
	from dynamic_call_tree_resolution.gcc_dumps.writes import WriteOrPass


class DumpDescriptors(Struct):
	"""A build's descriptor records, and the statements no record could be made of."""

	lines: tuple[str, ...]
	"""Sorted, as the plugin's replay writes ``descriptors.txt``."""
	writes: tuple[str, ...]
	"""What every store writes, what calls hand code without a dump, and the scalar fields and
	variables whose address is taken, each sorted, then the line that marks the file as recording
	every store: a file cut short lacks it."""
	gaps: tuple[Gap, ...]
	uncovered: tuple[Uncovered, ...]
	units: int
	"""The build's C units."""
	dumps: int
	"""Those GCC wrote an alias dump for: a unit without a function has none."""


class _TypedUnit(Struct):
	"""A dumped unit, with the types its object describes."""

	parsed: ParsedUnit
	types: UnitTypes


def dump_descriptors(build_directory: Path, root: Path) -> DumpDescriptors:
	"""A build's descriptor records, from every unit's alias dump and object."""
	built = build_units(build_directory)
	units = tuple(
		ParsedUnit(
			dumped=unit,
			functions=dump_functions(unit.dump.read_text()) if unit.dump is not None else (),
			defined=(
				defined_functions(unit.object)
				if unit.dump is not None or unit.object.exists()
				else ()
			),
		)
		for unit in built.c
	)
	check_functions(units)
	check_code(units)
	dumped = Pipeline(units).then(partial(flatmap, dumped_names)).then(frozenset).value
	linked = Pipeline(units).then(partial(flatmap, linked_names)).then(frozenset).value
	described = tuple(
		_TypedUnit(parsed=unit, types=unit_types(unit.dumped.object, unit.functions))
		for unit in units
		if unit.dumped.dump is not None
	)
	names = shared_records(unit.types.unnamed for unit in described)
	typed = tuple(
		_TypedUnit(parsed=unit.parsed, types=with_shared_names(unit.types, names))
		for unit in described
	)
	records = tuple(flatmap(partial(_typed_records, root), typed))
	return DumpDescriptors(
		units=len(units),
		dumps=len(typed),
		lines=tuple(
			sorted(
				record_line(record)
				for record in records
				if isinstance(record, SiteRecord | StoreRecord)
			)
		),
		writes=(
			*sorted(
				write_line(record)
				for record in flatmap(partial(_typed_writes, root, linked), typed)
			),
			*sorted({taken_line(target) for target in flatmap(_typed_taken, typed)}),
			EVERY_STORE,
		),
		uncovered=tuple(uncovered(built, dumped)),
		gaps=tuple(record for record in records if isinstance(record, Gap)),
	)


def _typed_records(root: Path, unit: _TypedUnit) -> tuple[DumpRecord, ...]:
	return unit_records(unit.parsed.dumped.unit, unit.parsed.functions, unit.types, root)


def _typed_writes(root: Path, linked: frozenset[str], unit: _TypedUnit) -> Iterator[WriteOrPass]:
	return unit_writes(
		unit.parsed.dumped.unit,
		unit.parsed.functions,
		unit.types,
		root,
		linked.union(local_names(unit.parsed)),
	)


def _typed_taken(unit: _TypedUnit) -> Iterator[WriteTarget]:
	return unit_taken(unit.parsed.functions, unit.types)
