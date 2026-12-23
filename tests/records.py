# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Writing the ``.ci`` and ``.su`` files GCC would, with frames and calls of a test's choice."""

from __future__ import annotations

from itertools import chain, groupby
from pathlib import Path
from typing import TYPE_CHECKING

from salix import Struct

from dynamic_call_tree_resolution import load
from dynamic_call_tree_resolution.model import SourceLocation

if TYPE_CHECKING:
	from collections.abc import Mapping

	from dynamic_call_tree_resolution import CallEdge, Program


class _Recorded(Struct, order=True):
	"""One function's record, in the unit that declares it."""

	source: str
	function: str
	location: SourceLocation


def write_records(
	directory: Path, elf: Path, frames: Mapping[str, int], calls: tuple[CallEdge, ...] = ()
) -> None:
	"""Record functions where the image declares them, and the others in a unit it dropped."""
	program = load(elf)
	for index, (source, group) in enumerate(
		groupby(
			sorted(
				_recorded(program, name) for name in frames.keys() | {edge.caller for edge in calls}
			),
			key=_source,
		)
	):
		records = tuple(group)
		names = frozenset(record.function for record in records)
		(directory / f"{index}.ci").write_text(
			"".join(
				(
					f'graph: {{ title: "{source}"\n',
					*(_node(source, record, frames) for record in records),
					*(
						f'edge: {{ sourcename: "{edge.caller}" targetname: "{edge.callee}" }}\n'
						for edge in calls
						if edge.caller in names
					),
					"}\n",
				)
			)
		)
		(directory / f"{index}.su").write_text(
			"".join(
				f"{_place(source, record)}:{record.function}\t{frames[record.function]}\tstatic\n"
				for record in records
				if record.function in frames
			)
		)


def _recorded(program: Program, name: str) -> _Recorded:
	declared = tuple(
		chain.from_iterable(
			program.declarations.get(address, ())
			for address in program.symbol_addresses.get(name, frozenset())
		)
	)
	match declared:
		case ():
			return _Recorded(
				source="dropped.c",
				function=name,
				location=SourceLocation(file="dropped.c", line=1, column=1),
			)
		case _:
			(declaration,) = declared
			return _Recorded(
				source=declaration.unit.source, function=name, location=declaration.location
			)


def _source(record: _Recorded) -> str:
	return record.source


def _place(source: str, record: _Recorded) -> str:
	return (
		f"{Path(source).with_name(record.location.file)}"
		f":{record.location.line}:{record.location.column}"
	)


def _node(source: str, record: _Recorded, frames: Mapping[str, int]) -> str:
	frame = (
		rf"\n{frames[record.function]} bytes (static)\n0 dynamic objects"
		if record.function in frames
		else ""
	)
	return (
		f'node: {{ title: "{record.function}" '
		rf'label: "{record.function}\n{_place(source, record)}{frame}" }}'
		"\n"
	)
