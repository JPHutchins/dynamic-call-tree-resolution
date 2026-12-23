# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""A build's C units, each with the alias dump GCC wrote beside its object."""

from __future__ import annotations

import shlex
from glob import escape
from pathlib import Path
from typing import Final

import msgspec
from salix import Struct

DUMP_FLAG: Final = "-fdump-tree-alias-lineno"


class DumpedUnit(Struct):
	"""One C unit of the build, with its alias dump when GCC wrote one."""

	unit: str
	"""The build's path of the unit's object, without its suffix."""
	source: Path
	object: Path
	dump: Path | None
	"""None for a unit without a function, for which GCC writes no dump."""


class _CompileCommand(Struct):
	"""One entry of a CMake compile_commands.json."""

	directory: str
	command: str
	file: str
	output: str


def dumped_units(build_directory: Path) -> tuple[DumpedUnit, ...]:
	"""The build's C units, each paired with its alias dump.

	Raises:
		ValueError: when a unit was compiled without the dump flag, when its dump is older than its
			source, so that it was written before the source last changed, or when several dumps
			match its object.
	"""
	commands = tuple(
		_CompileCommand(
			directory=entry["directory"],
			command=entry["command"],
			file=entry["file"],
			output=entry["output"],
		)
		for entry in msgspec.json.decode(
			(build_directory / "compile_commands.json").read_bytes(),
			type=tuple[dict[str, str], ...],
		)
		if entry["file"].endswith(".c")
	)
	undumped = tuple(
		command.file for command in commands if DUMP_FLAG not in shlex.split(command.command)
	)
	if undumped:
		raise ValueError(
			f"{len(undumped)} of {len(commands)} C units were compiled without {DUMP_FLAG}, such "
			f"as {undumped[0]}"
		)
	units = tuple(_dumped_unit(build_directory, command) for command in commands)
	stale = tuple(
		unit.unit
		for unit in units
		if unit.dump is not None
		and unit.source.exists()
		and unit.dump.stat().st_mtime < unit.source.stat().st_mtime
	)
	if stale:
		raise ValueError(
			f"{len(stale)} alias dumps are older than their sources, such as {stale[0]}'s: rebuild"
		)
	return units


def _dumped_unit(build_directory: Path, command: _CompileCommand) -> DumpedUnit:
	"""One unit, by its object's path in the build, or in its entry's directory if the build moved.

	Raises:
		ValueError: when several dumps match the unit's object.
	"""
	recorded = Path(command.directory) / command.output
	output = (
		recorded.relative_to(build_directory.resolve())
		if recorded.is_relative_to(build_directory.resolve())
		else recorded.relative_to(command.directory)
	)
	dumps = tuple(
		sorted(
			(build_directory / output.parent).glob(
				f"{escape(output.stem)}{escape(Path(command.file).suffix)}.*.alias"
			)
		)
	)
	if len(dumps) > 1:
		raise ValueError(
			f"{len(dumps)} alias dumps match {output}, such as {dumps[0]}: remove all but one"
		)
	return DumpedUnit(
		unit=output.with_suffix("").as_posix(),
		source=Path(command.directory) / command.file,
		object=build_directory / output,
		dump=dumps[0] if dumps else None,
	)
