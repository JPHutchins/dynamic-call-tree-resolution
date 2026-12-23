# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""A build's C units, each with the alias dump GCC wrote beside its object, and its assembly."""

from __future__ import annotations

import shlex
from glob import escape
from pathlib import Path, PurePosixPath
from typing import Final

import msgspec
from salix import Struct

DUMP_FLAG: Final = "-fdump-tree-alias-lineno"
_C_SUFFIX: Final = ".c"
_ASSEMBLY_SUFFIXES: Final = frozenset({".S", ".s", ".sx", ".asm"})
_READ_SUFFIXES: Final = _ASSEMBLY_SUFFIXES | {_C_SUFFIX}


class DumpedUnit(Struct):
	"""One C unit of the build, with its alias dump when GCC wrote one."""

	unit: str
	"""The build's path of the unit's object, without its suffix."""
	source: Path
	object: Path
	dump: Path | None
	"""None for a unit without a function, for which GCC writes no dump."""


class AssemblyUnit(Struct):
	"""One assembly unit of the build, which has no alias dump."""

	unit: str
	object: Path


class BuildUnits(Struct):
	"""What a build compiles."""

	c: tuple[DumpedUnit, ...]
	assembly: tuple[AssemblyUnit, ...]


class _CompileCommand(Struct):
	"""One entry of a CMake compile_commands.json."""

	directory: str
	command: str
	file: str
	output: str


def build_units(build_directory: Path) -> BuildUnits:
	"""The build's units, each C unit paired with its alias dump.

	Raises:
		ValueError: when a unit is neither C nor assembly, when a C unit was compiled without the
			dump flag, when its dump is older than its source, so that it was written before the
			source last changed, or when several dumps match its object.
	"""
	entries = tuple(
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
	)
	unread = tuple(entry.file for entry in entries if _suffix(entry) not in _READ_SUFFIXES)
	if unread:
		raise ValueError(
			f"{len(unread)} units are neither C nor assembly, such as {unread[0]}: what they store "
			"would be left out"
		)
	commands = tuple(entry for entry in entries if _suffix(entry) == _C_SUFFIX)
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
	return BuildUnits(
		c=units,
		assembly=tuple(
			_assembly_unit(build_directory, entry)
			for entry in entries
			if _suffix(entry) in _ASSEMBLY_SUFFIXES
		),
	)


def _suffix(command: _CompileCommand) -> str:
	return PurePosixPath(command.file).suffix


def _assembly_unit(build_directory: Path, command: _CompileCommand) -> AssemblyUnit:
	output = _output(build_directory, command)
	return AssemblyUnit(unit=output.with_suffix("").as_posix(), object=build_directory / output)


def _dumped_unit(build_directory: Path, command: _CompileCommand) -> DumpedUnit:
	"""One C unit.

	Raises:
		ValueError: when several dumps match the unit's object.
	"""
	output = _output(build_directory, command)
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


def _output(build_directory: Path, command: _CompileCommand) -> Path:
	"""An object's path in the build, or in its entry's directory if the build moved."""
	recorded = Path(command.directory) / command.output
	return (
		recorded.relative_to(build_directory.resolve())
		if recorded.is_relative_to(build_directory.resolve())
		else recorded.relative_to(command.directory)
	)
