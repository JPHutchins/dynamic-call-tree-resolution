# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""The ``descriptors`` command."""

import sys
from pathlib import Path  # cyclopts evaluates Annotated[Path, ...] at runtime
from typing import Annotated, assert_never

from cyclopts import Parameter

from dynamic_call_tree_resolution.cli.app import app
from dynamic_call_tree_resolution.gcc_dumps import dump_descriptors
from dynamic_call_tree_resolution.gcc_dumps.coverage import (
	AssemblyTakesFunctions,
	MissingObject,
	Uncovered,
)


@app.command  # type: ignore[misc]
def descriptors(
	build_directory: Annotated[
		Path,
		Parameter(help="build directory with compile_commands.json, its objects and their dumps"),
	],
	*,
	root: Annotated[Path, Parameter(help="write source paths relative to this directory")] = Path(),
	output: Annotated[
		Path | None,
		Parameter(
			help="file to write; BUILD_DIRECTORY/zephyr/descriptors.txt, where --narrow-by-field "
			"reads it, by default"
		),
	] = None,
) -> None:
	"""Write a build's descriptors.txt from the alias dumps its own GCC wrote, without a plugin.

	Build every C unit with -fdump-tree-alias-lineno, -g and optimization: GCC runs the alias
	pass, and so dumps a function, only when optimizing it, and writes no dump for a unit without
	a function. Each unit's object supplies the types its dump names. A function without a dump,
	or a store of a function this cannot place, fails rather than leave a target out. Checked
	against GCC 14.3: the Zephyr SDK 1.0.1's 14.3.0 and Arm GNU 14.3.1, whose descriptors plugin
	writes the same site and store records.

	The file also records what every store writes: a field, a variable, every member of a record,
	nothing named, or, where the types can't tell, anything. A builtin that writes through an
	argument, such as memcpy or an atomic, counts as a store. Each pointer a call hands a function
	no dump defines, an unknown callee, or inline assembly is recorded with the argument it is. So is
	each scalar field and variable whose address a function takes or computes, which alone a store
	naming no field can reach. The file ends with a line marking it as recording every store.

	Raises:
		ValueError: for a store of a function into a record or variable the unit's types do not
			describe.
	"""
	described = dump_descriptors(build_directory, root.resolve())
	for unit in described.uncovered:
		print(_uncovered(unit), file=sys.stderr)
	for gap in described.gaps:
		print(
			f"no known type or symbol for {gap.at.file}:{gap.at.line}:{gap.at.column} in {gap.at.function}: "
			f"{gap.statement}",
			file=sys.stderr,
		)
	if described.gaps:
		raise ValueError(
			f"{len(described.gaps)} stores that may be of a function are into a record or variable "
			"that the debug information doesn't describe for certain, so descriptors.txt would leave "
			"their targets out: none was written"
		)
	(output or build_directory / "zephyr" / "descriptors.txt").write_text(
		"".join(f"{line}\n" for line in (*described.lines, *described.writes))
	)
	taken = sum(line.startswith("taken\t") for line in described.writes)
	print(
		f"{len(described.lines)} records, {len(described.writes) - 1 - taken} writes and {taken} "
		f"addresses taken from the alias dumps of {described.dumps} of {described.units} C units",
		file=sys.stderr,
	)


def _uncovered(unit: Uncovered) -> str:
	match unit:
		case MissingObject():
			return f"{unit.unit} has no object: what it stores is not recorded"
		case AssemblyTakesFunctions():
			return (
				f"{unit.unit} is assembly that takes the address of {', '.join(unit.functions)}: "
				"what it stores is not recorded"
			)
		case _ as unreachable:
			assert_never(unreachable)
