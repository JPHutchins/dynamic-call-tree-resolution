# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Build directories as CMake leaves them, with the alias dumps `dctr descriptors` reads."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from typing import TYPE_CHECKING, Protocol

from salix import Struct

from dynamic_call_tree_resolution.gcc_dumps import DUMP_FLAG, dump_descriptors
from tests.toolchains import FIXTURES, cortex_m3_unit

if TYPE_CHECKING:
	from collections.abc import Mapping
	from pathlib import Path

	class _Compiler(Protocol):
		def __call__(self, *flags: str) -> tuple[str, ...]: ...


class Compile(Struct):
	"""One unit's compile, as compile_commands.json records it."""

	source: Path
	output: str
	command: tuple[str, ...]


def build_units(
	directory: Path,
	sources: tuple[Path, ...],
	*flags: str,
	compiler: _Compiler = cortex_m3_unit,
) -> Path:
	"""A build directory: each source's object, its alias dump beside it, compile_commands.json."""
	(directory / "CMakeFiles" / "app.dir").mkdir(parents=True, exist_ok=True)
	compiles = tuple(
		Compile(
			source=source,
			output=f"CMakeFiles/app.dir/{source.name}.obj",
			command=compiler(*flags, str(source), "-o", f"CMakeFiles/app.dir/{source.name}.obj"),
		)
		for source in sources
	)
	for compile_ in compiles:
		subprocess.run(compile_.command, cwd=directory, check=True, capture_output=True)
	(directory / "compile_commands.json").write_text(
		json.dumps(compile_commands(directory, compiles))
	)
	return directory


def compile_commands(directory: Path, compiles: tuple[Compile, ...]) -> tuple[dict[str, str], ...]:
	return tuple(
		{
			"directory": str(directory),
			"command": shlex.join(compile_.command),
			"file": str(compile_.source),
			"output": compile_.output,
		}
		for compile_ in compiles
	)


def dumped_build(directory: Path, *sources: Path) -> Path:
	return build_units(directory, sources or (FIXTURES / "gcc_dumps.c",), "-O2", "-g", DUMP_FLAG)


def written_source(directory: Path, name: str, text: str) -> Path:
	"""A source file older than any dump, even when the clock steps back."""
	(directory / name).write_text(text)
	os.utime(directory / name, (0, 0))
	return directory / name


def described_build(directory: Path, sources: Mapping[str, str], *flags: str) -> frozenset[str]:
	"""Every record of a build, by its kind, function and what it says, without unit and place."""
	written = tuple(written_source(directory, name, text) for name, text in sources.items())
	described = dump_descriptors(
		build_units(
			directory / "build",
			tuple(source for source in written if source.suffix == ".c"),
			"-O2",
			"-g",
			DUMP_FLAG,
			*flags,
		),
		directory,
	)
	return frozenset(
		(
			*(
				"\t".join(
					field
					for index, field in enumerate(line.split("\t"))
					if index not in (1, 3, 4, 5) or line.startswith("taken")
				)
				for line in (*described.lines, *described.writes[:-1])
			),
			*(f"gap\t{gap.at.function}" for gap in described.gaps),
		)
	)
