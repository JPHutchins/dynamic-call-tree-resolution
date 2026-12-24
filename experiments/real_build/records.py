# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""GCC's records against the image's code, and the stack rows that each would give.

``python -m experiments.real_build.records BUILD...``; with ``--truth`` first, the builds are the
CANnectivity ones, and the rows are also printed without any cause of an unbounded row.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

from salix import replace

from experiments.real_build.builds import STACKS, analyzed, depths
from experiments.real_build.code_frames import (
	Compared,
	agreeing,
	code_alone,
	compared,
	deeper,
)
from experiments.real_build.truth import Cause

if TYPE_CHECKING:
	from collections.abc import Mapping

	from experiments.real_build.builds import Depth
	from experiments.real_build.injection import Build


def verdict(function: Compared) -> str:
	recorded = max((frame.bytes for frame in function.recorded), default=None)
	match function.code:
		case None:
			return f"unmeasured, {function.unmeasured}"
		case code if recorded is None:
			return "code alone"
		case code if code.bytes == recorded:
			return "equal"
		case code if code.bytes > recorded:
			return "code deeper"
		case _:
			return "code shallower"


def report(directory: Path, *, with_truth: bool) -> None:
	build = analyzed(directory, with_truth=with_truth)
	functions = compared(build.artifacts, build.image, build.resolution.falls)
	print(f"== {directory.name}: {len(functions)} functions")
	for kind, count in sorted(Counter(map(verdict, functions)).items()):
		print(f"{kind}: {count}")
	for function in functions:
		if verdict(function) not in ("equal", "code alone"):
			code = function.code.bytes if function.code is not None else function.at
			recorded = sorted({frame.bytes for frame in function.recorded})
			print(f"  {verdict(function)}: {function.name}, recorded {recorded}, code {code}")
		more = sorted(function.code_calls - function.recorded_calls - {function.name})
		if more and function.recorded:
			print(f"  code calls more: {function.name}: {', '.join(more)}")
	for removed in (frozenset[Cause](), frozenset(Cause))[: 1 + with_truth]:
		print(f"-- rows without {len(removed)} causes")
		_rows(build, functions, removed)


def _rows(build: Build, functions: tuple[Compared, ...], removed: frozenset[Cause]) -> None:
	recorded = depths(build, removed)
	artifacts = build.artifacts
	for name, changed in (
		("the code alone", code_alone(artifacts)),
		("records the code confirms", agreeing(artifacts, functions)),
		("records raised to the code", deeper(artifacts, functions)),
	):
		_compare(name, recorded, depths(replace(build, artifacts=changed), removed))


def _compare(name: str, recorded: Mapping[str, Depth], changed: Mapping[str, Depth]) -> None:
	both = sorted(recorded.keys() & changed.keys())
	lost = tuple(entry for entry in both if recorded[entry].exact and not changed[entry].exact)
	gained = tuple(entry for entry in both if changed[entry].exact and not recorded[entry].exact)
	moved = tuple(
		entry
		for entry in both
		if recorded[entry].exact and changed[entry].exact and recorded[entry] != changed[entry]
	)
	print(
		f"{name}: exact {sum(depth.exact for depth in recorded.values())} -> "
		f"{sum(depth.exact for depth in changed.values())}; lost {len(lost)}, "
		f"gained {len(gained)}, other bytes {len(moved)}, no row {len(recorded) - len(both)}"
	)
	for entry in (*moved, *(entry for entry in STACKS if entry in both)):
		print(f"  {entry}: {recorded[entry]} -> {changed[entry]}")


if __name__ == "__main__":
	truth = "--truth" in sys.argv
	for given in sys.argv[1 + truth :]:
		report(Path(given), with_truth=truth)
