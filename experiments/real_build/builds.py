# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""A Zephyr build loaded and analyzed, with what its unresolved calls really call."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Final, assert_never

from salix import Struct

from dynamic_call_tree_resolution.call_sites import resolve
from dynamic_call_tree_resolution.cli.artifacts import build_artifacts, loaded
from dynamic_call_tree_resolution.cli.measures import build_kconfig
from dynamic_call_tree_resolution.rtos import RtosChoice, rtos_model
from dynamic_call_tree_resolution.stack_analysis import Bounded, Unbounded
from experiments.real_build.injection import THREADS, Build, measured
from experiments.real_build.sites import located_sites

if TYPE_CHECKING:
	from collections.abc import Mapping
	from collections.abc import Set as AbstractSet
	from pathlib import Path

	from experiments.real_build.truth import Cause

STACKS: Final = (
	"z_main_thread",
	"z_idle_threads",
	"z_interrupt_stacks",
	*sorted({thread.name for thread in THREADS}),
)
"""The rows of the image's stacks."""


class Depth(Struct):
	"""A row's bytes, exact or at least."""

	bytes: int
	exact: bool


def analyzed(directory: Path, *, with_truth: bool) -> Build:
	sys.setrecursionlimit(100_000)
	elf = directory / "zephyr/zephyr.elf"
	image = loaded(elf)
	resolution = resolve(
		image.program, rtos_model(image.program, RtosChoice.AUTO, build_kconfig(elf))
	)
	return Build(
		artifacts=build_artifacts(directory, image),
		image=image,
		resolution=resolution,
		located=located_sites(elf, image.program, resolution) if with_truth else (),
	)


def depths(build: Build, removed: AbstractSet[Cause]) -> Mapping[str, Depth]:
	return {row.entry: depth(row.bound) for row in measured(build, removed).rows}


def depth(bound: Bounded | Unbounded) -> Depth:
	match bound:
		case Bounded(bytes=size):
			return Depth(bytes=size, exact=True)
		case Unbounded(at_least=size):
			return Depth(bytes=size, exact=False)
		case _ as unreachable:
			assert_never(unreachable)
