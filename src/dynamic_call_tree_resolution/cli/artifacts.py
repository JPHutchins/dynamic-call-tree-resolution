# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""A build's call graph and frames, and the image they come from."""

from typing import TYPE_CHECKING, Final

from salix import Struct

from dynamic_call_tree_resolution.callgraph import (
	CallEdge,
	callgraph_files,
)
from dynamic_call_tree_resolution.identity import (
	joined_by_title,
	joined_to_image,
	stack_names,
)
from dynamic_call_tree_resolution.linker import (
	Linkage,
	Membership,
	held_artifacts,
	linker_records,
)
from dynamic_call_tree_resolution.loader import (
	load,
)
from dynamic_call_tree_resolution.stack_analysis import (
	Frame,
	PriorityLevels,
	frame_key,
)
from dynamic_call_tree_resolution.stack_usage import (
	StackUsage,
	stack_usage_files,
)

if TYPE_CHECKING:
	from collections.abc import Mapping
	from pathlib import Path

	from dynamic_call_tree_resolution.call_sites import ProgramResolution
	from dynamic_call_tree_resolution.callgraph import CallgraphFile
	from dynamic_call_tree_resolution.model import Address, Program, RtosModel, UnresolvedSlot
	from dynamic_call_tree_resolution.report import SlotCounts
	from dynamic_call_tree_resolution.stack_usage import StackUsageFile


class HandlerNames(Struct):
	"""The stack-graph names of the handlers an A- or R-profile core's handler stack runs."""

	interrupts: Mapping[int, str]
	"""Each connected interrupt's handler, by interrupt number."""
	spurious: Mapping[int, str]
	"""An unconnected line's fatal handler, by interrupt number."""
	wrapper_calls: tuple[str, ...]


class Expansion(Struct):
	"""A build's call graph and frames, its indirect calls expanded against its ELF image."""

	expanded: tuple[CallEdge, ...]
	in_image_edges: tuple[CallEdge, ...]
	frames: tuple[Frame, ...]
	threads: frozenset[str]
	hardware_roots: frozenset[str]
	"""The handlers only the vector table holds, by their names in the stack graph."""
	unproven_roots: frozenset[str]
	"""The functions nothing calls, and nothing proves a record of."""
	unproven: frozenset[str]
	"""The frame keys of the functions that may have a record, when nothing proves whose it is."""
	exceptions: Mapping[int, str]
	"""Each exception's handler on an interrupt stack the RTOS model names, by exception
	number."""
	priority_levels: PriorityLevels
	own_edges: Mapping[str, tuple[CallEdge, ...]]
	"""Each thread's tree from its own analysis, by thread."""
	indirect_sites: int
	program: Program
	rtos: RtosModel
	resolution: ProgramResolution
	counts: SlotCounts
	unresolved: tuple[UnresolvedSlot, ...]
	image_functions: frozenset[str]
	membership: Membership
	dropped: Mapping[Linkage, frozenset[str]]
	"""The entries the linker left out of the image, by why; empty under name membership."""
	phantom_libcalls: frozenset[str]
	"""Libcalls a kept function's ``.ci`` records but the final link did not keep."""
	assumed_unwritten: AssumedUnwritten
	assumed_only_tracked_writes: AssumedOnlyTrackedWrites
	assumed_upward_frame_writes: AssumedCallers
	handlers: HandlerNames | None = None


class AssumedCallers(Struct):
	"""The callers whose indirect calls the assumptions changed, by frame key."""

	callers: frozenset[str]
	thread_callers: Mapping[str, frozenset[str]]
	"""The same, in each thread's own analysis."""


NO_ASSUMED_CALLERS: Final = AssumedCallers(callers=frozenset(), thread_callers={})


class AssumedOnlyTrackedWrites(Struct):
	"""What ``--assume-only-tracked-writes`` changed."""

	derived_writes: tuple[str, ...]
	"""The names a store derived from their object's own address writes after all."""
	changed: AssumedCallers


class AssumedUnwritten(Struct):
	"""What ``--assume-unwritten`` changed."""

	objects: tuple[str, ...]
	contradicted: tuple[str, ...]
	"""The objects a tracked store writes after all."""
	changed: AssumedCallers


class Artifacts(Struct):
	"""The ``.ci`` edges and ``.su`` frames a stack graph is built from."""

	edges: tuple[CallEdge, ...]
	frames: tuple[StackUsage, ...]
	unproven: frozenset[str]
	"""The functions that may have a record, when nothing proves whose it is."""
	unproven_indirect_calls: int
	"""The recorded calls through pointers of such functions."""
	membership: Membership
	held: frozenset[str]
	"""The frame keys of the functions the artifacts hold; the linker's choice under its
	membership."""
	dropped: Mapping[Linkage, frozenset[str]]
	phantom_libcalls: frozenset[str]
	"""Libcalls a kept function's ``.ci`` records but the final link did not keep."""


class Image(Struct):
	"""An ELF image, its analysis model and its functions' names in the stack graph."""

	elf: Path
	program: Program
	names: Mapping[Address, str]


def optional_image(elf: Path | None) -> Image | None:
	return loaded(elf) if elf is not None else None


def loaded(elf: Path) -> Image:
	program = load(elf)
	return Image(elf=elf, program=program, names=stack_names(program))


def build_artifacts(build_directory: Path, image: Image | None) -> Artifacts:
	match linker_records(image.elf) if image is not None else None:
		case None:
			return _named_artifacts(
				image,
				callgraph_files(build_directory),
				stack_usage_files(build_directory),
				Membership.NAMES,
				{},
				frozenset(),
			)
		case records:
			held = held_artifacts(
				records,
				build_directory,
				callgraph_files(build_directory),
				stack_usage_files(build_directory),
			)
			return _named_artifacts(
				image,
				held.callgraphs,
				held.usages,
				Membership.LINKER,
				held.dropped,
				held.phantom_libcalls,
			)


def _named_artifacts(
	image: Image | None,
	callgraphs: tuple[CallgraphFile, ...],
	usages: tuple[StackUsageFile, ...],
	membership: Membership,
	dropped: Mapping[Linkage, frozenset[str]],
	phantom_libcalls: frozenset[str],
) -> Artifacts:
	joined = (
		joined_to_image(image.program, image.names, callgraphs, usages)
		if image is not None
		else joined_by_title(callgraphs, usages)
	)
	return Artifacts(
		edges=joined.edges,
		frames=joined.frames,
		unproven=joined.unproven,
		unproven_indirect_calls=joined.unproven_indirect_calls,
		membership=membership,
		held=frozenset(
			(
				*map(frame_key, joined.unproven),
				*(frame_key(edge.caller) for edge in joined.edges),
				*(frame_key(frame.function) for frame in joined.frames),
			)
		),
		dropped=dropped,
		phantom_libcalls=phantom_libcalls,
	)
