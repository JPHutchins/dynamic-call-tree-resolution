# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""``dctr stack``'s rows with some unresolved calls given their true targets."""

from __future__ import annotations

from functools import partial, reduce
from typing import TYPE_CHECKING, Final
from unittest.mock import patch

from salix import Struct, replace

from dynamic_call_tree_resolution.callgraph import CallPair, EdgeKind
from dynamic_call_tree_resolution.cli import expansion as expansion_module
from dynamic_call_tree_resolution.cli.stack import (
	in_image,
	own_stack_graphs,
	with_interrupt_stack,
)
from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.identity import stack_name
from dynamic_call_tree_resolution.model import Dead, SystemThread
from dynamic_call_tree_resolution.rtos import RtosChoice, rtos_model
from dynamic_call_tree_resolution.stack_analysis import (
	INDIRECT_CALLEE,
	AssumedFrame,
	frame_key,
	stack_graph,
	thread_reports,
)
from dynamic_call_tree_resolution.vsa.frames import code_measure, own_frames
from dynamic_call_tree_resolution.vsa.lattice import Known
from experiments.real_build.truth import MERGED, ROUNDS, Cause, Round

if TYPE_CHECKING:
	from collections.abc import Mapping
	from collections.abc import Set as AbstractSet

	from dynamic_call_tree_resolution.call_sites import ProgramResolution
	from dynamic_call_tree_resolution.callgraph import CallEdge
	from dynamic_call_tree_resolution.cli.artifacts import Artifacts, Expansion, Image
	from dynamic_call_tree_resolution.model import Address, CallSite, Program, RtosModel
	from dynamic_call_tree_resolution.stack_analysis import Frame, StackGraph, StackReport
	from experiments.real_build.sites import Located


class RunTimeThread(Struct):
	"""A thread the image creates with ``k_thread_create`` while it runs."""

	name: str
	entry: str


THREADS: Final[tuple[RunTimeThread, ...]] = (
	RunTimeThread("logging", "log_process_thread_func"),
	RunTimeThread("work queue", "work_queue_main"),
	RunTimeThread("usbd", "usbd_thread"),
	RunTimeThread("USB controller", "udc_sam_usbhs_thread_0"),
	RunTimeThread("USB controller", "udc_stm32_thread_handler"),
	RunTimeThread("gs_usb RX", "gs_usb_rx_thread"),
	RunTimeThread("gs_usb TX", "gs_usb_tx_thread"),
)


class Measured(Struct):
	"""One run of the stack analysis."""

	expansion: Expansion
	graph: StackGraph
	rows: tuple[StackReport, ...]


class Build(Struct):
	"""A build, with the analysis of its image and what each unresolved call really calls."""

	artifacts: Artifacts
	image: Image
	resolution: ProgramResolution
	located: tuple[Located, ...]


def measured(build: Build, removed: AbstractSet[Cause]) -> Measured:
	"""The stack rows, run-time threads included, as they'd be without these causes."""
	true_targets = {
		located.site: located.targets for located in build.located if located.cause in removed
	}
	complete_callers = expansion_module.resolved_callers
	merged_callers = (
		_merged_callers(build) if Cause.MERGED_CALLS in removed else frozenset[str]()
	) | (_split_callers(build) if Cause.OTHER_NAME in removed else frozenset[str]())

	def with_threads(program: Program, *given: object) -> RtosModel:
		return with_run_time_threads(program, rtos_model(program, *given))  # type: ignore[arg-type]

	with (
		patch.object(
			expansion_module, "resolve", return_value=_injected(build.resolution, true_targets)
		),
		patch.object(expansion_module, "rtos_model", with_threads),
		patch.object(
			expansion_module,
			"resolved_callers",
			lambda *given: complete_callers(*given) | merged_callers,
		),
	):
		found = expansion_module.expand_from_elf(
			build.artifacts,
			build.image,
			narrow_by_signature=False,
			narrow_by_field=False,
			rtos=RtosChoice.AUTO,
		)
	expansion = repaired(build, found, removed)
	graph = stack_graph(
		expansion.expanded,
		expansion.frames,
		entry_edges=expansion.in_image_edges,
		hardware_roots=expansion.hardware_roots,
	)
	return Measured(
		expansion=expansion,
		graph=graph,
		rows=in_image(
			thread_reports(
				with_interrupt_stack(expansion, graph),
				own_stack_graphs(expansion, frozenset()),
				expansion.rtos,
			),
			expansion,
		),
	)


def with_run_time_threads(program: Program, model: RtosModel) -> RtosModel:
	return replace(
		model,
		system_threads=(
			*model.system_threads,
			*(
				SystemThread(name=thread.name, entry=address)
				for thread in THREADS
				for address, function in program.functions.items()
				if function.name == thread.entry
			),
		),
	)


def _injected(
	resolution: ProgramResolution, true_targets: Mapping[Address, frozenset[Address]]
) -> ProgramResolution:
	def corrected(site: CallSite) -> CallSite:
		targets = true_targets.get(site.site_address)
		return (
			site
			if targets is None
			else replace(site, target=Known(values=targets) if targets else Dead())
		)

	return replace(
		resolution,
		sites=tuple(map(corrected, resolution.sites)),
		threads={
			name: replace(own, sites=tuple(map(corrected, own.sites)))
			for name, own in resolution.threads.items()
		},
	)


def _merged_callers(build: Build) -> frozenset[str]:
	"""The callers whose recorded calls a merged site stands for."""
	places = frozenset((merged.function, merged.place) for merged in MERGED)
	sites = frozenset(
		located.site
		for located in build.located
		if (located.place.function, located.place.line) in places
	)
	return frozenset(
		frame_key(stack_name(build.image.program, build.image.names, site.caller_address))
		for site in build.resolution.sites
		if site.site_address in sites
	)


def _split_callers(build: Build) -> frozenset[str]:
	"""The callers that share a name, and so each other's recorded calls."""
	return frozenset(caller for caller in _site_callers(build) if "@" in caller)


def _site_callers(build: Build) -> frozenset[str]:
	return frozenset(
		_key(stack_name(build.image.program, build.image.names, site.caller_address))
		for site in build.resolution.sites
	)


def repaired(build: Build, expansion: Expansion, removed: AbstractSet[Cause]) -> Expansion:
	"""The expansion without the removed causes that lie in the graph and not at a site."""
	edited = partial(_repaired_edges, build, removed)
	return replace(
		expansion,
		expanded=edited(expansion.expanded),
		own_edges={thread: edited(edges) for thread, edges in expansion.own_edges.items()},
		frames=(*expansion.frames, *_added_frames(expansion, removed)),
	)


def _repaired_edges(
	build: Build, removed: AbstractSet[Cause], edges: tuple[CallEdge, ...]
) -> tuple[CallEdge, ...]:
	own_calls = _own_calls(build) if Cause.OTHER_NAME in removed else frozenset[CallPair]()
	callers = _site_callers(build)
	kept = (
		edge
		for edge in edges
		if not (
			Cause.OTHER_NAME in removed
			and edge.kind is EdgeKind.FALLBACK
			and "@" in edge.caller
			and _key(edge.caller) not in callers
		)
		and not (
			Cause.OTHER_NAME in removed
			and _base(edge.caller) == _base(edge.callee)
			and edge.callee != INDIRECT_CALLEE
			and not _calls(own_calls, edge)
		)
		and not (Cause.SWITCH_HELPER in removed and _runs_on(edge))
	)
	return reduce(_unrolled, (cycle for cycle in ROUNDS if cycle.cause in removed), tuple(kept))


def _own_calls(build: Build) -> frozenset[CallPair]:
	"""The direct calls in the image's code between functions of one source name."""
	names = build.image.names
	code = own_frames(code_measure(build.image.program, build.resolution.falls), frozenset(names))
	return frozenset(
		CallPair(caller=_key(names[caller]), callee=_key(names[callee]))
		for caller, own in code.items()
		for callee in own.callees
		if callee in names and _base(names[caller]) == _base(names[callee])
	)


def _calls(own_calls: frozenset[CallPair], edge: CallEdge) -> bool:
	return CallPair(caller=_key(edge.caller), callee=_key(edge.callee)) in own_calls


def _key(name: str) -> str:
	return frame_key(name)


def _base(name: str) -> str:
	return frame_key(frame_key(name).partition("@")[0])


def _runs_on(edge: CallEdge) -> bool:
	return "+0x" in edge.callee


NESTED: Final = " (nested)"


def _unrolled(edges: tuple[CallEdge, ...], cycle: Round) -> tuple[CallEdge, ...]:
	return tuple(flatmap(partial(_in_rounds, cycle), edges))


def _in_rounds(cycle: Round, edge: CallEdge) -> tuple[CallEdge, ...]:
	caller, callee = frame_key(edge.caller), frame_key(edge.callee)
	return (
		replace(edge, callee=callee + NESTED)
		if caller in cycle.closing_callers and callee == cycle.again
		else edge,
		*(
			(
				replace(
					edge,
					caller=caller + NESTED,
					callee=callee + NESTED if callee in cycle.nested else edge.callee,
				),
			)
			if caller in cycle.nested and callee not in cycle.ends
			else ()
		),
	)


def _added_frames(expansion: Expansion, removed: AbstractSet[Cause]) -> tuple[Frame, ...]:
	return (
		*(
			replace(frame, function=frame_key(frame.function) + NESTED)
			for cycle in ROUNDS
			if cycle.cause in removed
			for frame in expansion.frames
			if frame_key(frame.function) in cycle.nested
		),
		*(
			AssumedFrame(function=DIVISION, bytes=DIVISION_BYTES)
			for _ in range(1)
			if Cause.SHARED_BODY in removed
			and any(edge.callee == DIVISION for edge in expansion.expanded)
		),
	)


DIVISION: Final = "__aeabi_uidivmod"
DIVISION_BYTES: Final = 12
"""Its ``push {r0, r1, lr}``; the body it calls pushes nothing."""
