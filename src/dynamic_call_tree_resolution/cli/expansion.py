# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Expanding a build's indirect calls from its image."""

from functools import partial
from typing import TYPE_CHECKING, assert_never

from salix import Struct

from dynamic_call_tree_resolution.call_sites import (
	narrowed_targets,
	per_caller_candidates,
	resolve,
)
from dynamic_call_tree_resolution.callgraph import (
	CallEdge,
	CallPair,
	EdgeKind,
	call_pair,
)
from dynamic_call_tree_resolution.cli.artifacts import (
	NO_ASSUMED_CALLERS,
	Artifacts,
	AssumedCallers,
	AssumedOnlyTrackedWrites,
	AssumedUnwritten,
	Expansion,
	HandlerNames,
	Image,
	build_artifacts,
	loaded,
)
from dynamic_call_tree_resolution.cli.measures import (
	Targets,
	build_kconfig,
	code_measures,
	exception_priority_levels,
	image_function_names,
	own_thread_graphs,
	recorded_exits,
	register_callers,
	resolved_callers,
	stack_nodes,
	thread_graph,
	unrecorded_sites,
)
from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.descriptors import load_descriptors
from dynamic_call_tree_resolution.field_narrowing import field_narrowings
from dynamic_call_tree_resolution.identity import (
	stack_name,
)
from dynamic_call_tree_resolution.loader import (
	line_spans,
)
from dynamic_call_tree_resolution.model import Address, HandlerStack, InstructionFamily
from dynamic_call_tree_resolution.points_to import null_slots, unresolved_slots
from dynamic_call_tree_resolution.report import (
	slot_counts,
)
from dynamic_call_tree_resolution.rtos import RtosChoice, rtos_model
from dynamic_call_tree_resolution.span import Span
from dynamic_call_tree_resolution.stack_analysis import (
	INDIRECT_CALLEE,
	expand_indirect_calls,
	frame_key,
)
from dynamic_call_tree_resolution.vsa.abi import normalized
from dynamic_call_tree_resolution.vsa.frames import (
	CodeMeasure,
	code_depths,
	code_measure,
)
from dynamic_call_tree_resolution.vsa.links import linked_calls
from dynamic_call_tree_resolution.vsa.vectors import (
	exception_handlers,
	hardware_handlers,
)

if TYPE_CHECKING:
	from collections.abc import Callable, Mapping
	from pathlib import Path

	from dynamic_call_tree_resolution.call_sites import ProgramResolution
	from dynamic_call_tree_resolution.field_narrowing import NarrowedSpan
	from dynamic_call_tree_resolution.model import CallSite, Program, RtosModel
	from dynamic_call_tree_resolution.stack_usage import StackUsage
	from dynamic_call_tree_resolution.vsa.links import LinkedCall


def field_narrowed_spans(elf: Path, program: Program) -> tuple[NarrowedSpan, ...]:
	descriptors = load_descriptors(elf.parent / "descriptors.txt")
	return field_narrowings(
		program,
		descriptors,
		line_spans(elf, frozenset(site.location for site in descriptors.sites)),
	)


def elf_expansion(
	build_directory: Path,
	elf: Path,
	*,
	narrow_by_signature: bool,
	narrow_by_field: bool,
	rtos: RtosChoice,
	assume_unwritten: tuple[str, ...] = (),
	assume_only_tracked_writes: tuple[str, ...] = (),
	assume_upward_frame_writes: bool = False,
) -> Expansion:
	"""Expand a build directory's indirect calls against its ELF image."""
	image = loaded(elf)
	return expand_from_elf(
		build_artifacts(build_directory, image),
		image,
		narrow_by_signature=narrow_by_signature,
		narrow_by_field=narrow_by_field,
		rtos=rtos,
		assume_unwritten=assume_unwritten,
		assume_only_tracked_writes=assume_only_tracked_writes,
		assume_upward_frame_writes=assume_upward_frame_writes,
	)


def expand_from_elf(
	artifacts: Artifacts,
	image: Image,
	*,
	narrow_by_signature: bool,
	narrow_by_field: bool,
	rtos: RtosChoice,
	assume_unwritten: tuple[str, ...] = (),
	assume_only_tracked_writes: tuple[str, ...] = (),
	assume_upward_frame_writes: bool = False,
) -> Expansion:
	image_functions = image_function_names(artifacts, image)
	in_image_edges = tuple(
		edge for edge in artifacts.edges if frame_key(edge.caller) in image_functions
	)
	indirect_sites = artifacts.unproven_indirect_calls + sum(
		edge.callee == INDIRECT_CALLEE for edge in in_image_edges
	)
	unproven = frozenset(map(frame_key, artifacts.unproven))
	model = rtos_model(image.program, rtos, build_kconfig(image.elf))
	unwritten = _named(image.program, "--assume-unwritten", assume_unwritten)
	only_tracked = _named(image.program, "--assume-only-tracked-writes", assume_only_tracked_writes)
	resolution = resolve(
		image.program,
		model,
		assumed_unwritten=tuple(named.span for named in unwritten),
		only_tracked_writes=tuple(named.span for named in only_tracked),
		upward_frame_writes=_upward_frame_writes(image.program, assume_upward_frame_writes),
	)
	changed = (
		_assumed_callers(image, model, resolution)
		if assume_unwritten or assume_only_tracked_writes or assume_upward_frame_writes
		else NO_ASSUMED_CALLERS
	)
	narrowed_by_field = field_narrowed_spans(image.elf, image.program) if narrow_by_field else ()
	hardware_roots = frozenset(
		stack_name(image.program, image.names, handler)
		for handler in hardware_handlers(image.program)
	)
	exceptions = (
		{
			number: frame_key(stack_name(image.program, image.names, handler))
			for number, handler in exception_handlers(image.program).items()
		}
		if model.interrupt_stack is not None
		else {}
	)
	candidates = per_caller_candidates(
		image.program,
		resolution.sites,
		resolution.assignments,
		narrow_by_signature=narrow_by_signature,
		narrowed_by_field=narrowed_by_field,
		names=image.names,
		fallback=resolution.fallback,
	)
	narrowed_by_caller = narrowed_targets(
		image.program,
		resolution.sites,
		resolution.assignments,
		narrow_by_signature=narrow_by_signature,
		narrowed_by_field=narrowed_by_field,
		names=image.names,
		fallback=resolution.fallback,
	)
	unresolved = unresolved_slots(image.program, resolution.assignments)
	measure = code_measure(image.program, resolution.falls)
	register = register_callers(image, measure, resolution.sites, artifacts)
	unrecorded = unrecorded_sites(image, resolution.sites, (*in_image_edges, *register.edges))
	graph_edges = (*artifacts.edges, *register.edges, *unrecorded)
	complete = resolved_callers(image, resolution.sites, candidates.targets_by_caller, graph_edges)
	nodes = stack_nodes(image, model)
	thread_names = frozenset(thread.name for thread in model.threads) | frozenset(
		thread.name for thread in model.system_threads
	)
	exits = recorded_exits(
		image,
		resolution,
		in_image_edges,
		artifacts.frames,
		thread_names | frozenset(frame.function for frame in nodes.frames),
	)
	expanded = (
		*expand_indirect_calls(
			graph_edges,
			candidates.targets_by_caller,
			candidates.fallback,
			narrowed_by_caller=narrowed_by_caller,
			complete=complete,
		),
		*exits,
	)
	binary = _binary_edges(image, measure, expanded, artifacts.frames)
	threads = thread_graph(
		image,
		model,
		(*in_image_edges, *exits, *binary, *register.edges),
		(*artifacts.frames, *register.frames),
	)
	code = code_measures(
		image,
		measure,
		(*expanded, *binary, *threads.edges, *nodes.edges),
		(*artifacts.frames, *threads.frames, *nodes.frames, *register.frames),
		hardware_roots | frozenset(exceptions.values()),
		unproven,
	)
	return Expansion(
		expanded=(*expanded, *binary, *code.edges, *threads.edges, *nodes.edges),
		in_image_edges=(*in_image_edges, *unrecorded, *threads.edges, *nodes.edges),
		frames=(
			*artifacts.frames,
			*threads.frames,
			*nodes.frames,
			*register.frames,
			*code.frames,
		),
		threads=thread_names,
		hardware_roots=hardware_roots,
		unproven_roots=_uncalled(
			artifacts.unproven - {edge.caller for edge in (*in_image_edges, *unrecorded)},
			(*in_image_edges, *unrecorded, *binary, *code.edges, *threads.edges, *nodes.edges),
		),
		unproven=unproven,
		exceptions=exceptions,
		priority_levels=exception_priority_levels(image.elf, exceptions),
		own_edges={
			thread: (*expanded, *binary, *code.edges, *own)
			for thread, own in own_thread_graphs(
				image,
				model,
				resolution,
				(
					*in_image_edges,
					*unrecorded,
					*exits,
					*binary,
					*_fall_edges(image, resolution.falls, (*register.edges, *code.edges)),
				),
				Targets(
					candidates=candidates,
					narrowed_by_caller=narrowed_by_caller,
					narrowed_by_field=narrowed_by_field,
					narrow_by_signature=narrow_by_signature,
					complete=complete,
				),
			).items()
		},
		indirect_sites=indirect_sites,
		program=image.program,
		rtos=model,
		resolution=resolution,
		counts=slot_counts(
			resolution.assignments, unresolved, null_slots(image.program, resolution.assignments)
		),
		unresolved=unresolved,
		image_functions=image_functions,
		membership=artifacts.membership,
		dropped=artifacts.dropped,
		phantom_libcalls=artifacts.phantom_libcalls,
		assumed_unwritten=_assumed_unwritten(image, resolution, unwritten, changed),
		assumed_only_tracked_writes=_assumed_only_tracked_writes(resolution, only_tracked, changed),
		assumed_upward_frame_writes=changed if assume_upward_frame_writes else NO_ASSUMED_CALLERS,
		handlers=_handler_names(image, model.handler_stack),
	)


class _NamedSpan(Struct):
	"""A name an assumption flag was given, and the bytes it covers."""

	name: str
	span: Span


def _named(program: Program, flag: str, names: tuple[str, ...]) -> tuple[_NamedSpan, ...]:
	return tuple(_NamedSpan(name=name, span=named_span(program, flag, name)) for name in names)


def named_span(program: Program, flag: str, name: str) -> Span:
	"""The bytes of the data object, or of its member ``OBJECT.member.path``.

	The object is the longest dotted prefix that names one, so a symbol such as GCC's
	``CSWTCH.88`` stays one name.

	Raises:
		ValueError: when no object, or more than one, has the name, or DWARF does not place the
			member, or gives it no size, or gives a structure on the path another size.
	"""
	object_name = _object_prefix(program, name)
	match tuple(obj for obj in program.objects.values() if obj.name == object_name):
		case (found,):
			return _member_span(
				program,
				flag,
				_Held(
					path=object_name,
					type_name=found.type_name,
					span=Span(start=found.address, end=Address(found.address + found.size)),
				),
				tuple(name[len(object_name) + 1 :].split(".")) if name != object_name else (),
			)
		case ():
			raise ValueError(f"{flag}: no data object is named {object_name}")
		case several:
			raise ValueError(
				f"{flag}: {len(several)} data objects are named {object_name}, at "
				f"{', '.join(hex(obj.address) for obj in several)}"
			)


def _object_prefix(program: Program, name: str) -> str:
	names = frozenset(obj.name for obj in program.objects.values())
	parts = name.split(".")
	return next(
		(
			prefix
			for count in range(len(parts), 0, -1)
			if (prefix := ".".join(parts[:count])) in names
		),
		parts[0],
	)


class _Held(Struct):
	"""A member path walked so far, and the bytes it names."""

	path: str
	type_name: str | None
	"""Its layout's key in ``Program.layouts``, when DWARF gives it one."""
	span: Span


def _member_span(program: Program, flag: str, held: _Held, members: tuple[str, ...]) -> Span:
	if not members:
		return held.span
	member, *deeper = members
	layout = program.layouts.get(held.type_name) if held.type_name is not None else None
	if layout is None:
		raise ValueError(f"{flag}: DWARF gives {held.path} no structure, so no member {member}")
	if layout.size != held.span.end - held.span.start:
		raise ValueError(
			f"{flag}: {held.path} is {held.span.end - held.span.start} bytes, but DWARF's "
			f"{held.type_name} is {layout.size}; name what holds it"
		)
	extent = layout.extents.get(member)
	if extent is None:
		raise ValueError(
			f"{flag}: DWARF places no member {member} in {held.path}'s {held.type_name}"
		)
	if extent.size is None:
		raise ValueError(f"{flag}: DWARF gives {held.path}.{member} no size; name what holds it")
	start = Address(held.span.start + extent.offset)
	return _member_span(
		program,
		flag,
		_Held(
			path=f"{held.path}.{member}",
			type_name=extent.layout,
			span=Span(start=start, end=Address(start + extent.size)),
		),
		tuple(deeper),
	)


def _upward_frame_writes(program: Program, assumed: bool) -> bool:
	match program.machine.family:
		case InstructionFamily.ARM:
			return assumed
		case InstructionFamily.X86 if assumed:
			raise ValueError(
				f"--assume-upward-frame-writes: only Arm images are supported, not {program.machine.name}"
			)
		case InstructionFamily.X86:
			return False
		case _ as unreachable:
			assert_never(unreachable)


def _assumed_callers(
	image: Image, model: RtosModel, resolution: ProgramResolution
) -> AssumedCallers:
	"""The callers whose indirect calls differ from the analysis without any assumption."""
	baseline = resolve(image.program, model)
	return AssumedCallers(
		callers=_changed_callers(image, baseline.sites, resolution.sites),
		thread_callers={
			thread: _changed_callers(image, baseline.threads[thread].sites, own.sites)
			for thread, own in resolution.threads.items()
		},
	)


def _assumed_unwritten(
	image: Image,
	resolution: ProgramResolution,
	unwritten: tuple[_NamedSpan, ...],
	changed: AssumedCallers,
) -> AssumedUnwritten:
	if not unwritten:
		return AssumedUnwritten(objects=(), contradicted=(), changed=NO_ASSUMED_CALLERS)
	return AssumedUnwritten(
		objects=tuple(named.name for named in unwritten),
		contradicted=_hit_names(
			unwritten,
			partial(_tracked_store_writes, resolution.written, image.program.pointer_size),
		),
		changed=changed,
	)


def _assumed_only_tracked_writes(
	resolution: ProgramResolution, only_tracked: tuple[_NamedSpan, ...], changed: AssumedCallers
) -> AssumedOnlyTrackedWrites:
	return AssumedOnlyTrackedWrites(
		derived_writes=_hit_names(
			only_tracked, partial(_derived_store_writes, resolution.clobbered)
		),
		changed=changed if only_tracked else NO_ASSUMED_CALLERS,
	)


def _hit_names(named: tuple[_NamedSpan, ...], hit: Callable[[Span], bool]) -> tuple[str, ...]:
	return tuple(sorted({entry.name for entry in named if hit(entry.span)}))


def _tracked_store_writes(written: frozenset[Address], pointer_size: int, span: Span) -> bool:
	return any(span.start - pointer_size < key < span.end for key in written)


def _derived_store_writes(clobbered: frozenset[Span], span: Span) -> bool:
	return any(other.overlaps(span) for other in clobbered)


def _changed_callers(
	image: Image, before: tuple[CallSite, ...], after: tuple[CallSite, ...]
) -> frozenset[str]:
	targets = {_site_place(site): site.target for site in before}
	return frozenset(
		frame_key(stack_name(image.program, image.names, site.caller_address))
		for site in after
		if targets.get(_site_place(site)) != site.target
	)


class _SitePlace(Struct):
	"""Where a call site is in the image."""

	caller_address: Address
	site_address: Address


class _ImageCall(Struct):
	"""A linked call from one named function of the image to another."""

	caller: Address
	callee: Address


def _site_place(site: CallSite) -> _SitePlace:
	return _SitePlace(caller_address=site.caller_address, site_address=site.site_address)


def _image_call(image: Image, call: LinkedCall) -> tuple[_ImageCall, ...]:
	caller = normalized(call.caller, image.program.machine) if call.caller is not None else None
	callee = normalized(call.callee, image.program.machine)
	return (
		(_ImageCall(caller=caller, callee=callee),)
		if caller is not None and caller in image.names and callee in image.names
		else ()
	)


def _uncalled(functions: frozenset[str], edges: tuple[CallEdge, ...]) -> frozenset[str]:
	called = frozenset(frame_key(edge.callee) for edge in edges)
	return frozenset(function for function in functions if frame_key(function) not in called)


def _binary_edges(
	image: Image, measure: CodeMeasure, edges: tuple[CallEdge, ...], frames: tuple[StackUsage, ...]
) -> tuple[CallEdge, ...]:
	framed = frozenset(frame_key(frame.function) for frame in frames)
	known = frozenset(
		CallPair(caller=frame_key(edge.caller), callee=frame_key(edge.callee)) for edge in edges
	)
	calls = tuple(flatmap(partial(_image_call, image), linked_calls(image.program)))
	measured = code_depths(
		measure,
		frozenset(
			call.caller for call in calls if frame_key(image.names[call.caller]) not in framed
		),
	).keys()
	return tuple(
		sorted(
			{
				CallEdge(
					caller=image.names[call.caller],
					callee=image.names[call.callee],
					kind=EdgeKind.BINARY,
				)
				for call in calls
				if call.caller not in measured
				and CallPair(
					caller=frame_key(image.names[call.caller]),
					callee=frame_key(image.names[call.callee]),
				)
				not in known
			},
			key=call_pair,
		)
	)


def _fall_edges(
	image: Image, falls: Mapping[Address, Address], edges: tuple[CallEdge, ...]
) -> tuple[CallEdge, ...]:
	pairs = frozenset(
		CallPair(caller=image.names[start], callee=image.names[into])
		for start, into in falls.items()
		if start in image.names and into in image.names
	)
	return tuple(edge for edge in edges if call_pair(edge) in pairs)


def _handler_names(image: Image, stack: HandlerStack | None) -> HandlerNames | None:
	match stack:
		case None:
			return None
		case HandlerStack():
			return HandlerNames(
				interrupts={
					interrupt.number: frame_key(
						stack_name(image.program, image.names, interrupt.handler)
					)
					for interrupt in stack.interrupts
				},
				spurious={
					interrupt.number: frame_key(
						stack_name(image.program, image.names, interrupt.handler)
					)
					for interrupt in stack.spurious
				},
				wrapper_calls=tuple(
					frame_key(stack_name(image.program, image.names, call))
					for call in stack.wrapper_calls
				),
			)
		case _ as unreachable:
			assert_never(unreachable)
