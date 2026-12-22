# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Extraction of indirect call sites from machine code and per-site resolution."""

from __future__ import annotations

from collections import Counter
from functools import partial
from itertools import groupby, product
from typing import TYPE_CHECKING, assert_never

from salix import Struct, replace

from dynamic_call_tree_resolution.callgraph import EdgeKind
from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.field_narrowing import narrowed
from dynamic_call_tree_resolution.identity import stack_name
from dynamic_call_tree_resolution.model import (
	BARE_METAL,
	Address,
	Dead,
	FunctionSignature,
	Provenance,
	SlotAssignment,
	Unreached,
)
from dynamic_call_tree_resolution.points_to import (
	assignments,
	in_writable_memory,
	pointer_at,
	signatures_by_slot,
	unresolved_slots,
)
from dynamic_call_tree_resolution.stack_analysis import (
	INDIRECT_CALLEE,
	NO_CALLEE,
	ThreadTargets,
	frame_key,
)
from dynamic_call_tree_resolution.vsa import Analysis, address_taken, analyze, runtime_value
from dynamic_call_tree_resolution.vsa.analysis import ThreadSites
from dynamic_call_tree_resolution.vsa.lattice import Known, Top
from dynamic_call_tree_resolution.vsa.vectors import hardware_handlers

if TYPE_CHECKING:
	from collections.abc import Callable, Collection, Iterator, Mapping

	from dynamic_call_tree_resolution.field_narrowing import NarrowedSpan
	from dynamic_call_tree_resolution.model import CallSite, Program, RtosModel
	from dynamic_call_tree_resolution.span import Span


def extract_call_sites(program: Program) -> tuple[CallSite, ...]:
	return analyze(program).sites


class ProgramResolution(Struct):
	"""One image's call sites and the slot assignments that hold at runtime."""

	sites: tuple[CallSite, ...]
	assignments: tuple[SlotAssignment, ...]
	"""RAM initializers include the program's stores, and drop out when a store is unknown."""
	seeded: frozenset[str]
	threads: Mapping[str, ThreadSites]
	fallback: frozenset[Address]
	written: frozenset[Address] = frozenset()
	"""Where in the image a tracked store writes a word."""
	clobbered: frozenset[Span] = frozenset()
	"""The objects the escape analysis tracks that an unknown store may write anyway."""
	unplaced: frozenset[Address] = frozenset()
	"""Where each store the analysis can't place is."""
	falls: Mapping[Address, Address] = {}
	"""Where control runs past the end of a function's code, by where the function starts."""
	strays: Mapping[Address, frozenset[Address]] = {}
	"""Where a function branches or calls to that no function starts at, by where it starts."""


class CallerCandidates(Struct):
	"""The targets each caller's indirect calls expand to, by caller key."""

	targets_by_caller: Mapping[str, frozenset[str]]
	fallback: frozenset[str]
	"""What a call without candidates may reach."""


def resolve(
	program: Program,
	rtos: RtosModel = BARE_METAL,
	*,
	assumed_unwritten: tuple[Span, ...] = (),
	only_tracked_writes: tuple[Span, ...] = (),
	upward_frame_writes: bool = False,
) -> ProgramResolution:
	analysis = analyze(
		program,
		rtos,
		assumed_unwritten=assumed_unwritten,
		only_tracked_writes=only_tracked_writes,
		upward_frame_writes=upward_frame_writes,
	)
	return ProgramResolution(
		sites=_dispatched(program, rtos, analysis.sites),
		seeded=analysis.seeded,
		threads={
			thread: ThreadSites(reached=own.reached, sites=_dispatched(program, rtos, own.sites))
			for thread, own in analysis.threads.items()
		},
		fallback=_fallback(program, analysis.address_taken),
		assignments=tuple(
			runtime
			for assignment in assignments(program)
			if (runtime := _at_runtime(program, analysis, assignment)) is not None
		),
		written=frozenset(analysis.context.global_writes.values),
		clobbered=analysis.context.global_writes.clobbered,
		unplaced=analysis.unplaced,
		falls=analysis.falls,
		strays=analysis.strays,
	)


def _dispatched(
	program: Program, rtos: RtosModel, sites: tuple[CallSite, ...]
) -> tuple[CallSite, ...]:
	callers = Counter(site.caller_address for site in sites)
	targets = {
		start: dispatch.targets
		for dispatch, (start, function) in product(rtos.dispatches, program.functions.items())
		if function.name == dispatch.function and callers[start] == 1
	}
	return tuple(
		replace(site, dispatch=targets[site.caller_address])
		if site.caller_address in targets
		else site
		for site in sites
	)


def _at_runtime(
	program: Program, analysis: Analysis, assignment: SlotAssignment
) -> SlotAssignment | None:
	match assignment.provenance:
		case Provenance.ROM_CONSTANT:
			return assignment
		case Provenance.RAM_INITIALIZER:
			match runtime_value(analysis.context, assignment.slot):
				case Top():
					return None
				case Known(values=values):
					return (
						SlotAssignment(
							slot=assignment.slot,
							path=assignment.path,
							candidates=values - {Address(0)},
							provenance=assignment.provenance,
							relocated=assignment.relocated,
						)
						if all(value == 0 or value in program.functions for value in values)
						else None
					)
				case _ as unreachable:
					assert_never(unreachable)
		case _ as unreachable:
			assert_never(unreachable)


def matching_targets(program: Program, signature: FunctionSignature) -> frozenset[Address]:
	return frozenset(
		function.address
		for function in program.functions.values()
		if function.signature == signature
	)


def call_site_candidates(
	program: Program,
	site: CallSite,
	resolved_by_slot: Mapping[Address, SlotAssignment],
	narrowings: Mapping[Address, SignatureNarrowed] | None = None,
) -> frozenset[Address]:
	return frozenset(
		flatmap(target_addresses, site_targets(program, site, resolved_by_slot, narrowings))
	)


class Chased(Struct):
	"""What the image's values say a site can call."""

	targets: frozenset[Address]


class SignatureNarrowed(Struct):
	"""The functions of the site's slot's signature, as ``--narrow-by-signature`` assumes."""

	signature: FunctionSignature
	targets: frozenset[Address]


class External(Struct):
	"""A call through a slot the dynamic loader fills with an undefined symbol's address."""

	symbol: str


class Null(Struct):
	"""A call whose target can only be address 0, which no function starts at."""


class Dispatched(Struct):
	"""The entries an RTOS's dispatch loop calls, as its model enumerates them."""

	targets: frozenset[Address]


type SiteTargets = Chased | SignatureNarrowed | External | Null | Dispatched | Dead


def target_addresses(found: SiteTargets) -> frozenset[Address]:
	match found:
		case (
			Chased(targets=targets)
			| SignatureNarrowed(targets=targets)
			| Dispatched(targets=targets)
		):
			return targets
		case External() | Null() | Dead():
			return frozenset()
		case _ as unreachable:
			assert_never(unreachable)


def fallback_addresses(program: Program) -> frozenset[Address]:
	return _fallback(program, address_taken(program))


def _fallback(program: Program, taken: frozenset[Address]) -> frozenset[Address]:
	return taken - hardware_handlers(program)


def signature_narrowings(
	program: Program,
	signatures: Mapping[Address, FunctionSignature],
	fallback: frozenset[Address] | None = None,
) -> Mapping[Address, SignatureNarrowed]:
	available = fallback if fallback is not None else fallback_addresses(program)
	return {
		slot: SignatureNarrowed(
			signature=signature, targets=matching_targets(program, signature) & available
		)
		for slot, signature in signatures.items()
	}


def site_targets(
	program: Program,
	site: CallSite,
	resolved_by_slot: Mapping[Address, SlotAssignment],
	narrowings: Mapping[Address, SignatureNarrowed] | None = None,
) -> tuple[SiteTargets, ...]:
	"""What a site can call, each set with where it came from."""
	if isinstance(site.target, Dead):
		return (Dead(),)
	if site.external is not None:
		return (External(symbol=site.external),)
	if calls_nothing(program, site):
		return (Null(),)
	by_slot = narrowings if narrowings is not None else dict[Address, SignatureNarrowed]()
	chased = _chased(program, site, resolved_by_slot, by_slot)
	narrowing = by_slot.get(site.loaded_from) if site.loaded_from is not None else None
	return (
		chased
		if any(map(target_addresses, chased))
		else (Dispatched(targets=site.dispatch),)
		if site.dispatch is not None
		else (narrowing,)
		if narrowing is not None
		else ()
	)


def calls_nothing(program: Program, site: CallSite) -> bool:
	return isinstance(site.target, Dead) or (
		site.target == Known(values=frozenset({Address(0)}))
		and (site.loaded_from is None or not in_writable_memory(program, site.loaded_from))
	)


def narrowing_signature(findings: tuple[SiteTargets, ...]) -> FunctionSignature | None:
	signatures = (_signature(found) for found in findings if target_addresses(found))
	return next((signature for signature in signatures if signature is not None), None)


def _signature(found: SiteTargets) -> FunctionSignature | None:
	match found:
		case Chased() | External() | Null() | Dispatched() | Dead():
			return None
		case SignatureNarrowed(signature=signature):
			return signature
		case _ as unreachable:
			assert_never(unreachable)


def _chased(
	program: Program,
	site: CallSite,
	resolved_by_slot: Mapping[Address, SlotAssignment],
	narrowings: Mapping[Address, SignatureNarrowed],
) -> tuple[SiteTargets, ...]:
	match site.target:
		case Known(values=values):
			return tuple(
				_chase_target(program, candidate, resolved_by_slot, narrowings, frozenset())
				for candidate in sorted(values)
			)
		case Top() | Unreached() | Dead():
			return ()
		case _ as unreachable:
			assert_never(unreachable)


def _chase_target(
	program: Program,
	address: Address,
	resolved_by_slot: Mapping[Address, SlotAssignment],
	narrowings: Mapping[Address, SignatureNarrowed],
	visited: frozenset[Address],
) -> SiteTargets:
	if address in visited:
		return Chased(targets=frozenset())
	if address in program.functions:
		return Chased(targets=frozenset({address}))
	assignment = resolved_by_slot.get(address)
	if assignment is not None:
		return Chased(targets=assignment.candidates)
	target = None if in_writable_memory(program, address) else pointer_at(program, address)
	if target is None:
		return narrowings.get(address, Chased(targets=frozenset()))
	return _chase_target(program, target, resolved_by_slot, narrowings, visited | {address})


def per_caller_candidates(
	program: Program,
	sites: tuple[CallSite, ...],
	resolved: tuple[SlotAssignment, ...],
	*,
	narrow_by_signature: bool = False,
	narrowed_by_field: tuple[NarrowedSpan, ...] = (),
	names: Mapping[Address, str] | None = None,
	fallback: frozenset[Address] | None = None,
) -> CallerCandidates:
	available = fallback if fallback is not None else fallback_addresses(program)
	return CallerCandidates(
		targets_by_caller=_targets_by_caller(
			program,
			sites,
			resolved,
			narrow_by_signature=narrow_by_signature,
			narrowed_by_field=narrowed_by_field,
			names=names,
			fallback=available,
		),
		fallback=frozenset(map(partial(stack_name, program, names), available)),
	)


def _targets_by_caller(
	program: Program,
	sites: tuple[CallSite, ...],
	resolved: tuple[SlotAssignment, ...],
	*,
	narrow_by_signature: bool,
	narrowed_by_field: tuple[NarrowedSpan, ...],
	names: Mapping[Address, str] | None,
	fallback: frozenset[Address] | None,
) -> Mapping[str, frozenset[str]]:
	return {
		caller: frozenset(entry.target for entry in group)
		for caller, group in groupby(
			_caller_targets(
				program, sites, resolved, narrow_by_signature, narrowed_by_field, names, fallback
			),
			key=_caller,
		)
	}


def narrowed_targets(
	program: Program,
	sites: tuple[CallSite, ...],
	resolved: tuple[SlotAssignment, ...],
	*,
	narrow_by_signature: bool = False,
	narrowed_by_field: tuple[NarrowedSpan, ...] = (),
	names: Mapping[Address, str] | None = None,
	fallback: frozenset[Address] | None = None,
) -> Mapping[str, Mapping[str, EdgeKind]]:
	"""The targets each caller reaches only through a narrowing, with its edge, by caller key."""
	only_by_caller = {
		caller: _narrowing_only(tuple(group))
		for caller, group in groupby(
			_caller_targets(
				program, sites, resolved, narrow_by_signature, narrowed_by_field, names, fallback
			),
			key=_caller,
		)
	}
	return {caller: only for caller, only in only_by_caller.items() if only}


def _narrowing_only(entries: Collection[_CallerTarget]) -> dict[str, EdgeKind]:
	candidates = frozenset(entry.target for entry in entries if entry.kind is EdgeKind.CANDIDATE)
	return {
		entry.target: entry.kind
		for entry in entries
		if entry.kind is not EdgeKind.CANDIDATE and entry.target not in candidates
	}


class _CallerTarget(Struct, order=True):
	"""A target one of a caller's indirect calls may reach, with the edge it is reached by."""

	caller: str
	target: str
	kind: EdgeKind


class _LabeledTargets(Struct):
	"""The names a site's finding reaches, with the edge they are reached by."""

	names: frozenset[str]
	kind: EdgeKind


def _caller_targets(
	program: Program,
	sites: tuple[CallSite, ...],
	resolved: tuple[SlotAssignment, ...],
	narrow_by_signature: bool,
	narrowed_by_field: tuple[NarrowedSpan, ...],
	names: Mapping[Address, str] | None,
	fallback: frozenset[Address] | None,
) -> tuple[_CallerTarget, ...]:
	resolved_map = {assignment.slot: assignment for assignment in resolved}
	narrowings = (
		signature_narrowings(
			program, signatures_by_slot(unresolved_slots(program, resolved)), fallback
		)
		if narrow_by_signature
		else None
	)
	name = partial(stack_name, program, names)
	site_caller_targets = partial(
		_site_caller_targets, program, resolved_map, narrowings, narrowed_by_field, name
	)
	return tuple(sorted(flatmap(site_caller_targets, sites)))


def _site_caller_targets(
	program: Program,
	resolved_by_slot: Mapping[Address, SlotAssignment],
	narrowings: Mapping[Address, SignatureNarrowed] | None,
	narrowed_by_field: tuple[NarrowedSpan, ...],
	name: Callable[[Address], str],
	site: CallSite,
) -> Iterator[_CallerTarget]:
	labeled = _labeled(
		site_targets(program, site, resolved_by_slot, narrowings),
		narrowed(frozenset[Address](), narrowed_by_field, site.site_address),
		name,
		site.dispatch,
	)
	return flatmap(partial(_labeled_targets, frame_key(name(site.caller_address))), labeled)


def _labeled_targets(caller: str, labeled: _LabeledTargets) -> Iterator[_CallerTarget]:
	return (
		_CallerTarget(caller=caller, target=target, kind=labeled.kind)
		for target in labeled.names or {INDIRECT_CALLEE}
	)


def _labeled(
	findings: tuple[SiteTargets, ...],
	field: frozenset[Address],
	name: Callable[[Address], str],
	dispatch: frozenset[Address] | None,
) -> tuple[_LabeledTargets, ...]:
	every_label = (
		_LabeledTargets(names=_names(found, name), kind=_kind(found, dispatch))
		for found in findings
	)
	labeled = tuple(label for label in every_label if label.names)
	return labeled or (
		(_LabeledTargets(names=frozenset(map(name, field)), kind=EdgeKind.FIELD),)
		if field
		else (_LabeledTargets(names=frozenset[str](), kind=EdgeKind.CANDIDATE),)
	)


def _names(found: SiteTargets, name: Callable[[Address], str]) -> frozenset[str]:
	match found:
		case (
			Chased(targets=targets)
			| SignatureNarrowed(targets=targets)
			| Dispatched(targets=targets)
		):
			return frozenset(map(name, targets))
		case External(symbol=symbol):
			return frozenset({symbol})
		case Null() | Dead():
			return frozenset({NO_CALLEE})
		case _ as unreachable:
			assert_never(unreachable)


def _kind(found: SiteTargets, dispatch: frozenset[Address] | None) -> EdgeKind:
	"""A site proven to call only its dispatch's entries is as trusted as the dispatch."""
	match found:
		case Chased(targets=targets) if dispatch is not None and targets <= dispatch:
			return EdgeKind.DISPATCH
		case Chased():
			return EdgeKind.CANDIDATE
		case SignatureNarrowed():
			return EdgeKind.SIGNATURE
		case External():
			return EdgeKind.EXTERNAL
		case Null() | Dead():
			return EdgeKind.CANDIDATE
		case Dispatched():
			return EdgeKind.DISPATCH
		case _ as unreachable:
			assert_never(unreachable)


def _caller(entry: _CallerTarget) -> str:
	return entry.caller


def own_targets(
	program: Program,
	thread: ThreadSites,
	resolved: tuple[SlotAssignment, ...],
	names: Mapping[Address, str] | None = None,
	narrowed_by_field: tuple[NarrowedSpan, ...] = (),
	*,
	narrow_by_signature: bool = False,
	fallback: frozenset[Address] | None = None,
) -> ThreadTargets:
	return ThreadTargets(
		reached=frozenset(
			frame_key(stack_name(program, names, address)) for address in thread.reached
		),
		targets_by_caller=_targets_by_caller(
			program,
			thread.sites,
			resolved,
			narrow_by_signature=narrow_by_signature,
			narrowed_by_field=narrowed_by_field,
			names=names,
			fallback=fallback,
		),
		sites_by_caller=Counter(
			frame_key(stack_name(program, names, site.caller_address)) for site in thread.sites
		),
		narrowed_by_caller=narrowed_targets(
			program,
			thread.sites,
			resolved,
			narrow_by_signature=narrow_by_signature,
			narrowed_by_field=narrowed_by_field,
			names=names,
			fallback=fallback,
		),
	)
