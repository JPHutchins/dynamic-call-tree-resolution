# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Analyzing every function of an image."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial, reduce
from itertools import groupby, product
from typing import TYPE_CHECKING, assert_never, cast

from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.model import (
	BARE_METAL,
	Address,
	CallSite,
	Dead,
	InstructionFamily,
	Machine,
	Unreached,
)
from dynamic_call_tree_resolution.vsa.abi import (
	arm_predicated,
	is_data,
	normalized,
)
from dynamic_call_tree_resolution.vsa.analysis.creations import (
	functions_named,
	thread_creation,
)
from dynamic_call_tree_resolution.vsa.analysis.rounds import (
	Round,
	Rounds,
	ThreadSites,
	analysis_roots,
	final_result,
	gap_entries,
	global_fixpoint,
	thread_sites,
)
from dynamic_call_tree_resolution.vsa.analysis.seeds import (
	seed_from_thread,
)
from dynamic_call_tree_resolution.vsa.cfg import (
	FunctionGraph,
	control_flow_graphs,
	function_falls,
	function_strays,
)
from dynamic_call_tree_resolution.vsa.entry_loads import entry_loads
from dynamic_call_tree_resolution.vsa.escape import escapes
from dynamic_call_tree_resolution.vsa.fallback import address_taken, referenced_only_at, referrers
from dynamic_call_tree_resolution.vsa.interpret import every_observation
from dynamic_call_tree_resolution.vsa.lattice import Known, Top
from dynamic_call_tree_resolution.vsa.links import functions_by_start
from dynamic_call_tree_resolution.vsa.memory import Context, context_for
from dynamic_call_tree_resolution.vsa.state import NO_WRITES, join_states, top_seed

if TYPE_CHECKING:
	from collections.abc import Mapping

	from capstone import ArmCsOperand, CsInsn, CsOperand

	from dynamic_call_tree_resolution.model import (
		Program,
		RtosModel,
		ThreadRoot,
	)
	from dynamic_call_tree_resolution.span import Span
	from dynamic_call_tree_resolution.vsa.interpret import CallObservation, FunctionResult


class Analysis(Struct):
	"""One image's indirect call sites, and the memory state they were resolved against."""

	sites: tuple[CallSite, ...]
	context: Context
	"""Holds the stores of every function, as the final round saw them."""
	seeded: frozenset[str]
	"""The threads whose entry started from its record's arguments rather than unknown ones."""
	threads: Mapping[str, ThreadSites]
	address_taken: frozenset[Address]
	observations: tuple[CallObservation, ...]
	"""Every call the final pass saw reach a known function, with the arguments it passes."""
	unplaced: frozenset[Address]
	"""Where each store the final pass can't place is."""
	falls: Mapping[Address, Address]
	"""Where control runs past the end of a function's code, by where the function starts."""
	strays: Mapping[Address, frozenset[Address]]
	"""Where a function branches or calls to that no function starts at, by where it starts."""


def analyze(
	program: Program,
	rtos: RtosModel = BARE_METAL,
	*,
	assumed_unwritten: tuple[Span, ...] = (),
	only_tracked_writes: tuple[Span, ...] = (),
	upward_frame_writes: bool = False,
) -> Analysis:
	blocks_by_function = control_flow_graphs(program)
	functions = tuple(blocks_by_function.values())
	_prewarm_instructions(functions, program.machine)
	top = top_seed(program.machine)
	threads_by_entry = {
		entry: tuple(group)
		for entry, group in groupby(sorted(rtos.threads, key=_entry), key=_entry)
	}
	taken = address_taken(program)
	references = referrers(
		program,
		frozenset(threads_by_entry)
		| (
			frozenset(functions_named(program, rtos.trampoline)) & taken
			if rtos.trampoline is not None
			else frozenset[Address]()
		),
	)
	seeded_entries = referenced_only_at(
		references,
		{
			entry: frozenset(thread.entry_slot for thread in group)
			for entry, group in threads_by_entry.items()
		},
	)
	entry_seeds = {
		normalized(entry, program.machine): reduce(
			partial(join_states, lowest_tracked=upward_frame_writes),
			(seed_from_thread(thread, program) for thread in threads_by_entry[entry]),
		)
		for entry in seeded_entries
	}
	creation = thread_creation(program, rtos, taken, references)
	roots = dict.fromkeys(
		gap_entries(functions)
		| (
			analysis_roots(program, functions, taken)
			- entry_seeds.keys()
			- (frozenset({creation.trampoline}) if creation is not None else frozenset())
		),
		top,
	)
	loads = entry_loads(program, functions)
	with ThreadPoolExecutor() as executor:
		found = escapes(program, functions, executor)
		final = global_fixpoint(
			Rounds(
				program=program,
				functions=functions,
				executor=executor,
				roots=roots,
				entry_seeds=entry_seeds,
				top=top,
				creation=creation,
				assumed_unwritten=assumed_unwritten,
				only_tracked_writes=only_tracked_writes,
				upward_frame_writes=upward_frame_writes,
				escapes=found,
				entry_loads=loads,
			),
			Round(seeds={**entry_seeds, **roots}, writes=NO_WRITES),
			1,
		)
		final_context = context_for(
			program,
			final.writes,
			assumed_unwritten=assumed_unwritten,
			only_tracked_writes=only_tracked_writes,
			upward_frame_writes=upward_frame_writes,
			escapes=found,
			entry_loads=loads,
			entry_words=final.entry_words,
		)
		results = tuple(
			executor.map(partial(final_result, program, final_context, final.seeds), functions)
		)
		seeded_threads = flatmap(lambda entry: threads_by_entry[entry], seeded_entries)
		sites = tuple(flatmap(lambda result: result.sites, results))
		return Analysis(
			sites=sites,
			context=final_context,
			seeded=frozenset(thread.name for thread in seeded_threads),
			threads={
				thread.name: thread_sites(
					program, functions, final_context, executor, trampoline, thread
				)
				for trampoline, thread in product(_trampoline(program, rtos), rtos.threads)
			},
			address_taken=taken,
			observations=tuple(flatmap(every_observation, results)),
			unplaced=frozenset(flatmap(_unplaced, results)),
			falls=_falls_that_return(program.machine, blocks_by_function, sites),
			strays=function_strays(
				program.machine, blocks_by_function, functions_by_start(program).keys()
			),
		)


def _falls_that_return(
	machine: Machine, graphs: Mapping[Address, FunctionGraph], sites: tuple[CallSite, ...]
) -> dict[Address, Address]:
	"""Falls, but for those after a call through a register that only reaches what never returns."""
	stopped = tuple(site for site in sites if _never_comes_back(machine, graphs, site))
	return {
		start: address
		for start, address in function_falls(graphs).items()
		if not _stops_at(machine, start, graphs[start].blocks[-1].instructions[-1], stopped)
	}


def _stops_at(
	machine: Machine, start: Address, last: CsInsn, stopped: tuple[CallSite, ...]
) -> bool:
	return any(
		site.site_address == last.address and normalized(site.caller_address, machine) == start
		for site in stopped
	) and not arm_predicated(last)


def _never_comes_back(
	machine: Machine, graphs: Mapping[Address, FunctionGraph], site: CallSite
) -> bool:
	match site.target:
		case Known(values=values):
			reached = tuple(graphs.get(normalized(Address(value), machine)) for value in values)
			return bool(reached) and all(
				graph is not None and not graph.returns for graph in reached
			)
		case Top() | Unreached() | Dead():
			return False
		case _ as unreachable:
			assert_never(unreachable)


def _unplaced(result: FunctionResult) -> frozenset[Address]:
	return result.writes.unplaced


def _entry(thread: ThreadRoot) -> Address:
	return thread.entry


def _prewarm_instructions(functions: tuple[FunctionGraph, ...], machine: Machine) -> None:
	for graph in functions:
		for block in graph.blocks:
			for instruction in block.instructions:
				if is_data(instruction):
					continue
				for operand in instruction.operands:
					_prewarm_operand(operand, machine)


def _prewarm_operand(operand: CsOperand, machine: Machine) -> None:
	match machine.family:
		case InstructionFamily.ARM:
			_ = cast("ArmCsOperand", operand).shift
		case InstructionFamily.X86:
			_ = operand.mem
		case _ as unreachable:
			assert_never(unreachable)


def _trampoline(program: Program, rtos: RtosModel) -> tuple[Address, ...]:
	return tuple(
		normalized(function.address, program.machine)
		for function in program.functions.values()
		if function.name == rtos.trampoline
	)[:1]
