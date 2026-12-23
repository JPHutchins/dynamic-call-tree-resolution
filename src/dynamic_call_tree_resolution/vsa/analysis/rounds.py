# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""The whole-image and per-thread fixpoints."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.model import (
	Address,
	CallSite,
	Machine,
)
from dynamic_call_tree_resolution.vsa.abi import (
	normalized,
)
from dynamic_call_tree_resolution.vsa.analysis.creations import (
	Creation,
	modeled,
)
from dynamic_call_tree_resolution.vsa.analysis.seeds import (
	next_entry_words,
	next_round_seeds,
	next_writes,
	observed_entry_words,
	observed_seeds,
	seed_from_arguments,
)
from dynamic_call_tree_resolution.vsa.cfg import (
	Block,
	FunctionGraph,
	direct_transfer,
	reachable_blocks,
	returning_blocks,
)
from dynamic_call_tree_resolution.vsa.interpret import (
	FunctionResult,
	analyze_function,
	every_observation,
)
from dynamic_call_tree_resolution.vsa.lattice import Known
from dynamic_call_tree_resolution.vsa.memory import Context, accumulate_writes, context_for
from dynamic_call_tree_resolution.vsa.state import State, Writes, top_seed, writes_without_unplaced

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping
	from concurrent.futures import Executor

	from dynamic_call_tree_resolution.model import (
		Program,
		ThreadRoot,
	)
	from dynamic_call_tree_resolution.span import Span
	from dynamic_call_tree_resolution.vsa.entry_loads import EntryLoad
	from dynamic_call_tree_resolution.vsa.escape import Escapes
	from dynamic_call_tree_resolution.vsa.lattice import ValueSet


class ThreadSites(Struct):
	"""What one static thread's own execution reaches, started from its record."""

	reached: frozenset[Address]
	"""The functions the thread runs, up to its calls whose target is unknown."""
	sites: tuple[CallSite, ...]


class Round(Struct):
	"""What one round of the whole-image fixpoint starts from."""

	seeds: Mapping[Address, State]
	writes: Writes
	entry_words: Mapping[Address, ValueSet] = {}
	"""What every observed caller holds where an entry load reads, by the load's address."""


class Rounds(Struct):
	"""What every round of the whole-image fixpoint shares."""

	program: Program
	functions: tuple[FunctionGraph, ...]
	executor: Executor
	roots: Mapping[Address, State]
	entry_seeds: Mapping[Address, State]
	top: State
	creation: Creation | None
	assumed_unwritten: tuple[Span, ...]
	only_tracked_writes: tuple[Span, ...]
	upward_frame_writes: bool
	escapes: Escapes
	entry_loads: Mapping[Address, tuple[EntryLoad, ...]]


def global_fixpoint(rounds: Rounds, current: Round, round_number: int) -> Round:
	results = tuple(
		rounds.executor.map(
			partial(
				_round_analysis,
				rounds.program,
				context_for(
					rounds.program,
					current.writes,
					assumed_unwritten=rounds.assumed_unwritten,
					only_tracked_writes=rounds.only_tracked_writes,
					upward_frame_writes=rounds.upward_frame_writes,
					escapes=rounds.escapes,
					entry_loads=rounds.entry_loads,
					entry_words=current.entry_words,
				),
				current.seeds,
			),
			_reached(rounds.functions, current.seeds, rounds.program.machine),
		)
	)
	observations = modeled(
		list(flatmap(lambda result: result.observations, results)), rounds.creation
	)
	following = Round(
		seeds={
			**next_round_seeds(
				current.seeds,
				observed_seeds(
					observations,
					rounds.roots,
					rounds.entry_seeds,
					rounds.program,
					lowest_tracked=rounds.upward_frame_writes,
				),
				rounds.top,
				round_number,
			),
			**rounds.roots,
		},
		writes=next_writes(
			current.writes,
			accumulate_writes(
				current.writes, [writes_without_unplaced(result.writes) for result in results]
			),
			round_number,
		),
		entry_words=next_entry_words(
			current.entry_words,
			observed_entry_words(observations, rounds.roots, rounds.entry_seeds),
			round_number,
		),
	)
	return current if following == current else global_fixpoint(rounds, following, round_number + 1)


def _round_analysis(
	program: Program,
	context: Context,
	seeds: Mapping[Address, State],
	graph: FunctionGraph,
) -> FunctionResult:
	return analyze_function(
		context,
		graph,
		seeds.get(normalized(graph.function.address, program.machine)),
		_seeded_entries(graph, seeds),
	)


def _seeded_entries(graph: FunctionGraph, seeds: Mapping[Address, State]) -> tuple[Address, ...]:
	return tuple(entry for entry in graph.entries if entry in seeds)


def final_result(
	program: Program,
	context: Context,
	seeds: Mapping[Address, State],
	graph: FunctionGraph,
) -> FunctionResult:
	return analyze_function(
		context,
		graph,
		seeds.get(normalized(graph.function.address, program.machine), top_seed(program.machine)),
		_seeded_entries(graph, seeds),
	)


def thread_sites(
	program: Program,
	functions: tuple[FunctionGraph, ...],
	context: Context,
	executor: Executor,
	trampoline: Address,
	thread: ThreadRoot,
) -> ThreadSites:
	start = {
		trampoline: seed_from_arguments(
			{
				position: Known(values=frozenset({value}))
				for position, value in enumerate((thread.entry, *thread.arguments))
			},
			program,
		)
	}
	seeds = _thread_fixpoint(program, functions, context, executor, start, start, 1)
	reached = _reached(functions, seeds, program.machine)
	results = executor.map(partial(_round_analysis, program, context, seeds), reached)
	return ThreadSites(
		reached=frozenset(graph.function.address for graph in reached),
		sites=tuple(flatmap(lambda result: result.sites, results)),
	)


def _thread_fixpoint(
	program: Program,
	functions: tuple[FunctionGraph, ...],
	context: Context,
	executor: Executor,
	start: Mapping[Address, State],
	seeds: Mapping[Address, State],
	round_number: int,
) -> Mapping[Address, State]:
	results = executor.map(
		partial(_round_analysis, program, context, seeds),
		_reached(functions, seeds, program.machine),
	)
	observed = observed_seeds(
		list(flatmap(every_observation, results)),
		{},
		start,
		program,
		lowest_tracked=context.upward_frame_writes,
	)
	next_seeds = next_round_seeds(seeds, observed, top_seed(program.machine), round_number)
	return (
		seeds
		if next_seeds == seeds
		else _thread_fixpoint(
			program, functions, context, executor, start, next_seeds, round_number + 1
		)
	)


def analysis_roots(
	program: Program,
	functions: tuple[FunctionGraph, ...],
	taken: frozenset[Address],
) -> frozenset[Address]:
	machine = program.machine
	starts = frozenset(normalized(graph.function.address, machine) for graph in functions)
	reachable = {
		normalized(graph.function.address, machine): reachable_blocks(graph.blocks)
		for graph in functions
	}
	transferred = frozenset[Address]().union(
		*(
			_callees(graph.blocks, machine, normalized(graph.function.address, machine), starts)
			for graph in functions
		)
	)
	gap_targets = frozenset[Address]().union(
		*(
			_callees(
				(
					block
					for block in _gap_blocks(graph)
					if block.start not in reachable[normalized(graph.function.address, machine)]
					or block.start in graph.unaccounted
				),
				machine,
				normalized(graph.function.address, machine),
				starts,
			)
			for graph in functions
		)
	)
	seeded = (
		(starts - transferred)
		| gap_targets
		| gap_entries(functions)
		| frozenset(normalized(address, machine) for address in taken)
	) & starts
	callees = {
		normalized(graph.function.address, machine): _callees(
			(
				block
				for block in graph.blocks
				if block.start in reachable[normalized(graph.function.address, machine)]
			),
			machine,
			normalized(graph.function.address, machine),
			starts,
		)
		for graph in functions
	}
	return seeded | (starts - _call_closure(seeded, callees))


def gap_entries(functions: tuple[FunctionGraph, ...]) -> frozenset[Address]:
	"""Where control enters another function from code the interpreter never reaches."""
	return frozenset(flatmap(_enters, flatmap(_gap_blocks, functions)))


def _gap_blocks(graph: FunctionGraph) -> Iterator[Block]:
	reached = returning_blocks(graph.blocks)
	return (block for block in graph.blocks if block.start not in reached)


def _enters(block: Block) -> Iterator[Address]:
	return (address for address in (block.enters, block.falls_into) if address is not None)


def _callees(
	blocks: Iterable[Block], machine: Machine, own_start: Address, starts: frozenset[Address]
) -> frozenset[Address]:
	return frozenset(
		transfer.target
		for block in blocks
		if (transfer := direct_transfer(block.instructions[-1], machine, own_start, starts))
		is not None
	)


def _call_closure(
	roots: frozenset[Address], callees: Mapping[Address, frozenset[Address]]
) -> frozenset[Address]:
	seen = set(roots)
	stack = list(roots)
	while stack:
		for callee in callees.get(stack.pop(), frozenset()):
			if callee not in seen:
				seen.add(callee)
				stack.append(callee)
	return frozenset(seen)


def _reached(
	functions: tuple[FunctionGraph, ...],
	seeds: Mapping[Address, State],
	machine: Machine,
) -> tuple[FunctionGraph, ...]:
	return tuple(
		graph
		for graph in functions
		if normalized(graph.function.address, machine) in seeds or _seeded_entries(graph, seeds)
	)
