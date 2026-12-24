# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Control-flow graphs of every function, cut at calls that never return."""

from __future__ import annotations

from bisect import bisect_left
from functools import partial
from itertools import chain, groupby
from typing import TYPE_CHECKING, assert_never

from salix import replace

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.model import Address, InstructionFamily, Machine
from dynamic_call_tree_resolution.vsa.abi import (
	ARM_CALLS,
	arm_predicated,
	disassemblers,
	normalized,
)
from dynamic_call_tree_resolution.vsa.cfg.blocks import (
	Block,
	EntersCode,
	FunctionGraph,
	LeavesNoReturnInline,
	blocks_from,
	every_instruction,
	function_graph,
	predecessors,
	returning_blocks,
)
from dynamic_call_tree_resolution.vsa.cfg.exits import (
	live_blocks,
	outside_target,
	unaccounted_blocks,
)
from dynamic_call_tree_resolution.vsa.cfg.linked_code import with_linked_code
from dynamic_call_tree_resolution.vsa.cfg.never_returns import cut_calls_that_never_return
from dynamic_call_tree_resolution.vsa.cfg.operands import (
	named_address,
)
from dynamic_call_tree_resolution.vsa.cfg.transfers import is_returning_trap
from dynamic_call_tree_resolution.vsa.links import function_extent, functions_by_start

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping, Sequence
	from collections.abc import Set as AbstractSet

	from capstone import Cs

	from dynamic_call_tree_resolution.model import Function, InstructionSet, Program
	from dynamic_call_tree_resolution.span import Span


def _function_address(function: Function) -> Address:
	return function.address


def control_flow_graphs(program: Program) -> dict[Address, FunctionGraph]:
	decoders = disassemblers(program.arm_core)
	by_start = functions_by_start(program)
	first_graphs = {
		start: _first_graph(
			program, decoders, start, _with_extent(program, by_start, start, functions)
		)
		for start, functions in groupby(
			sorted(program.functions.values(), key=_function_address),
			key=partial(_code_start, program.machine),
		)
	}
	return _keep_reached_falls(
		program,
		_with_unaccounted(
			program,
			_cut_noreturn_inline_exits(
				program,
				cut_calls_that_never_return(
					program,
					with_linked_code(
						program.machine,
						_with_entries(
							program,
							decoders,
							{
								start: graph
								for start, graph in first_graphs.items()
								if graph is not None
							},
						),
						by_start.keys(),
					),
				),
			),
		),
	)


def _with_extent(
	program: Program,
	by_start: Mapping[Address, Function],
	start: Address,
	functions: Iterable[Function],
) -> Iterable[Function]:
	return (
		functions
		if by_start[start].size
		else (replace(by_start[start], size=function_extent(program, by_start, start)),)
	)


def _code_start(machine: Machine, function: Function) -> Address:
	return normalized(function.address, machine)


def _first_graph(
	program: Program,
	decoders: Mapping[InstructionSet, Cs],
	start: Address,
	functions: Iterable[Function],
) -> FunctionGraph | None:
	return next(
		filter(
			None, (function_graph(program, decoders, start, function) for function in functions)
		),
		None,
	)


def _with_entries(
	program: Program,
	decoders: Mapping[InstructionSet, Cs],
	graphs: Mapping[Address, FunctionGraph],
) -> Mapping[Address, FunctionGraph]:
	match program.machine.family:
		case InstructionFamily.X86:
			return graphs
		case InstructionFamily.ARM:
			entered = frozenset(
				flatmap(
					partial(_entered_addresses, program.machine, graphs.keys()), graphs.values()
				)
			)
			return _split_at(program, decoders, graphs, entered) if entered else graphs
		case _ as unreachable:
			assert_never(unreachable)


def _entered_addresses(
	machine: Machine, starts: AbstractSet[Address], graph: FunctionGraph
) -> Iterator[Address]:
	own = frozenset(block.start for block in graph.blocks)
	return (
		target
		for target in (
			*(
				outside_target(block.instructions[-1], machine, own, graph)
				for block in graph.blocks
			),
			graph.blocks[-1].falls,
		)
		if target is not None and target not in starts
	)


def _split_at(
	program: Program,
	decoders: Mapping[InstructionSet, Cs],
	graphs: Mapping[Address, FunctionGraph],
	entered: frozenset[Address],
) -> Mapping[Address, FunctionGraph]:
	inside = {start: _instructions_at(entered, graph) for start, graph in graphs.items()}
	entries = {start: addresses for start, addresses in inside.items() if addresses}
	found = frozenset(chain.from_iterable(entries.values()))
	return {
		start: _entering(
			program.machine,
			found,
			function_graph(program, decoders, start, graph.function, entries[start]) or graph
			if start in entries
			else graph,
		)
		for start, graph in graphs.items()
	}


def _instructions_at(addresses: frozenset[Address], graph: FunctionGraph) -> tuple[Address, ...]:
	return tuple(
		Address(instruction.address)
		for instruction in every_instruction(graph.blocks)
		if instruction.address in addresses
	)


def _entering(machine: Machine, entries: frozenset[Address], graph: FunctionGraph) -> FunctionGraph:
	own = frozenset(block.start for block in graph.blocks)
	targets = tuple(
		outside_target(block.instructions[-1], machine, own, graph) for block in graph.blocks
	)
	return replace(
		graph,
		blocks=tuple(
			replace(block, enters=target) if target in entries else block
			for block, target in zip(graph.blocks, targets, strict=True)
		),
	)


def _keep_reached_falls(
	program: Program, graphs: Mapping[Address, FunctionGraph]
) -> dict[Address, FunctionGraph]:
	starts = sorted(graphs)
	entries = frozenset(flatmap(_entries, graphs.values()))
	kept = {
		start: _keep_reached_fall(program, starts, entries, graph)
		for start, graph in graphs.items()
	}
	fallen_into = frozenset(graph.blocks[-1].falls_into for graph in kept.values())
	return {
		start: replace(graph, fallen_into=True) if start in fallen_into else graph
		for start, graph in kept.items()
	}


def _keep_reached_fall(
	program: Program,
	starts: Sequence[Address],
	entries: frozenset[Address],
	graph: FunctionGraph,
) -> FunctionGraph:
	last = graph.blocks[-1]
	return (
		graph
		if last.falls is None
		else _with_last(
			graph,
			replace(
				last,
				falls_into=last.falls
				if last.falls in entries
				else _first_start_from(program, starts, last.falls),
			),
		)
		if _runs_past_its_end(program, graph, last.falls)
		else _with_last(graph, replace(last, falls=None))
	)


def _entries(graph: FunctionGraph) -> tuple[Address, ...]:
	return graph.entries


def _first_start_from(
	program: Program, starts: Sequence[Address], falls: Address
) -> Address | None:
	following = next(iter(starts[bisect_left(starts, falls) :]), None)
	return (
		following
		if following is not None
		and (
			following == falls
			or any(
				base <= falls and following < base + len(section.data)
				for base, section in program.sections.items()
			)
		)
		else None
	)


def _with_last(graph: FunctionGraph, last: Block) -> FunctionGraph:
	return replace(graph, blocks=(*graph.blocks[:-1], last))


def _runs_past_its_end(program: Program, graph: FunctionGraph, falls: Address) -> bool:
	last = graph.blocks[-1]
	return last.start in live_blocks(graph) and not (
		normalized(graph.function.address, program.machine) in program.never_returns
		and _stops_at_its_pool(program, graph, last, falls)
	)


def _stops_at_its_pool(program: Program, graph: FunctionGraph, last: Block, falls: Address) -> bool:
	reached = returning_blocks(graph.blocks, graph.entries)
	return (
		_covers(program.data_in_code, falls)
		and any(
			named_address(program, instruction) == falls
			for instruction in every_instruction(
				block for block in graph.blocks if block.start in reached
			)
		)
		and not _comes_back_from_a_trap(program.machine, graph, last)
	)


def _comes_back_from_a_trap(machine: Machine, graph: FunctionGraph, last: Block) -> bool:
	"""Whether some path from a trap that can return to the block's end makes no call."""
	inbound = predecessors({block.start: block for block in graph.blocks})
	leading = blocks_from(
		(last.start,),
		tuple(replace(block, successors=inbound.get(block.start, ())) for block in graph.blocks),
		frozenset(
			block.start
			for block in graph.blocks
			if block.instructions[-1].id in ARM_CALLS
			and not isinstance(block.condition, EntersCode)
			and not arm_predicated(block.instructions[-1])
		),
	)
	return any(
		is_returning_trap(block.instructions[-1], machine)
		for block in graph.blocks
		if block.start in leading
	)


def _with_unaccounted(
	program: Program, graphs: Mapping[Address, FunctionGraph]
) -> Mapping[Address, FunctionGraph]:
	match program.machine.family:
		case InstructionFamily.X86:
			return graphs
		case InstructionFamily.ARM:
			return {
				start: replace(graph, unaccounted=unaccounted_blocks(program, graph))
				for start, graph in graphs.items()
			}
		case _ as unreachable:
			assert_never(unreachable)


def _cut_noreturn_inline_exits(
	program: Program, graphs: Mapping[Address, FunctionGraph]
) -> Mapping[Address, FunctionGraph]:
	if not program.noreturn_inlines:
		return graphs
	return {
		start: replace(
			graph,
			blocks=tuple(
				replace(block, condition=LeavesNoReturnInline(), falls=None)
				if _leaves_noreturn_inline(program.noreturn_inlines, block)
				and _ends_with_its_inline(program, graph, block)
				else block
				for block in graph.blocks
			),
		)
		for start, graph in graphs.items()
	}


def _ends_with_its_inline(program: Program, graph: FunctionGraph, block: Block) -> bool:
	match program.machine.family:
		case InstructionFamily.X86:
			return True
		case InstructionFamily.ARM:
			return (
				not _comes_back_from_a_trap(program.machine, graph, block)
				if block.falls is None
				else _stops_at_its_pool(program, graph, block, block.falls)
			)
		case _ as unreachable:
			assert_never(unreachable)


def _leaves_noreturn_inline(inlines: tuple[tuple[Span, ...], ...], block: Block) -> bool:
	last = block.instructions[-1]
	following = Address(last.address + last.size)
	return (
		block.condition is None
		and (block.successors or (block.falls,)) == (following,)
		and any(
			_covers(spans, Address(last.address)) and following >= max(span.end for span in spans)
			for spans in inlines
		)
	)


def _covers(spans: tuple[Span, ...], address: Address) -> bool:
	return any(span.start <= address < span.end for span in spans)
