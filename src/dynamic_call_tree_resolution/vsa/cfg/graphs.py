# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Control-flow graphs of every function, cut at calls that never return."""

from __future__ import annotations

from bisect import bisect_left
from functools import partial
from itertools import chain, groupby, pairwise
from typing import TYPE_CHECKING, assert_never

from capstone import arm_const
from salix import Struct, replace

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.model import Address, InstructionFamily, Machine
from dynamic_call_tree_resolution.vsa.abi import (
	ARM_CALLS,
	ARM_FATAL_TRAPS,
	arm_predicated,
	disassemblers,
	is_data,
	normalized,
)
from dynamic_call_tree_resolution.vsa.cfg.blocks import (
	Block,
	CallsNoReturn,
	FunctionGraph,
	LeavesNoReturnInline,
	blocks_from,
	conditional_exit,
	every_instruction,
	function_graph,
	predecessors,
	reachable_blocks,
	returning_blocks,
)
from dynamic_call_tree_resolution.vsa.cfg.exits import (
	live_blocks,
	outside_target,
	unaccounted_blocks,
)
from dynamic_call_tree_resolution.vsa.cfg.jump_tables import (
	dispatches_indirectly,
)
from dynamic_call_tree_resolution.vsa.cfg.operands import (
	loaded_literal,
	named_address,
)
from dynamic_call_tree_resolution.vsa.cfg.transfers import (
	MemorySite,
	RegisterSite,
	block_ends,
	branch_target,
	call_target,
	indirect_operand,
	is_returning_trap,
	runs_on,
)
from dynamic_call_tree_resolution.vsa.links import function_extent, functions_by_start

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping, Sequence
	from collections.abc import Set as AbstractSet

	from capstone import Cs, CsInsn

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
				_cut_calls_that_never_return(
					program,
					_with_entries(
						program,
						decoders,
						{
							start: graph
							for start, graph in first_graphs.items()
							if graph is not None
						},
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
			if block.instructions[-1].id in ARM_CALLS and not arm_predicated(block.instructions[-1])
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


class _Exits(Struct):
	calls: Mapping[Address, Address]
	"""The function each block that ends in an unconditional direct call calls, by block."""
	exits: Mapping[Address, Address | None]
	"""The function each block that can leave the function leaves into; None when it may return."""
	dispatches: bool


def _cut_calls_that_never_return(
	program: Program, graphs: Mapping[Address, FunctionGraph]
) -> dict[Address, FunctionGraph]:
	exits = {start: _exits(program, graph) for start, graph in graphs.items()}
	never_returning = _never_returning(graphs, exits, program.never_returns)
	return {
		start: replace(
			graph,
			blocks=tuple(
				replace(block, condition=CallsNoReturn(), falls=None)
				if exits[start].calls.get(block.start) in never_returning
				else block
				for block in graph.blocks
			),
			returns=start not in never_returning,
		)
		for start, graph in graphs.items()
	}


def _never_returning(
	graphs: Mapping[Address, FunctionGraph],
	exits: Mapping[Address, _Exits],
	known: frozenset[Address],
) -> frozenset[Address]:
	grown = known | frozenset(
		start
		for start, graph in graphs.items()
		if start not in known and _leaves_only_into(graph.blocks, exits[start], known)
	)
	return known if grown == known else _never_returning(graphs, exits, grown)


def _leaves_only_into(
	blocks: tuple[Block, ...], exits: _Exits, never_returning: frozenset[Address]
) -> bool:
	reached = reachable_blocks(
		blocks,
		frozenset(start for start, callee in exits.calls.items() if callee in never_returning),
	)
	return not exits.dispatches and all(
		target is not None and target in never_returning
		for start, target in exits.exits.items()
		if start in reached
	)


def _exits(program: Program, graph: FunctionGraph) -> _Exits:
	machine = program.machine
	starts = frozenset(block.start for block in graph.blocks)
	by_start = {block.start: block for block in graph.blocks}
	inbound = predecessors(by_start)
	traps = _traps(graph, machine)
	return _Exits(
		calls={
			block.start: normalized(Address(callee), machine)
			for block in graph.blocks
			if (callee := call_target(block.instructions[-1], machine)) is not None
			and not _predicated(block.instructions[-1], machine)
		},
		exits={
			block.start: None
			if block.falls is not None and call_target(block.instructions[-1], machine) is None
			else _left_into(program, _straight_line(machine, block, by_start, inbound, frozenset()))
			for block in graph.blocks
			if block.start not in traps and _leaves(block, machine, starts)
		},
		dispatches=any(
			dispatches_indirectly(block.instructions[-1], machine) for block in graph.blocks
		),
	)


def _traps(graph: FunctionGraph, machine: Machine) -> frozenset[Address]:
	"""The blocks that end in a trap, when no return can hide among the function's instructions."""
	match machine.family:
		case InstructionFamily.X86:
			return frozenset()
		case InstructionFamily.ARM:
			traps = frozenset(
				block.start
				for block in graph.blocks
				if block.instructions[-1].id in ARM_FATAL_TRAPS
				and not block.successors
				and block.falls is None
			)
			return (
				traps
				if traps
				and not _may_hide_a_return(
					normalized(graph.function.address, machine),
					tuple(flatmap(lambda block: block.instructions, graph.blocks)),
					machine,
				)
				else frozenset()
			)
		case _ as unreachable:
			assert_never(unreachable)


def _may_hide_a_return(start: Address, instructions: tuple[CsInsn, ...], machine: Machine) -> bool:
	"""Whether some instruction leaves without ending its block, or some bytes are no instruction."""
	return (
		instructions[0].address != start
		or any(
			is_data(instruction)
			or (
				not block_ends(instruction, machine)
				and arm_const.ARM_REG_PC in instruction.regs_access()[1]
			)
			for instruction in instructions
		)
		or any(
			instruction.address + instruction.size != following.address
			and runs_on(instruction, machine)
			for instruction, following in pairwise(instructions)
		)
	)


def _straight_line(
	machine: Machine,
	block: Block,
	by_start: Mapping[Address, Block],
	inbound: Mapping[Address, tuple[Address, ...]],
	visited: frozenset[Address],
) -> tuple[CsInsn, ...]:
	"""The block's instructions, after those of the blocks that only run straight into it."""
	match inbound.get(block.start, ()):
		case (source,) if (
			source not in visited
			and by_start[source].successors == (block.start,)
			and call_target(by_start[source].instructions[-1], machine) is None
			and indirect_operand(by_start[source].instructions[-1], machine) is None
		):
			return (
				*_straight_line(
					machine, by_start[source], by_start, inbound, visited | {block.start}
				),
				*block.instructions,
			)
		case _:
			return block.instructions


def _predicated(instruction: CsInsn, machine: Machine) -> bool:
	match machine.family:
		case InstructionFamily.X86:
			return False
		case InstructionFamily.ARM:
			return arm_predicated(instruction)
		case _ as unreachable:
			assert_never(unreachable)


def _leaves(block: Block, machine: Machine, starts: frozenset[Address]) -> bool:
	branch = branch_target(block.instructions[-1], machine)
	return (
		not block.successors
		or block.falls is not None
		or (branch is not None and branch.conditional and Address(branch.target) not in starts)
		or (branch is None and conditional_exit(block.instructions[-1], machine, None))
	)


def _left_into(program: Program, instructions: tuple[CsInsn, ...]) -> Address | None:
	last = instructions[-1]
	machine = program.machine
	callee = call_target(last, machine)
	branch = branch_target(last, machine)
	return (
		(normalized(Address(callee), machine) if not _predicated(last, machine) else None)
		if callee is not None
		else normalized(Address(branch.target), machine)
		if branch is not None
		else _literal_jump(program, instructions)
	)


def _literal_jump(program: Program, instructions: tuple[CsInsn, ...]) -> Address | None:
	match program.machine.family, indirect_operand(instructions[-1], program.machine):
		case InstructionFamily.ARM, MemorySite():
			target = loaded_literal(program, instructions[-1])
			return None if target is None else normalized(Address(target), program.machine)
		case InstructionFamily.ARM, RegisterSite(operand=operand) if (
			instructions[-1].id not in ARM_CALLS
		):
			target = next(
				(
					loaded_literal(program, instruction)
					for instruction in reversed(instructions[:-1])
					if operand.reg in instruction.regs_access()[1]
				),
				None,
			)
			return None if target is None else normalized(Address(target), program.machine)
		case _:
			return None
