# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Which functions never return, and the calls of them that end a path."""

from __future__ import annotations

from itertools import pairwise
from typing import TYPE_CHECKING, assert_never

from capstone import arm_const
from salix import Struct, replace

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.model import Address, InstructionFamily, Machine
from dynamic_call_tree_resolution.vsa.abi import (
	ARM_CALLS,
	ARM_FATAL_TRAPS,
	arm_predicated,
	is_data,
	normalized,
)
from dynamic_call_tree_resolution.vsa.cfg.blocks import (
	Block,
	CallsNoReturn,
	EntersCode,
	FunctionGraph,
	conditional_exit,
	predecessors,
	reachable_blocks,
)
from dynamic_call_tree_resolution.vsa.cfg.jump_tables import (
	dispatches_indirectly,
)
from dynamic_call_tree_resolution.vsa.cfg.operands import (
	loaded_literal,
)
from dynamic_call_tree_resolution.vsa.cfg.transfers import (
	MemorySite,
	RegisterSite,
	block_ends,
	branch_target,
	call_target,
	indirect_operand,
	runs_on,
)

if TYPE_CHECKING:
	from collections.abc import Mapping

	from capstone import CsInsn

	from dynamic_call_tree_resolution.model import Program


def cut_calls_that_never_return(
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


class _Exits(Struct):
	calls: Mapping[Address, Address]
	"""The function each block that ends in an unconditional direct call calls, by block."""
	exits: Mapping[Address, Address | None]
	"""The function each block that can leave the function leaves into; None when it may return."""
	dispatches: bool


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
		or (isinstance(block.condition, EntersCode) and not block.condition.entered)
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
