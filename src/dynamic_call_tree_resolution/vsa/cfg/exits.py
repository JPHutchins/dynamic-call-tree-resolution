# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Where control leaves a function other than by returning or by calling another's start."""

from __future__ import annotations

from bisect import bisect_right
from functools import partial
from typing import TYPE_CHECKING, assert_never

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.model import Address, InstructionFamily, Machine
from dynamic_call_tree_resolution.vsa.abi import normalized
from dynamic_call_tree_resolution.vsa.cfg.blocks import (
	FunctionGraph,
	blocks_from,
	every_instruction,
	reachable_blocks,
	returning_blocks,
	stopping_blocks,
)
from dynamic_call_tree_resolution.vsa.cfg.operands import (
	is_no_op,
	loaded_literal,
	named_address,
)
from dynamic_call_tree_resolution.vsa.cfg.transfers import branch_target, call_target

if TYPE_CHECKING:
	from collections.abc import Iterator, Mapping
	from collections.abc import Set as AbstractSet

	from capstone import CsInsn

	from dynamic_call_tree_resolution.model import Program
	from dynamic_call_tree_resolution.vsa.cfg.blocks import Block


def function_falls(graphs: Mapping[Address, FunctionGraph]) -> dict[Address, Address]:
	"""Where control runs past the end of each function that lets it."""
	falls = {start: graph.blocks[-1].falls for start, graph in graphs.items()}
	return {start: address for start, address in falls.items() if address is not None}


def function_strays(
	machine: Machine, graphs: Mapping[Address, FunctionGraph], starts: AbstractSet[Address]
) -> dict[Address, frozenset[Address]]:
	"""Where each function branches or calls to that is neither its own code nor a function's start."""
	match machine.family:
		case InstructionFamily.X86:
			return {}
		case InstructionFamily.ARM:
			strays = {start: _strays(machine, starts, graph) for start, graph in graphs.items()}
			return {start: addresses for start, addresses in strays.items() if addresses}
		case _ as unreachable:
			assert_never(unreachable)


def _strays(
	machine: Machine, starts: AbstractSet[Address], graph: FunctionGraph
) -> frozenset[Address]:
	own = frozenset(block.start for block in graph.blocks)
	targets = {
		block.start: outside_target(block.instructions[-1], machine, own, graph)
		for block in graph.blocks
	}
	outside = {
		start: target
		for start, target in targets.items()
		if target is not None and target not in starts
	}
	return (
		frozenset(outside[start] for start in outside.keys() & live_blocks(graph))
		if outside
		else frozenset()
	)


def live_blocks(graph: FunctionGraph) -> frozenset[Address]:
	"""The blocks control may reach, all but dead ones and padding."""
	return returning_blocks(graph.blocks, graph.entries) | graph.unaccounted


def unaccounted_blocks(program: Program, graph: FunctionGraph) -> frozenset[Address]:
	entered = frozenset((graph.blocks[0].start, *graph.entries))
	called = frozenset(_called_blocks(program.machine, graph)) - entered
	accounted = reachable_blocks(graph.blocks, entries=(*graph.entries, *called))
	last = graph.blocks[-1]
	padding = frozenset((last.start,) if all(map(is_no_op, last.instructions)) else ())
	return blocks_from(
		(
			*called,
			*(frozenset(block.start for block in graph.blocks) - accounted - padding),
			*(_named_blocks(program, graph) - entered),
		),
		graph.blocks,
		stopping_blocks(graph.blocks),
	)


def _named_blocks(program: Program, graph: FunctionGraph) -> frozenset[Address]:
	"""The blocks some instruction of the function names an address in, so a return may reach them."""
	named = frozenset(
		address
		for address in flatmap(partial(_named, program), every_instruction(graph.blocks))
		if address is not None
	)
	starts = tuple(block.start for block in graph.blocks)
	return frozenset(
		start
		for start in map(partial(_block_holding, graph.blocks, starts), named)
		if start is not None
	)


def _block_holding(
	blocks: tuple[Block, ...], starts: tuple[Address, ...], address: int
) -> Address | None:
	block = blocks[max(bisect_right(starts, address) - 1, 0)]
	return (
		block.start
		if any(
			instruction.address <= address < instruction.address + instruction.size
			for instruction in block.instructions
		)
		else None
	)


def _named(program: Program, instruction: CsInsn) -> tuple[int | None, int | None]:
	return named_address(program, instruction), loaded_literal(program, instruction)


def outside_target(
	instruction: CsInsn, machine: Machine, own: AbstractSet[Address], graph: FunctionGraph
) -> Address | None:
	target = _transfer_target(instruction, machine)
	return None if target is None or target in own or _holds_code_at(graph, target) else target


def _transfer_target(instruction: CsInsn, machine: Machine) -> Address | None:
	callee = call_target(instruction, machine)
	branch = branch_target(instruction, machine)
	return (
		normalized(Address(callee), machine)
		if callee is not None
		else normalized(Address(branch.target), machine)
		if branch is not None
		else None
	)


def _holds_code_at(graph: FunctionGraph, address: Address) -> bool:
	return any(block.start <= address <= block.instructions[-1].address for block in graph.blocks)


def _called_blocks(machine: Machine, graph: FunctionGraph) -> Iterator[Address]:
	"""The function's blocks that its own direct calls go to."""
	callees = (call_target(block.instructions[-1], machine) for block in graph.blocks)
	called = frozenset(
		normalized(Address(callee), machine) for callee in callees if callee is not None
	)
	return (
		block.start
		for block in graph.blocks
		if any(block.start <= callee <= block.instructions[-1].address for callee in called)
	)
