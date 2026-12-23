# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Branches with link into code that no function starts at: long jumps and local subroutines."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, assert_never

from salix import replace

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.model import InstructionFamily
from dynamic_call_tree_resolution.vsa.abi import arm_predicated
from dynamic_call_tree_resolution.vsa.cfg.blocks import (
	Block,
	CallsNoReturn,
	EntersCode,
	FunctionGraph,
	LeavesNoReturnInline,
	blocks_from,
)
from dynamic_call_tree_resolution.vsa.cfg.link_register import one_way_branches
from dynamic_call_tree_resolution.vsa.cfg.transfers import linked_code
from dynamic_call_tree_resolution.vsa.conditions import Conditional

if TYPE_CHECKING:
	from collections.abc import Iterator, Mapping
	from collections.abc import Set as AbstractSet

	from dynamic_call_tree_resolution.model import Address, Machine


def with_linked_code(
	machine: Machine, graphs: Mapping[Address, FunctionGraph], starts: AbstractSet[Address]
) -> Mapping[Address, FunctionGraph]:
	match machine.family:
		case InstructionFamily.X86:
			return graphs
		case InstructionFamily.ARM:
			return _with_subroutines(
				{start: _with_edges(graph, starts) for start, graph in graphs.items()},
				starts,
			)
		case _ as unreachable:
			assert_never(unreachable)


def _with_subroutines(
	graphs: Mapping[Address, FunctionGraph], starts: AbstractSet[Address]
) -> Mapping[Address, FunctionGraph]:
	entered = frozenset(
		flatmap(_returning_code, flatmap(lambda graph: graph.blocks, graphs.values()))
	)
	entries = _subroutine_entries(graphs, starts, entered)
	return {
		start: replace(graph, subroutines=_reached_from(entries, graph))
		for start, graph in graphs.items()
	}


def _returning_code(block: Block) -> tuple[Address, ...]:
	"""Where the block's branch with link goes, when control may come back from there."""
	match block.condition:
		case EntersCode(entered=entered, returned=returned) if returned or block.falls is not None:
			return entered or ((block.enters,) if block.enters is not None else ())
		case EntersCode() | Conditional() | CallsNoReturn() | LeavesNoReturnInline() | None:
			return ()
		case _ as unreachable:
			assert_never(unreachable)


def _subroutine_entries(
	graphs: Mapping[Address, FunctionGraph],
	starts: AbstractSet[Address],
	entered: frozenset[Address],
) -> frozenset[Address]:
	"""The entered code, and the middles of other functions it goes on to without a call."""
	grown = entered | frozenset(
		address
		for address in flatmap(partial(_goes_on_to, entered), graphs.values())
		if address not in starts
	)
	return entered if grown == entered else _subroutine_entries(graphs, starts, grown)


def _goes_on_to(entered: frozenset[Address], graph: FunctionGraph) -> Iterator[Address]:
	reached = _reached_from(entered, graph)
	return flatmap(
		_ways_out_of_the_function, (block for block in graph.blocks if block.start in reached)
	)


def _ways_out_of_the_function(block: Block) -> Iterator[Address]:
	return (address for address in (block.enters, block.falls) if address is not None)


def _reached_from(entered: frozenset[Address], graph: FunctionGraph) -> frozenset[Address]:
	return blocks_from(
		tuple(block.start for block in graph.blocks if block.start in entered), graph.blocks
	)


def _with_edges(graph: FunctionGraph, starts: AbstractSet[Address]) -> FunctionGraph:
	linked = {block.start: linked_code(block.instructions[-1], starts) for block in graph.blocks}
	targets = {start: target for start, target in linked.items() if target is not None}
	one_way = one_way_branches(graph, targets)
	own = linked.keys()
	return (
		replace(
			graph,
			blocks=tuple(
				_entering(block, targets[block.start], own, block.start not in one_way)
				if block.start in targets
				else block
				for block in graph.blocks
			),
		)
		if targets
		else graph
	)


def _entering(block: Block, target: Address, own: AbstractSet[Address], comes_back: bool) -> Block:
	entered = (target,) if target in own else ()
	skippable = arm_predicated(block.instructions[-1])
	return replace(
		block,
		successors=(
			*block.successors,
			*(start for start in entered if start not in block.successors),
		)
		if comes_back or skippable
		else entered,
		condition=EntersCode(
			entered=entered,
			returned=block.successors if comes_back else (),
			skipped=block.successors if skippable else (),
		),
		falls=block.falls if comes_back or skippable else None,
	)
