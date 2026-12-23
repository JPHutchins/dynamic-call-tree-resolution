# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Branches with link into code that no function starts at: long jumps and local subroutines."""

from __future__ import annotations

from typing import TYPE_CHECKING, assert_never

from salix import replace

from dynamic_call_tree_resolution.model import InstructionFamily
from dynamic_call_tree_resolution.vsa.abi import arm_predicated
from dynamic_call_tree_resolution.vsa.cfg.blocks import (
	Block,
	EntersCode,
	FunctionGraph,
)
from dynamic_call_tree_resolution.vsa.cfg.link_register import one_way_branches
from dynamic_call_tree_resolution.vsa.cfg.transfers import linked_code

if TYPE_CHECKING:
	from collections.abc import Mapping
	from collections.abc import Set as AbstractSet

	from dynamic_call_tree_resolution.model import Address, Machine


def with_linked_code(
	machine: Machine, graphs: Mapping[Address, FunctionGraph], starts: AbstractSet[Address]
) -> Mapping[Address, FunctionGraph]:
	match machine.family:
		case InstructionFamily.X86:
			return graphs
		case InstructionFamily.ARM:
			return {start: _with_edges(graph, starts) for start, graph in graphs.items()}
		case _ as unreachable:
			assert_never(unreachable)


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
