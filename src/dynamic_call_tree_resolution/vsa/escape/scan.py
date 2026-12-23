# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Which writable objects only the code that names them can reach (C's pointer provenance)."""

from __future__ import annotations

from collections import defaultdict
from functools import partial
from itertools import chain
from typing import TYPE_CHECKING, Final, assert_never

from capstone import arm_const
from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap, merged
from dynamic_call_tree_resolution.model import Address, InstructionFamily
from dynamic_call_tree_resolution.vsa.cfg import (
	CallsNoReturn,
	EntersCode,
	LeavesNoReturnInline,
	leaves,
	predecessors,
)
from dynamic_call_tree_resolution.vsa.conditions import Conditional
from dynamic_call_tree_resolution.vsa.escape.image import (
	Image,
	containing,
	data_escapes,
	escape_image,
	reached_objects,
	sections_objects,
)
from dynamic_call_tree_resolution.vsa.escape.transfer import (
	RETURNED,
	Effects,
	Scope,
	step,
)
from dynamic_call_tree_resolution.vsa.escape.values import (
	UNKNOWN,
	Registers,
	join,
	size,
	union,
	without,
)

if TYPE_CHECKING:
	from collections.abc import Callable, Iterator, Mapping
	from concurrent.futures import Executor

	from capstone import CsInsn

	from dynamic_call_tree_resolution.model import Program
	from dynamic_call_tree_resolution.span import Span
	from dynamic_call_tree_resolution.vsa.cfg import Block, FunctionGraph


class Escapes(Struct):
	"""What the code lets escape, which bounds what a store the analysis can't place may write."""

	unescaped: tuple[Span, ...]
	"""Writable objects whose address no escaped value can reach, sorted."""
	store_targets: Mapping[Address, frozenset[Span]]
	"""The unescaped objects each store, by address, may write through an address the code derived
	from them."""


NO_ESCAPES: Final = Escapes(unescaped=(), store_targets={})


class _Scan(Struct):
	escaped: frozenset[Span]
	stores: Mapping[Address, frozenset[Span]]
	literals: frozenset[int]


def escapes(
	program: Program,
	graphs: tuple[FunctionGraph, ...],
	executor: Executor | None = None,
) -> Escapes:
	match program.machine.family:
		case InstructionFamily.X86:
			return NO_ESCAPES
		case InstructionFamily.ARM:
			return _arm_escapes(escape_image(program, graphs), graphs, executor)
		case _ as unreachable:
			assert_never(unreachable)


def _arm_escapes(
	image: Image,
	graphs: tuple[FunctionGraph, ...],
	executor: Executor | None,
) -> Escapes:
	scans = (
		tuple(map(partial(_scan_graph, image), graphs))
		if executor is None
		else tuple(executor.map(partial(_scan_graph, image), graphs))
	)
	escaped = frozenset(chain.from_iterable(scan.escaped for scan in scans)) | data_escapes(
		image, frozenset(chain.from_iterable(scan.literals for scan in scans))
	)
	every_store = flatmap(lambda scanned: scanned.stores.items(), scans)
	return Escapes(
		unescaped=tuple(span for span in image.spans if span not in escaped),
		store_targets={
			site: reached - escaped for site, reached in every_store if not reached <= escaped
		},
	)


def _scan_graph(image: Image, graph: FunctionGraph) -> _Scan:
	by_start = {block.start: block for block in graph.blocks}
	scope = Scope(
		blocks=frozenset(by_start),
		returned=frozenset()
		if graph.function.signature is not None and graph.function.signature.return_type == "void"
		else RETURNED,
	)
	roots = (graph.blocks[0].start, *graph.entries)
	carriers = _carriers(graph.blocks, by_start, roots)
	in_states: dict[Address, Registers] = dict.fromkeys(roots, UNKNOWN)
	effects: list[Effects] = []
	for seed in chain(roots, (start for start in by_start if start not in roots)):
		if seed in in_states and seed not in roots:
			continue
		in_states.setdefault(seed, UNKNOWN)
		worklist = [seed]
		while worklist:
			block = by_start[worklist.pop()]
			registers = in_states[block.start]
			before_last = registers
			for instruction in _stepped(block):
				before_last = registers
				stepped = step(image, scope, instruction, registers, block.successors)
				registers = stepped.registers
				effects.append(stepped.effects)
				if block.start in graph.subroutines and leaves(instruction, block, by_start.keys()):
					effects.append(
						_escaping(without(before_last, instruction.regs_access()[1]), registers)
					)
			if (
				block.falls is not None
				or block.enters is not None
				or (isinstance(block.condition, EntersCode) and block.condition.returned)
			):
				effects.append(_escaping(before_last, registers))
			for edge in _edge_registers(block, registers):
				joined = join(
					in_states.get(edge.successor),
					edge.registers,
					carries=carriers.get(_Edge(source=block.start, destination=edge.successor)),
				)
				if size(joined.escaped):
					effects.append(Effects(escaped=joined.escaped))
				if joined.registers != in_states.get(edge.successor):
					in_states[edge.successor] = joined.registers
					worklist.append(edge.successor)
	return _scanned(image, tuple(effects))


def _escaping(before: Registers, after: Registers) -> Effects:
	return Effects(escaped=union(*before.held.values(), *after.held.values()))


def _stepped(block: Block) -> tuple[CsInsn, ...]:
	return (
		block.instructions[:-1] if isinstance(block.condition, EntersCode) else block.instructions
	)


class _EdgeRegisters(Struct):
	"""A successor, with what the registers hold on the way there."""

	successor: Address
	registers: Registers


def _edge_registers(block: Block, registers: Registers) -> Iterator[_EdgeRegisters]:
	match block.condition:
		case EntersCode(entered=entered, returned=returned, skipped=skipped):
			return chain(
				(
					_EdgeRegisters(successor, without(registers, (arm_const.ARM_REG_LR,)))
					for successor in entered
				),
				(_EdgeRegisters(successor, UNKNOWN) for successor in returned),
				(_EdgeRegisters(successor, registers) for successor in skipped),
			)
		case Conditional() | CallsNoReturn() | LeavesNoReturnInline() | None:
			return (_EdgeRegisters(successor, registers) for successor in block.successors)
		case _ as unreachable:
			assert_never(unreachable)


class _Edge(Struct):
	"""An edge of a function's control-flow graph."""

	source: Address
	destination: Address


def _carriers(
	blocks: tuple[Block, ...], by_start: Mapping[Address, Block], roots: tuple[Address, ...]
) -> Mapping[_Edge, Callable[[int], bool]]:
	"""For each edge back into a loop, which materializations the loop carries.

	Those outside the loop body, when the loop's head dominates the edge; none of a loop that
	control can enter elsewhere.
	"""
	sites = merged(map(_block_sites, blocks))
	inbound = predecessors(by_start)
	reachable = _reached(by_start, roots, None)
	return {
		edge: partial(_outside, sites, _loop_body(inbound, edge.source, edge.destination))
		if edge.source in reachable
		and edge.source not in _reached(by_start, roots, edge.destination)
		else _carries_nothing
		for edge in _back_edges(by_start)
	}


def _block_sites(block: Block) -> dict[int, Address]:
	return {instruction.address: block.start for instruction in block.instructions}


def _outside(sites: Mapping[int, Address], body: frozenset[Address], site: int) -> bool:
	return sites[site] not in body


def _carries_nothing(_: int) -> bool:
	return False


def _reached(
	by_start: Mapping[Address, Block], roots: tuple[Address, ...], avoided: Address | None
) -> frozenset[Address]:
	"""The blocks control reaches from the roots without passing through the avoided one."""
	seen: set[Address] = set()
	stack = [*roots]
	while stack:
		start = stack.pop()
		if start not in seen and start != avoided:
			seen.add(start)
			stack.extend(by_start[start].successors)
	return frozenset(seen)


def _loop_body(
	inbound: Mapping[Address, tuple[Address, ...]], source: Address, head: Address
) -> frozenset[Address]:
	"""The blocks that reach the edge's source without passing through the loop head."""
	seen: set[Address] = {head}
	stack = [source]
	while stack:
		start = stack.pop()
		if start not in seen:
			seen.add(start)
			stack.extend(inbound.get(start, ()))
	return frozenset(seen)


class _Visit(Struct):
	"""A block on the depth-first path, with the successors it has yet to follow."""

	start: Address
	successors: Iterator[Address]


def _back_edges(by_start: Mapping[Address, Block]) -> frozenset[_Edge]:
	"""The edges into a block on the depth-first path to their source, which every loop has."""
	finished: set[Address] = set()
	on_path: set[Address] = set()
	edges: set[_Edge] = set()
	for root in by_start:
		if root in finished:
			continue
		on_path.add(root)
		stack = [_Visit(root, iter(by_start[root].successors))]
		while stack:
			visit = stack[-1]
			successor = next(visit.successors, None)
			if successor is None:
				stack.pop()
				on_path.discard(visit.start)
				finished.add(visit.start)
			elif successor in on_path:
				edges.add(_Edge(source=visit.start, destination=successor))
			elif successor not in finished:
				on_path.add(successor)
				stack.append(_Visit(successor, iter(by_start[successor].successors)))
	return frozenset(edges)


def _scanned(image: Image, effects: tuple[Effects, ...]) -> _Scan:
	stores: defaultdict[Address, set[Span]] = defaultdict(set)
	for effect in effects:
		if effect.site is not None:
			stores[effect.site].update(reached_objects(image, effect.store))
	filled = flatmap(lambda effect: chain(effect.filled.exact, effect.filled.indexed), effects)
	return _Scan(
		escaped=frozenset(
			chain(
				chain.from_iterable(reached_objects(image, effect.escaped) for effect in effects),
				chain.from_iterable(
					containing(image, derived.address)
					| sections_objects(image, image.bounded, derived.address)
					| sections_objects(image, image.bounded, derived.origin)
					for derived in filled
				),
				chain.from_iterable(effect.overwritten for effect in effects),
			)
		),
		stores={site: frozenset(targets) for site, targets in stores.items() if targets},
		literals=frozenset(effect.literal for effect in effects if effect.literal is not None),
	)
