# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""A function's basic blocks."""

from __future__ import annotations

from functools import partial
from itertools import groupby
from typing import TYPE_CHECKING, assert_never

from capstone import arm_const
from salix import Struct, replace

from dynamic_call_tree_resolution.composition import flatmap, merged
from dynamic_call_tree_resolution.model import Address, InstructionFamily, Machine
from dynamic_call_tree_resolution.points_to import (
	instruction_runs,
	instruction_set_at,
)
from dynamic_call_tree_resolution.span import Span
from dynamic_call_tree_resolution.vsa.abi import (
	ARM_FATAL_TRAPS,
	X86_CALLS,
	arm_predicated,
	is_data,
)
from dynamic_call_tree_resolution.vsa.cfg.jump_tables import (
	JumpTable,
	dispatches_indirectly,
	jump_table,
)
from dynamic_call_tree_resolution.vsa.cfg.narrowing import narrowing
from dynamic_call_tree_resolution.vsa.cfg.transfers import (
	BranchTarget,
	arm_falls_through,
	block_ends,
	branch_target,
	call_target,
	indirect_operand,
	is_control_transfer,
	is_returning_trap,
	runs_on,
)
from dynamic_call_tree_resolution.vsa.conditions import Conditional, arm_branch_test

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping

	from capstone import Cs, CsInsn

	from dynamic_call_tree_resolution.model import Function, InstructionSet, Program


class Block(Struct):
	"""One basic block of a function's code."""

	start: Address
	instructions: tuple[CsInsn, ...]
	successors: tuple[Address, ...]
	condition: Conditional | EntersCode | CallsNoReturn | LeavesNoReturnInline | None
	falls: Address | None = None
	"""Where control runs past the end of the function's code."""
	falls_into: Address | None = None
	"""The function's block there, or else the first function to start after it in the section."""
	enters: Address | None = None
	"""Where the block's direct call or branch enters a function past its start."""


class EntersCode(Struct):
	"""A block-ending direct branch with link to an address where no function starts."""

	entered: tuple[Address, ...]
	"""The block it goes to, when that is one of the function's."""
	returned: tuple[Address, ...]
	"""The block that code may return to; it can have changed any register and any frame slot."""
	skipped: tuple[Address, ...]
	"""The block a condition that fails goes on to instead."""


class CallsNoReturn(Struct):
	"""A block-ending direct call to a function that never returns."""


class LeavesNoReturnInline(Struct):
	"""A block whose fall-through leaves an inlined copy of a function that never returns."""


class FunctionGraph(Struct):
	"""A function, with its code's basic blocks."""

	function: Function
	blocks: tuple[Block, ...]
	entries: tuple[Address, ...] = ()
	"""The blocks past the start that control enters from another function."""
	fallen_into: bool = False
	"""Whether control can run into the start from the code before it, whose frame it then shares."""
	returns: bool = True
	"""Whether control may come back from a call of it."""
	unaccounted: frozenset[Address] = frozenset()
	"""The blocks control may also reach by a return, a register jump or a call from the function."""
	subroutines: frozenset[Address] = frozenset()
	"""The blocks that may return to the instruction after a branch with link into them."""


def every_instruction(blocks: Iterable[Block]) -> Iterator[CsInsn]:
	return flatmap(lambda block: block.instructions, blocks)


def predecessors(by_start: Mapping[Address, Block]) -> Mapping[Address, tuple[Address, ...]]:
	"""The blocks each block is a successor of, in address order."""
	edges = flatmap(partial(_edges_from, by_start), by_start)
	return {
		start: tuple(inbound.predecessor for inbound in group)
		for start, group in groupby(sorted(edges), key=_entered)
	}


class _Inbound(Struct, order=True):
	"""An edge, by the block it enters."""

	block: Address
	predecessor: Address


def _edges_from(by_start: Mapping[Address, Block], start: Address) -> Iterator[_Inbound]:
	return (
		_Inbound(block=successor, predecessor=start) for successor in by_start[start].successors
	)


def _entered(inbound: _Inbound) -> Address:
	return inbound.block


def reachable_blocks(
	blocks: tuple[Block, ...],
	cut: frozenset[Address] = frozenset(),
	entries: tuple[Address, ...] = (),
) -> frozenset[Address]:
	return blocks_from((blocks[0].start, *entries), blocks, cut)


def blocks_from(
	roots: tuple[Address, ...], blocks: tuple[Block, ...], cut: frozenset[Address] = frozenset()
) -> frozenset[Address]:
	by_start = {block.start: block for block in blocks}
	seen = {*roots}
	stack = [*roots]
	while stack:
		start = stack.pop()
		for successor in () if start in cut else by_start[start].successors:
			if successor not in seen:
				seen.add(successor)
				stack.append(successor)
	return frozenset(seen)


def returning_blocks(
	blocks: tuple[Block, ...], entries: tuple[Address, ...] = ()
) -> frozenset[Address]:
	"""The blocks control reaches when no call that never returns goes on."""
	return reachable_blocks(blocks, stopping_blocks(blocks), entries)


def stopping_blocks(blocks: tuple[Block, ...]) -> frozenset[Address]:
	"""The blocks whose end control never gets past."""
	return frozenset(
		block.start
		for block in blocks
		if isinstance(block.condition, CallsNoReturn | LeavesNoReturnInline)
	)


def function_graph(
	program: Program,
	decoders: Mapping[InstructionSet, Cs],
	start: Address,
	function: Function,
	entries: tuple[Address, ...] = (),
) -> FunctionGraph | None:
	runs = instruction_runs(program, start, function.size)
	if not any(run.code for run in runs):
		return None
	decoded = tuple(
		_decoded(
			decoders[instruction_set_at(program, run.start)],
			program,
			run.start,
			run.code,
			Span(start=Address(start), end=Address(start + function.size)),
		)
		for run in runs
	)
	return FunctionGraph(
		function,
		_build_blocks(
			tuple(flatmap(lambda decode: decode.instructions, decoded)),
			program.machine,
			merged(decode.dispatches for decode in decoded),
			entries,
		),
		entries,
	)


class _Decoded(Struct):
	"""One run's instructions, and the jump table each indirect dispatch among them reads."""

	instructions: tuple[CsInsn, ...]
	dispatches: Mapping[int, JumpTable | None]


def _decoded(
	disassembler: Cs, program: Program, start: int, code: bytes, function: Span
) -> _Decoded:
	instructions: list[CsInsn] = []
	dispatches: dict[int, JumpTable | None] = {}
	offset = 0
	while offset < len(code):
		for instruction in disassembler.disasm(code[offset:], start + offset):
			instructions.append(instruction)
			if dispatches_indirectly(instruction, program.machine):
				table = jump_table(instructions, program, function)
				dispatches[instruction.address] = table
				if table is not None and table.skip is not None:
					offset = table.skip - start
					break
		else:
			break
	return _Decoded(tuple(instructions), dispatches)


def _build_blocks(
	instructions: tuple[CsInsn, ...],
	machine: Machine,
	dispatches: Mapping[int, JumpTable | None],
	entries: tuple[Address, ...],
) -> tuple[Block, ...]:
	by_address = {instruction.address: index for index, instruction in enumerate(instructions)}
	branched_to = frozenset(
		branch.target
		for instruction in instructions
		if (branch := branch_target(instruction, machine)) is not None
	).union(entries, _called_addresses(instructions, machine))
	entered = branched_to.union(
		*(table.targets for table in dispatches.values() if table is not None)
	)
	cases = {
		address: table.targets
		for address, table in dispatches.items()
		if table is not None
		and entered.isdisjoint(table.guarded)
		and all(target in by_address for target in table.targets)
	}
	targets = branched_to.union(*cases.values())
	blocks: list[Block] = []
	current: list[CsInsn] = []
	for index, instruction in enumerate(instructions):
		if (
			instruction.address in targets
			or indirect_operand(instruction, machine) is not None
			or call_target(instruction, machine) is not None
			or is_returning_trap(instruction, machine)
			or (
				(branch := branch_target(instruction, machine)) is not None
				and branch.target not in by_address
			)
		) and current:
			blocks.append(
				Block(
					start=Address(current[0].address),
					instructions=tuple(current),
					successors=(Address(instruction.address),),
					condition=None,
				)
			)
			current = []
		current.append(instruction)
		if block_ends(instruction, machine):
			next_address = (
				instructions[index + 1].address if index + 1 < len(instructions) else None
			)
			skippable = _is_skippable_trap(instructions, index, machine)
			blocks.append(
				Block(
					start=Address(current[0].address),
					instructions=tuple(current),
					successors=cases[instruction.address]
					if instruction.address in cases
					else ()
					if instruction.address in dispatches
					else (Address(next_address),)
					if skippable and next_address is not None
					else _block_end_successors(instruction, machine, by_address, next_address),
					condition=None
					if instruction.address in cases or instruction.address in dispatches
					else _condition(tuple(current), machine, by_address, next_address),
					falls=None
					if next_address is not None
					else Address(instruction.address + instruction.size)
					if skippable
					else _falls(instruction, machine),
				)
			)
			current = []
	if current:
		blocks.append(
			Block(
				start=Address(current[0].address),
				instructions=tuple(current),
				successors=(),
				condition=None,
				falls=_falls(current[-1], machine),
			)
		)
	every_start = tuple(block.start for block in blocks)
	return tuple(
		replace(block, successors=every_start)
		if block.instructions[-1].address in dispatches
		and block.instructions[-1].address not in cases
		else block
		for block in blocks
	)


def _called_addresses(instructions: tuple[CsInsn, ...], machine: Machine) -> frozenset[int]:
	match machine.family:
		case InstructionFamily.X86:
			return frozenset()
		case InstructionFamily.ARM:
			callees = (call_target(instruction, machine) for instruction in instructions)
			return frozenset(callee for callee in callees if callee is not None)
		case _ as unreachable:
			assert_never(unreachable)


def _is_skippable_trap(instructions: tuple[CsInsn, ...], index: int, machine: Machine) -> bool:
	"""Whether an IT block predicates the trap; capstone gives it no condition of its own."""
	match machine.family:
		case InstructionFamily.X86:
			return False
		case InstructionFamily.ARM:
			return instructions[index].id in ARM_FATAL_TRAPS and any(
				instruction.id == arm_const.ARM_INS_IT and len(instruction.mnemonic) > distance
				for distance, instruction in enumerate(
					reversed(instructions[max(index - 4, 0) : index]), start=1
				)
			)
		case _ as unreachable:
			assert_never(unreachable)


def _falls(instruction: CsInsn, machine: Machine) -> Address | None:
	return (
		Address(instruction.address + instruction.size) if runs_on(instruction, machine) else None
	)


def _block_end_successors(
	instruction: CsInsn, machine: Machine, by_address: Mapping[int, int], next_address: int | None
) -> tuple[Address, ...]:
	branch = branch_target(instruction, machine)
	if branch is not None:
		return (
			*((Address(next_address),) if branch.conditional and next_address is not None else ()),
			*((Address(branch.target),) if branch.target in by_address else ()),
		)
	fallthrough = (Address(next_address),) if next_address is not None else ()
	if is_data(instruction):
		return fallthrough
	return fallthrough if _transfer_returns(instruction, machine) else ()


def _transfer_returns(instruction: CsInsn, machine: Machine) -> bool:
	match machine.family:
		case InstructionFamily.X86:
			return instruction.mnemonic in X86_CALLS or is_returning_trap(instruction, machine)
		case InstructionFamily.ARM:
			return arm_falls_through(instruction, machine) or arm_predicated(instruction)
		case _ as unreachable:
			assert_never(unreachable)


def _condition(
	instructions: tuple[CsInsn, ...],
	machine: Machine,
	by_address: Mapping[int, int],
	next_address: int | None,
) -> Conditional | None:
	branch = branch_target(instructions[-1], machine)
	test = (
		arm_branch_test(instructions)
		if conditional_exit(instructions[-1], machine, branch)
		else None
	)
	return (
		None
		if test is None
		else Conditional(
			test=test,
			taken=(Address(branch.target),)
			if branch is not None and branch.target in by_address
			else (),
			fallthrough=(Address(next_address),) if next_address is not None else (),
			narrowing=narrowing(instructions, test),
		)
	)


def conditional_exit(instruction: CsInsn, machine: Machine, branch: BranchTarget | None) -> bool:
	match machine.family:
		case InstructionFamily.X86:
			return False
		case InstructionFamily.ARM:
			return (
				branch.conditional
				if branch is not None
				else arm_predicated(instruction)
				and is_control_transfer(instruction, machine)
				and not arm_falls_through(instruction, machine)
			)
		case _ as unreachable:
			assert_never(unreachable)
