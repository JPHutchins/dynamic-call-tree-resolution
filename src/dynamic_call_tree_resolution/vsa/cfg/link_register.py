# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Whether code that a branch with link enters may return to the instruction after the branch.

It takes for granted that a function's saved return address is only overwritten by a store that
names its slot by the stack pointer.
"""

from __future__ import annotations

from functools import reduce
from itertools import accumulate, chain
from typing import TYPE_CHECKING, Final

from capstone import arm_const
from salix import Struct

from dynamic_call_tree_resolution.model import Machine
from dynamic_call_tree_resolution.vsa.abi import (
	ARM_CALLS,
	ARM_MULTIPLE_STORES,
	ARM_REGISTER_BYTES,
	ARM_STORE_WIDTHS,
	ARM_UNTRACKED_STORES,
	arm_predicated,
	arm_pushes,
	is_data,
)
from dynamic_call_tree_resolution.vsa.cfg.blocks import blocks_from
from dynamic_call_tree_resolution.vsa.cfg.jump_tables import dispatches_indirectly
from dynamic_call_tree_resolution.vsa.cfg.transfers import branch_target, is_returning_trap

if TYPE_CHECKING:
	from collections.abc import Iterator, Mapping
	from collections.abc import Set as AbstractSet

	from capstone import CsInsn, CsOperand

	from dynamic_call_tree_resolution.model import Address
	from dynamic_call_tree_resolution.vsa.cfg.blocks import Block, FunctionGraph


_LISTED_STORES: Final = ARM_MULTIPLE_STORES | ARM_UNTRACKED_STORES
_READ_AND_WRITE: Final = (arm_const.ARM_INS_SWP, arm_const.ARM_INS_SWPB)
_SYSTEM_WRITES: Final = (arm_const.ARM_INS_MSR, arm_const.ARM_INS_CPS)
_IMPLICIT_STACK_POINTER: Final = (
	arm_const.ARM_INS_PUSH,
	arm_const.ARM_INS_VPUSH,
	arm_const.ARM_INS_POP,
	arm_const.ARM_INS_VPOP,
)
_WIDEST_STORE: Final = 32


def one_way_branches(
	graph: FunctionGraph, targets: Mapping[Address, Address]
) -> frozenset[Address]:
	"""The blocks that end in a branch with link from whose target nothing returns."""
	own = frozenset(block.start for block in graph.blocks)
	return (
		_one_way(
			graph,
			targets,
			frozenset(
				block.start
				for block in graph.blocks
				if any(map(_overwrites_link, block.instructions))
			),
			frozenset(start for start, target in targets.items() if target in own),
		)
		if targets
		else frozenset()
	)


def leaves(instruction: CsInsn, block: Block, own: AbstractSet[Address]) -> bool:
	"""Whether the block's instruction may go to code outside the function, other than by a call."""
	return _jumps_away(instruction) or _branches_out(instruction, block, own)


def _one_way(
	graph: FunctionGraph,
	targets: Mapping[Address, Address],
	overwriting: frozenset[Address],
	assumed: frozenset[Address],
) -> frozenset[Address]:
	"""Drops branches from the assumed ones until the rest follow from each other.

	Up to the first return, everything that depends on there being none holds, so there is no first.
	"""
	positions = _positions(graph, targets, assumed)
	own = frozenset(block.start for block in graph.blocks)
	using = frozenset(
		block.start
		for block in graph.blocks
		if _uses_link(block, own, positions.get(block.start, _Unknown()))
	)
	left = frozenset(
		start
		for start in assumed
		if using.isdisjoint(blocks_from((targets[start],), graph.blocks, overwriting))
	)
	return assumed if left == assumed else _one_way(graph, targets, overwriting, left)


class _Frame(Struct):
	"""Offsets from the stack pointer at the function's start."""

	stack_pointer: int
	saved: int | None
	"""The slot with the function's return address."""
	in_link: bool
	"""Whether the link register still has the function's return address."""


class _Unknown(Struct):
	"""No offsets are known."""


type _Position = _Frame | _Unknown


class _Edge(Struct):
	successor: Address
	position: _Position


def _positions(
	graph: FunctionGraph, targets: Mapping[Address, Address], one_way: frozenset[Address]
) -> Mapping[Address, _Position]:
	by_start = {block.start: block for block in graph.blocks}
	positions: dict[Address, _Position] = {
		graph.blocks[0].start: _Frame(stack_pointer=0, saved=None, in_link=True),
		**dict.fromkeys(graph.entries, _Unknown()),
	}
	worklist = [*positions]
	while worklist:
		block = by_start[worklist.pop()]
		for edge in _edges(block, by_start.keys(), targets, one_way, positions[block.start]):
			joined = (
				_joined(positions[edge.successor], edge.position)
				if edge.successor in positions
				else edge.position
			)
			if edge.successor not in positions or joined != positions[edge.successor]:
				positions[edge.successor] = joined
				worklist.append(edge.successor)
	return positions


def _edges(
	block: Block,
	own: AbstractSet[Address],
	targets: Mapping[Address, Address],
	one_way: frozenset[Address],
	position: _Position,
) -> Iterator[_Edge]:
	after = reduce(_step, block.instructions, position)
	return chain(
		(_Edge(targets[block.start], after),) if targets.get(block.start) in own else (),
		(
			_Edge(
				successor,
				after if block.start in one_way or block.start not in targets else _Unknown(),
			)
			for successor in block.successors
			if block.start not in one_way or arm_predicated(block.instructions[-1])
		),
	)


def _joined(one: _Position, other: _Position) -> _Position:
	return (
		_Unknown()
		if isinstance(one, _Unknown)
		or isinstance(other, _Unknown)
		or one.stack_pointer != other.stack_pointer
		else _Frame(
			stack_pointer=one.stack_pointer,
			saved=one.saved if one.saved == other.saved else None,
			in_link=one.in_link and other.in_link,
		)
	)


def _step(position: _Position, instruction: CsInsn) -> _Position:
	change = _stack_change(instruction)
	return (
		_Unknown()
		if isinstance(position, _Unknown) or change is None
		else _Frame(
			stack_pointer=position.stack_pointer + change,
			saved=_saved(position, instruction, change),
			in_link=position.in_link and not _writes_link(instruction),
		)
	)


def _saved(frame: _Frame, instruction: CsInsn, change: int) -> int | None:
	return (
		frame.stack_pointer - 4
		if frame.in_link and _pushes_link(instruction, change)
		else None
		if frame.saved is None
		or _overwrites(instruction, change, frame.saved - frame.stack_pointer)
		else frame.saved
	)


def _pushes_link(instruction: CsInsn, change: int) -> bool:
	return _reads_link(instruction) and (
		arm_pushes(instruction)
		or (instruction.id == arm_const.ARM_INS_STR and instruction.writeback and change == -4)
	)


def _overwrites(instruction: CsInsn, change: int, offset: int) -> bool:
	"""Whether the instruction may store over the word at the offset from the stack pointer."""
	if arm_pushes(instruction):
		return change <= offset < 0
	if instruction.id in _LISTED_STORES:
		return instruction.operands[0].reg == arm_const.ARM_REG_SP
	return not _loads(instruction) and any(
		operand.mem.index != 0
		or operand.mem.disp - 4
		< offset
		< operand.mem.disp + ARM_STORE_WIDTHS.get(instruction.id, _WIDEST_STORE)
		for operand in instruction.operands
		if operand.type == arm_const.ARM_OP_MEM and operand.mem.base == arm_const.ARM_REG_SP
	)


def _loads(instruction: CsInsn) -> bool:
	"""Whether a memory operand can only be what the instruction loads from."""
	return instruction.id not in _READ_AND_WRITE and (
		instruction.id not in ARM_STORE_WIDTHS
		and any(written != arm_const.ARM_REG_SP for written in instruction.regs_access()[1])
	)


def _stack_change(instruction: CsInsn) -> int | None:
	"""What is added to the stack pointer, unless the instruction may give it another value."""
	if is_data(instruction) or instruction.id in _SYSTEM_WRITES:
		return None
	if not _moves_stack_pointer(instruction):
		return 0
	if arm_predicated(instruction):
		return 0 if arm_const.ARM_REG_PC in instruction.regs_access()[1] else None
	if arm_pushes(instruction):
		return None if _lists_pointer(instruction) else -_listed_bytes(instruction)
	match instruction.id:
		case arm_const.ARM_INS_POP | arm_const.ARM_INS_VPOP:
			return _listed_bytes(instruction)
		case arm_const.ARM_INS_LDM if instruction.operands[0].reg == arm_const.ARM_REG_SP:
			return _listed_bytes(instruction)
		case arm_const.ARM_INS_ADD:
			return _moved(instruction)
		case arm_const.ARM_INS_SUB:
			moved = _moved(instruction)
			return None if moved is None else -moved
		case arm_const.ARM_INS_STR | arm_const.ARM_INS_STRD | arm_const.ARM_INS_LDR:
			return _written_back(instruction)
		case _:
			return None


def _moves_stack_pointer(instruction: CsInsn) -> bool:
	"""Capstone leaves the pointer out of what some pushes and pops write."""
	return (
		arm_pushes(instruction)
		or instruction.id == arm_const.ARM_INS_VPOP
		or arm_const.ARM_REG_SP in instruction.regs_access()[1]
		or (
			instruction.writeback
			and any(
				arm_const.ARM_REG_SP in (operand.reg, operand.mem.base)
				for operand in instruction.operands
				if operand.type in (arm_const.ARM_OP_REG, arm_const.ARM_OP_MEM)
			)
		)
	)


def _lists_pointer(instruction: CsInsn) -> bool:
	"""Whether the list has the stack pointer or the program counter, which move the others."""
	return any(
		listed.reg in (arm_const.ARM_REG_SP, arm_const.ARM_REG_PC)
		for listed in _listed(instruction)
	)


def _written_back(instruction: CsInsn) -> int | None:
	accessed = instruction.operands[-1]
	return (
		accessed.mem.disp
		if instruction.writeback
		and not instruction.post_index
		and accessed.type == arm_const.ARM_OP_MEM
		and accessed.mem.base == arm_const.ARM_REG_SP
		and accessed.mem.index == 0
		else None
	)


def _moved(instruction: CsInsn) -> int | None:
	*registers, amount = instruction.operands
	return (
		amount.imm
		if amount.type == arm_const.ARM_OP_IMM
		and all(register.reg == arm_const.ARM_REG_SP for register in registers)
		else None
	)


def _listed_bytes(instruction: CsInsn) -> int:
	return sum(
		ARM_REGISTER_BYTES.get(instruction.reg_name(listed.reg)[0], 4)
		for listed in _listed(instruction)
	)


def _listed(instruction: CsInsn) -> list[CsOperand]:
	"""The registers a push or a pop names, without the stack pointer that it goes through."""
	return (
		instruction.operands
		if instruction.id in _IMPLICIT_STACK_POINTER
		else instruction.operands[1:]
	)


def _uses_link(block: Block, own: AbstractSet[Address], position: _Position) -> bool:
	overwritten = next(
		(
			index
			for index, instruction in enumerate(block.instructions)
			if _overwrites_link(instruction)
		),
		None,
	)
	before: Iterator[_Position] = accumulate(block.instructions, _step, initial=position)
	return any(
		_reads_link(instruction)
		or (_jumps_away(instruction) and not _returns(instruction, reached_with))
		for instruction, reached_with in zip(
			block.instructions[: None if overwritten is None else overwritten + 1],
			before,
			strict=False,
		)
	) or (
		overwritten is None
		and (block.falls is not None or _branches_out(block.instructions[-1], block, own))
	)


def _overwrites_link(instruction: CsInsn) -> bool:
	return (
		not is_data(instruction)
		and not arm_predicated(instruction)
		and not is_returning_trap(instruction, Machine.EM_ARM)
		and _writes_link(instruction)
	)


def _writes_link(instruction: CsInsn) -> bool:
	return instruction.id in ARM_CALLS or (
		not is_data(instruction) and arm_const.ARM_REG_LR in instruction.regs_access()[1]
	)


def _reads_link(instruction: CsInsn) -> bool:
	return (
		is_data(instruction)
		or is_returning_trap(instruction, Machine.EM_ARM)
		or arm_const.ARM_REG_LR in instruction.regs_access()[0]
		or (
			instruction.id in ARM_MULTIPLE_STORES
			and any(operand.reg == arm_const.ARM_REG_LR for operand in instruction.operands)
		)
	)


def _returns(instruction: CsInsn, position: _Position) -> bool:
	"""Whether the instruction takes the program counter from the slot with the return address."""
	return (
		isinstance(position, _Frame)
		and position.saved is not None
		and _popped(instruction) == position.saved - position.stack_pointer
	)


def _popped(instruction: CsInsn) -> int | None:
	match instruction.id:
		case arm_const.ARM_INS_POP:
			return _listed_bytes(instruction) - 4
		case arm_const.ARM_INS_LDM if (
			instruction.writeback and instruction.operands[0].reg == arm_const.ARM_REG_SP
		):
			return _listed_bytes(instruction) - 4
		case arm_const.ARM_INS_LDR if (
			instruction.post_index and instruction.operands[1].mem.base == arm_const.ARM_REG_SP
		):
			return 0
		case _:
			return None


def _jumps_away(instruction: CsInsn) -> bool:
	return (
		not is_data(instruction)
		and instruction.id not in ARM_CALLS
		and branch_target(instruction, Machine.EM_ARM) is None
		and not is_returning_trap(instruction, Machine.EM_ARM)
		and not dispatches_indirectly(instruction, Machine.EM_ARM)
		and (
			instruction.id == arm_const.ARM_INS_BXNS
			or arm_const.ARM_REG_PC in instruction.regs_access()[1]
		)
	)


def _branches_out(instruction: CsInsn, block: Block, own: AbstractSet[Address]) -> bool:
	"""Whether it is a direct branch out of the function, or a dispatch whose table is unknown."""
	branch = branch_target(instruction, Machine.EM_ARM)
	return (branch is not None and branch.target not in own) or (
		dispatches_indirectly(instruction, Machine.EM_ARM) and own <= frozenset(block.successors)
	)
