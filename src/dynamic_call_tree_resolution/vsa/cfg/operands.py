# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Evaluating Arm operands against known registers and the image."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

from capstone import arm_const

from dynamic_call_tree_resolution.model import Address
from dynamic_call_tree_resolution.points_to import (
	in_writable_memory,
	instruction_set_at,
	memory_at,
)
from dynamic_call_tree_resolution.vsa.abi import (
	ARM_ADDITION_SIGNS,
	ARM_LITERAL_LOADS,
	is_data,
	program_counter,
)

if TYPE_CHECKING:
	from collections.abc import Mapping

	from capstone import ArmCsOperand, CsInsn

	from dynamic_call_tree_resolution.model import Program


WORD_MASK: Final = 0xFFFF_FFFF
_NO_OPS_ON_ONE_REGISTER: Final = frozenset(
	{arm_const.ARM_INS_MOV, arm_const.ARM_INS_MOVS, arm_const.ARM_INS_AND}
)
_NAMING: Final = ARM_LITERAL_LOADS | ARM_ADDITION_SIGNS.keys() | {arm_const.ARM_INS_ADR}


def pc_relative(program: Program, instruction: CsInsn) -> int:
	return program_counter(instruction, instruction_set_at(program, Address(instruction.address)))


def is_no_op(instruction: CsInsn) -> bool:
	"""Whether an Arm instruction is one that assemblers pad code with."""
	return instruction.mnemonic in ("nop", "nop.w") or (
		instruction.id in _NO_OPS_ON_ONE_REGISTER
		and all(operand.type == arm_const.ARM_OP_REG for operand in instruction.operands)
		and len(frozenset(operand.reg for operand in instruction.operands)) == 1
		and arm_const.ARM_REG_PC not in instruction.regs_access()[1]
	)


def named_address(program: Program, instruction: CsInsn) -> Address | None:
	"""The address a PC-relative Arm instruction loads from, or computes."""
	if is_data(instruction) or instruction.id not in _NAMING:
		return None
	match instruction.id, arm_operands(instruction):
		case load, [*_, source] if (
			load in ARM_LITERAL_LOADS
			and source.type == arm_const.ARM_OP_MEM
			and source.mem.base == arm_const.ARM_REG_PC
			and source.mem.index == 0
		):
			return _past_pc(program, instruction, source.mem.disp)
		case arm_const.ARM_INS_ADR, [_, offset]:
			return _past_pc(program, instruction, offset.imm)
		case addition, [_, base, offset] if (
			addition in ARM_ADDITION_SIGNS
			and base.type == arm_const.ARM_OP_REG
			and base.reg == arm_const.ARM_REG_PC
			and offset.type == arm_const.ARM_OP_IMM
		):
			return _past_pc(program, instruction, ARM_ADDITION_SIGNS[addition] * offset.imm)
		case _:
			return None


def loaded_literal(program: Program, instruction: CsInsn) -> int | None:
	address = named_address(program, instruction)
	return (
		read_memory(program, address, program.pointer_size)
		if instruction.id == arm_const.ARM_INS_LDR and address is not None
		else None
	)


def _past_pc(program: Program, instruction: CsInsn, offset: int) -> Address:
	return Address((pc_relative(program, instruction) + offset) & WORD_MASK)


def operand_sum(
	registers: Mapping[int, int], augend: ArmCsOperand, addend: ArmCsOperand
) -> int | None:
	left = operand_value(registers, augend)
	right = operand_value(registers, addend)
	return None if left is None or right is None else left + right


def operand_value(registers: Mapping[int, int], operand: ArmCsOperand) -> int | None:
	return (
		operand.imm
		if operand.type == arm_const.ARM_OP_IMM
		else _shifted(registers.get(operand.reg), operand)
		if operand.type == arm_const.ARM_OP_REG
		else None
	)


def _shifted(value: int | None, operand: ArmCsOperand) -> int | None:
	if value is None:
		return None
	match operand.shift.type:
		case arm_const.ARM_SFT_INVALID:
			return value
		case arm_const.ARM_SFT_LSL:
			return value << operand.shift.value
		case _:
			return None


def memory_operand_base(
	program: Program, instruction: CsInsn, registers: Mapping[int, int], operand: ArmCsOperand
) -> int | None:
	return (
		pc_relative(program, instruction)
		if operand.mem.base == arm_const.ARM_REG_PC
		else registers.get(operand.mem.base)
	)


def memory_operand_address(
	registers: Mapping[int, int], operand: ArmCsOperand, base: int | None
) -> int | None:
	index = 0 if operand.mem.index == 0 else _shifted(registers.get(operand.mem.index), operand)
	return (
		None
		if base is None or index is None or operand.subtracted
		else (base + index + operand.mem.disp) & WORD_MASK
	)


def read_memory(program: Program, address: int, width: int) -> int | None:
	data = memory_at(program, Address(address), width)
	return (
		int.from_bytes(data, program.byte_order)
		if len(data) == width and not in_writable_memory(program, Address(address))
		else None
	)


def arm_operands(instruction: CsInsn) -> tuple[ArmCsOperand, ...]:
	return tuple(cast("ArmCsOperand", operand) for operand in instruction.operands)
