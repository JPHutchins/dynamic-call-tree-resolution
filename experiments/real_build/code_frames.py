# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""What the image's code says of each function, beside GCC's records of it."""

from __future__ import annotations

from enum import StrEnum
from functools import partial
from typing import TYPE_CHECKING

from salix import Struct, replace

from dynamic_call_tree_resolution.model import Machine
from dynamic_call_tree_resolution.stack_analysis import INDIRECT_CALLEE, frame_key
from dynamic_call_tree_resolution.vsa.abi import SP_REGISTERS, disassemblers
from dynamic_call_tree_resolution.vsa.cfg import (
	every_instruction,
	function_graph,
	indirect_operand,
)
from dynamic_call_tree_resolution.vsa.frames import (
	OwnCode,
	_exit,
	_fall,
	_lost,
	_steps,
	code_measure,
	own_frames,
)
from dynamic_call_tree_resolution.vsa.interpret import block_states
from dynamic_call_tree_resolution.vsa.links import function_extent, functions_by_start
from dynamic_call_tree_resolution.vsa.memory import context_for
from dynamic_call_tree_resolution.vsa.state import NO_WRITES, top_seed

if TYPE_CHECKING:
	from collections.abc import Mapping

	from capstone import CsInsn

	from dynamic_call_tree_resolution.cli.artifacts import Artifacts, Image
	from dynamic_call_tree_resolution.model import Address, Program
	from dynamic_call_tree_resolution.stack_usage import StackUsage


class Unmeasured(StrEnum):
	"""Why the code doesn't give a function's frame."""

	NO_GRAPH = "no control flow graph"
	JUMP = "a jump through a register"
	STRAY = "a direct branch to where no function starts"
	RUNS_ON = "code runs past the function's end"
	STACK_POINTER = "the stack pointer's offset is lost"


class Compared(Struct):
	"""One function, as its record and its code say it."""

	name: str
	address: Address
	recorded: tuple[StackUsage, ...]
	code: OwnCode | None
	unmeasured: Unmeasured | None
	at: str
	"""The instruction that loses the measure."""
	recorded_calls: frozenset[str]
	code_calls: frozenset[str]


def compared(
	artifacts: Artifacts, image: Image, falls: Mapping[Address, Address]
) -> tuple[Compared, ...]:
	owns = own_frames(code_measure(image.program, falls), frozenset(image.names))
	return tuple(map(partial(_compared, artifacts, image, falls, owns), sorted(image.names)))


def _compared(
	artifacts: Artifacts,
	image: Image,
	falls: Mapping[Address, Address],
	owns: Mapping[Address, OwnCode],
	address: Address,
) -> Compared:
	name = image.names[address]
	own = owns.get(address)
	lost = None if own is not None else _why(image.program, falls, address)
	return Compared(
		name=name,
		address=address,
		recorded=tuple(
			frame for frame in artifacts.frames if frame_key(frame.function) == frame_key(name)
		),
		code=own,
		unmeasured=lost.reason if lost is not None else None,
		at=lost.at if lost is not None else "",
		recorded_calls=frozenset(
			frame_key(edge.callee)
			for edge in artifacts.edges
			if frame_key(edge.caller) == frame_key(name) and edge.callee != INDIRECT_CALLEE
		),
		code_calls=frozenset(
			frame_key(image.names[callee])
			for callee in (own.callees if own is not None else ())
			if callee in image.names
		),
	)


class _Why(Struct):
	reason: Unmeasured
	at: str


def _why(program: Program, falls: Mapping[Address, Address], start: Address) -> _Why:
	functions = functions_by_start(program)
	graph = (
		function_graph(
			program,
			disassemblers(program.arm_core),
			start,
			replace(functions[start], size=function_extent(program, functions, start)),
		)
		if start in functions
		else None
	)
	if graph is None:
		return _Why(Unmeasured.NO_GRAPH, "")
	instructions = tuple(every_instruction(graph.blocks))
	addresses = frozenset(instruction.address for instruction in instructions)
	lost = next(
		(
			instruction
			for instruction in instructions
			if _lost(_exit(program, instruction, addresses, functions.keys()))
		),
		None,
	)
	if lost is not None:
		return _Why(
			Unmeasured.JUMP
			if indirect_operand(lost, Machine.EM_ARM) is not None
			else Unmeasured.STRAY,
			_text(lost),
		)
	context = context_for(program, NO_WRITES)
	states = block_states(context, graph.blocks, top_seed(program.machine)).in_states
	leaving = _fall(context, graph.blocks[-1], states, falls.get(start), functions.keys())
	if leaving is not None and (_lost(leaving.exit) or leaving.offsets is None):
		return _Why(Unmeasured.RUNS_ON, "")
	return _Why(
		Unmeasured.STACK_POINTER,
		next(
			(
				_text(step.instruction)
				for step in _steps(context, graph.blocks, states)
				if step.state.sp_offsets.get(SP_REGISTERS[program.machine][0]) is None
			),
			"",
		),
	)


def _text(instruction: CsInsn) -> str:
	return f"{instruction.address:#x}: {instruction.mnemonic} {instruction.op_str}"


def code_alone(artifacts: Artifacts) -> Artifacts:
	"""The build as if GCC had recorded nothing."""
	return replace(artifacts, edges=(), frames=())


def agreeing(artifacts: Artifacts, functions: tuple[Compared, ...]) -> Artifacts:
	"""The build with only the records that the code confirms, frame and calls."""
	confirmed = frozenset(
		frame_key(function.name)
		for function in functions
		if function.code is not None
		and function.recorded
		and all(frame.bytes == function.code.bytes for frame in function.recorded)
		and function.code_calls <= function.recorded_calls
	) - frozenset(
		frame_key(function.name)
		for function in functions
		if function.code is None
		or any(frame.bytes != function.code.bytes for frame in function.recorded)
		or not function.code_calls <= function.recorded_calls
	)
	return replace(
		artifacts,
		edges=tuple(edge for edge in artifacts.edges if frame_key(edge.caller) in confirmed),
		frames=tuple(frame for frame in artifacts.frames if frame_key(frame.function) in confirmed),
	)


def deeper(artifacts: Artifacts, functions: tuple[Compared, ...]) -> Artifacts:
	"""The build with each record raised to what its code uses, and kept where the code is silent."""
	code = {
		frame_key(function.name): function.code.bytes
		for function in sorted(functions, key=_code_bytes)
		if function.code is not None
	}
	return replace(
		artifacts,
		frames=tuple(
			replace(frame, bytes=max(frame.bytes, code.get(frame_key(frame.function), 0)))
			for frame in artifacts.frames
		),
	)


def _code_bytes(function: Compared) -> int:
	return function.code.bytes if function.code is not None else 0
