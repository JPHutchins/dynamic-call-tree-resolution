# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Fixpoint interpretation of one function."""

from __future__ import annotations

from functools import partial, reduce
from itertools import accumulate, chain
from typing import TYPE_CHECKING, assert_never

from capstone import x86_const
from salix import Struct, replace

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.model import (
	Address,
	CallSite,
	Dead,
	InstructionFamily,
	Machine,
	Unreached,
)
from dynamic_call_tree_resolution.vsa.abi import (
	ARM_ARGUMENT_REGISTERS,
	ARM_CALLER_SAVED,
	ARM_CALLS,
	ARM_STACK_ARGUMENTS,
	EM_386_STACK_ARGUMENTS,
	REGISTER_ARGUMENTS,
	SP_REGISTERS,
	X86_64_ARGUMENT_REGISTERS,
	X86_CALLER_SAVED_32,
	X86_CALLER_SAVED_64,
	X86_CALLS,
	is_data,
	normalized,
)
from dynamic_call_tree_resolution.vsa.arm import apply_arm
from dynamic_call_tree_resolution.vsa.branch_edges import successor_states
from dynamic_call_tree_resolution.vsa.cfg import (
	Block,
	DirectCall,
	MemorySite,
	RegisterSite,
	TailJump,
	direct_transfer,
	indirect_operand,
	is_returning_trap,
	reachable_blocks,
)
from dynamic_call_tree_resolution.vsa.lattice import (
	Known,
	Top,
	ValueSet,
	join,
	lookup,
	shift_addresses,
	shift_offsets,
)
from dynamic_call_tree_resolution.vsa.memory import (
	Context,
	accumulate_writes,
	load_value,
	memory_addresses,
)
from dynamic_call_tree_resolution.vsa.memory.reads import image_value
from dynamic_call_tree_resolution.vsa.state import (
	ESCAPED_ANYWHERE,
	NO_WRITES,
	State,
	Writes,
	escaping,
	frame_after_escape,
	frame_based,
	join_states,
	stack_read,
	top_registers,
	top_seed,
	without_unplaced,
)
from dynamic_call_tree_resolution.vsa.x86 import apply_x86

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping

	from capstone import CsInsn, CsOperand

	from dynamic_call_tree_resolution.vsa.branch_edges import SuccessorState
	from dynamic_call_tree_resolution.vsa.cfg import FunctionGraph
	from dynamic_call_tree_resolution.vsa.entry_loads import EntryLoad


class CallObservation(Struct):
	"""One call to a known function."""

	callee: Address
	site: Address
	"""The call instruction."""
	arguments: Mapping[int, ValueSet]
	"""By ABI argument position."""
	entry_words: Mapping[Address, ValueSet] = {}
	"""What the callee's entry loads read at this call, by the load's address."""


def _clobber_caller_saved(state: State, machine: Machine) -> State:
	match machine:
		case Machine.EM_386:
			return top_registers(state, X86_CALLER_SAVED_32)
		case Machine.EM_X86_64:
			return top_registers(state, X86_CALLER_SAVED_64)
		case Machine.EM_ARM:
			return top_registers(state, ARM_CALLER_SAVED)
		case _ as unreachable:
			assert_never(unreachable)


def _called(context: Context, state: State) -> State:
	passed = escaping(
		state,
		REGISTER_ARGUMENTS[context.program.machine],
		lowest_tracked=context.upward_frame_writes,
	)
	return _clobber_caller_saved(
		State(
			registers=passed.registers,
			sp_offsets=passed.sp_offsets,
			stack=frame_after_escape(passed, context.program.pointer_size),
			globals=Writes(
				values={},
				unknown_store=passed.globals.unknown_store,
				clobbered=passed.globals.clobbered,
				unplaced=passed.globals.unplaced,
			),
			escaped=passed.escaped,
			loaded_from=passed.loaded_from,
			strided=passed.strided,
		),
		context.program.machine,
	)


def transfer(context: Context, state: State, instruction: CsInsn) -> State:
	if is_data(instruction):
		return state
	if _calls(instruction, context.program.machine) or is_returning_trap(
		instruction, context.program.machine
	):
		return _called(context, state)
	match context.program.machine:
		case Machine.EM_386:
			return _x86_transfer(context, instruction, state, x86_const.X86_REG_ECX)
		case Machine.EM_X86_64:
			return _x86_transfer(context, instruction, state, x86_const.X86_REG_RCX)
		case Machine.EM_ARM:
			return apply_arm(context, instruction, state)
		case _ as unreachable:
			assert_never(unreachable)


def _calls(instruction: CsInsn, machine: Machine) -> bool:
	match machine.family:
		case InstructionFamily.X86:
			return instruction.mnemonic in X86_CALLS
		case InstructionFamily.ARM:
			return instruction.id in ARM_CALLS
		case _ as unreachable:
			assert_never(unreachable)


def _x86_transfer(context: Context, instruction: CsInsn, state: State, loop_counter: int) -> State:
	if instruction.mnemonic in ("loop", "loope", "loopne"):
		return top_registers(state, (loop_counter,))
	return apply_x86(context, instruction, state)


class FunctionResult(Struct):
	"""One function's interpretation."""

	sites: tuple[CallSite, ...]
	writes: Writes
	observations: tuple[CallObservation, ...]
	"""Of direct calls."""
	indirect_observations: tuple[CallObservation, ...]
	"""Of calls through a site the analysis tracked to known functions."""


def every_observation(result: FunctionResult) -> Iterator[CallObservation]:
	return chain(result.observations, result.indirect_observations)


class BlockStates(Struct):
	"""The state on entry to each block the seed reaches, and every write on the way."""

	in_states: Mapping[Address, State]
	writes: Writes


def block_states(context: Context, blocks: tuple[Block, ...], seed: State) -> BlockStates:
	return _states_from(context, blocks, blocks[0].start, seed)


def _states_from(
	context: Context, blocks: tuple[Block, ...], entry: Address, seed: State
) -> BlockStates:
	in_states: dict[Address, State] = {entry: seed}
	worklist = [entry]
	by_start = {block.start: block for block in blocks}
	writes = NO_WRITES
	step = partial(transfer, context)
	while worklist:
		block = by_start[worklist.pop()]
		states = tuple(accumulate(block.instructions, step, initial=in_states[block.start]))
		edges = tuple(successor_states(block, states, step))
		writes = _with_edge_stores(accumulate_writes(writes, [states[-1].globals]), edges)
		for edge in edges:
			existing = in_states.get(edge.successor)
			joined = join_states(
				existing, without_unplaced(edge.state), lowest_tracked=context.upward_frame_writes
			)
			if joined != existing:
				in_states[edge.successor] = joined
				worklist.append(edge.successor)
	return BlockStates(in_states, writes)


def _with_edge_stores(writes: Writes, edges: Iterable[SuccessorState]) -> Writes:
	return reduce(_with_edge_store, edges, writes)


def _with_edge_store(writes: Writes, edge: SuccessorState) -> Writes:
	return (
		writes
		if edge.state.globals.unplaced <= writes.unplaced
		else replace(writes, unplaced=writes.unplaced | edge.state.globals.unplaced)
	)


class _BlockSite(Struct):
	"""An indirect call site, with the block it ends."""

	block: Block
	site: CallSite


def analyze_function(
	context: Context, graph: FunctionGraph, seed: State | None, entered: tuple[Address, ...]
) -> FunctionResult:
	"""One function, from its start if control reaches it there, and from each entered block."""
	return reduce(
		_joined_results,
		(
			_analyzed_from(context, graph, found, entered)
			for found in chain(
				(block_states(context, graph.blocks, _start_seed(graph, seed)),)
				if seed is not None
				else (),
				(
					_states_from(
						context, graph.blocks, entry, _middle_seed(context.program.machine)
					)
					for entry in entered
				),
			)
		),
	)


def _start_seed(graph: FunctionGraph, seed: State) -> State:
	return replace(seed, escaped=ESCAPED_ANYWHERE) if graph.fallen_into else seed


def _middle_seed(machine: Machine) -> State:
	return replace(top_seed(machine), escaped=ESCAPED_ANYWHERE)


def _joined_results(result: FunctionResult, other: FunctionResult) -> FunctionResult:
	return FunctionResult(
		sites=tuple(map(_joined_sites, result.sites, other.sites, strict=True)),
		writes=accumulate_writes(result.writes, (other.writes,)),
		observations=(*result.observations, *other.observations),
		indirect_observations=(*result.indirect_observations, *other.indirect_observations),
	)


def _joined_sites(site: CallSite, other: CallSite) -> CallSite:
	"""One site, as control that enters the function in two places finds it."""
	match site.target, other.target:
		case Unreached() | Dead(), _:
			return other
		case _, Unreached() | Dead():
			return site
		case (Top() | Known()) as target, (Top() | Known()) as other_target:
			return replace(
				site,
				slot=site.slot if site.slot == other.slot else None,
				target=join(target, other_target),
				loaded_from=site.loaded_from if site.loaded_from == other.loaded_from else None,
				external=site.external if site.external == other.external else None,
			)
		case _ as unreachable:
			assert_never(unreachable)


def _analyzed_from(
	context: Context, graph: FunctionGraph, found: BlockStates, entered: tuple[Address, ...]
) -> FunctionResult:
	function, blocks = graph.function, graph.blocks
	reachable = (
		reachable_blocks(blocks, entries=entered)
		if len(found.in_states) < len(blocks)
		else frozenset[Address]()
	)
	sites = tuple(
		_BlockSite(block, site)
		for block in blocks
		if (
			site := _site_resolution(
				context, block, function.address, found.in_states.get(block.start), reachable
			)
		)
		is not None
	)
	return FunctionResult(
		sites=tuple(located.site for located in sites),
		writes=found.writes,
		observations=tuple(
			flatmap(
				partial(
					_block_observations,
					context,
					normalized(function.address, context.program.machine),
					found.in_states,
				),
				blocks,
			)
		),
		indirect_observations=tuple(
			flatmap(partial(_located_observations, context, found.in_states), sites)
		),
	)


def _block_observations(
	context: Context, function_start: Address, in_states: Mapping[Address, State], block: Block
) -> Iterator[CallObservation]:
	state = in_states.get(block.start)
	if state is None:
		return
	observation = _call_observation(context, function_start, block, state)
	if observation is not None:
		yield observation
	if block.falls_into is not None:
		yield _fall_observation(
			context,
			block,
			block.falls_into,
			reduce(partial(transfer, context), block.instructions, state),
		)
	if block.enters is not None:
		yield CallObservation(
			callee=block.enters, site=Address(block.instructions[-1].address), arguments={}
		)


def _fall_observation(
	context: Context, block: Block, callee: Address, state: State
) -> CallObservation:
	site = Address(block.instructions[-1].address)
	return (
		CallObservation(
			callee=callee,
			site=site,
			arguments=_arm_register_arguments(state),
			entry_words=_entry_words(
				context, state, context.entry_loads.get(callee, ()), frame_kept=False
			),
		)
		if callee == block.falls
		else CallObservation(callee=callee, site=site, arguments={})
	)


def _arm_register_arguments(state: State) -> Mapping[int, ValueSet]:
	return {
		position: lookup(state.registers, register)
		for position, register in enumerate(ARM_ARGUMENT_REGISTERS)
	}


def _call_observation(
	context: Context, function_start: Address, block: Block, state: State
) -> CallObservation | None:
	match direct_transfer(
		block.instructions[-1], context.program.machine, function_start, context.function_starts
	):
		case None:
			return None
		case DirectCall(target=callee):
			return CallObservation(
				callee=callee,
				site=Address(block.instructions[-1].address),
				arguments=_call_arguments(context, state, 0),
				entry_words=_entry_words(
					context, state, context.entry_loads.get(callee, ()), frame_kept=True
				),
			)
		case TailJump(target=callee):
			return CallObservation(
				callee=callee,
				site=Address(block.instructions[-1].address),
				arguments=_call_arguments(context, state, 1),
				entry_words=_entry_words(
					context, state, context.entry_loads.get(callee, ()), frame_kept=False
				),
			)
		case _ as unreachable:
			assert_never(unreachable)


def _located_observations(
	context: Context, in_states: Mapping[Address, State], located: _BlockSite
) -> Iterable[CallObservation]:
	state = in_states.get(located.block.start)
	return (
		_indirect_observations(context, located.block, located.site, state)
		if state is not None
		else ()
	)


def _indirect_observations(
	context: Context, block: Block, site: CallSite, state: State
) -> Iterable[CallObservation]:
	match site.target:
		case Known(values=values):
			return (
				CallObservation(
					callee=callee,
					site=Address(block.instructions[-1].address),
					arguments=_call_arguments(
						context, state, 1 if block.instructions[-1].mnemonic == "jmp" else 0
					),
				)
				for callee in sorted(
					frozenset(
						normalized(candidate, context.program.machine) for candidate in values
					)
					& context.function_starts
				)
			)
		case Top() | Unreached() | Dead():
			return ()
		case _ as unreachable:
			assert_never(unreachable)


def _call_arguments(
	context: Context, state: State, pushed_return_addresses: int
) -> Mapping[int, ValueSet]:
	match context.program.machine:
		case Machine.EM_X86_64:
			return {
				position: lookup(state.registers, register)
				for position, register in enumerate(X86_64_ARGUMENT_REGISTERS)
			}
		case Machine.EM_386:
			return {
				position: stack_read(
					state.stack,
					shift_offsets(
						lookup(state.sp_offsets, SP_REGISTERS[Machine.EM_386][0]),
						_stack_argument_offset(
							position, pushed_return_addresses, context.program.pointer_size
						),
					),
				)
				for position in range(EM_386_STACK_ARGUMENTS)
			}
		case Machine.EM_ARM:
			return {
				**_arm_register_arguments(state),
				**{
					len(ARM_ARGUMENT_REGISTERS) + slot: stack_read(
						state.stack,
						shift_offsets(
							lookup(state.sp_offsets, SP_REGISTERS[Machine.EM_ARM][0]),
							context.program.pointer_size * slot,
						),
					)
					for slot in range(ARM_STACK_ARGUMENTS)
				},
			}
		case _ as unreachable:
			assert_never(unreachable)


def _entry_words(
	context: Context, state: State, loads: tuple[EntryLoad, ...], *, frame_kept: bool
) -> Mapping[Address, ValueSet]:
	return {load.site: _entry_word(context, state, load, frame_kept=frame_kept) for load in loads}


def _entry_word(context: Context, state: State, load: EntryLoad, *, frame_kept: bool) -> ValueSet:
	if load.register in state.sp_offsets:
		return (
			stack_read(
				state.stack, shift_offsets(lookup(state.sp_offsets, load.register), load.offset)
			)
			if frame_kept
			else Top()
		)
	return image_value(
		context,
		state,
		shift_addresses(lookup(state.registers, load.register), load.offset),
		context.program.pointer_size,
	)


def _stack_argument_offset(position: int, pushed_return_addresses: int, pointer_size: int) -> int:
	"""How far above the stack pointer an EM_386 argument sits at a call or tail jump.

	At a ``call`` the return address is not pushed yet, so the first argument is at the
	stack pointer itself; at a tail ``jmp`` the caller's return address is still at the
	stack pointer, so every argument sits one pointer higher.

	>>> _stack_argument_offset(0, 0, 4), _stack_argument_offset(0, 1, 4)
	(0, 4)
	>>> _stack_argument_offset(2, 0, 4)
	8
	"""
	return pointer_size * (position + pushed_return_addresses)


def _site_operand_addresses(
	context: Context, state: State, instruction: CsInsn, operand: CsOperand
) -> ValueSet:
	memory = operand.mem
	if memory.base == x86_const.X86_REG_RIP:
		return Known(
			values=frozenset({Address(instruction.address + instruction.size + memory.disp)})
		)
	if frame_based(state, context.program.machine, memory.base):
		return Top()
	return memory_addresses(context, state, operand)


def _site_resolution(
	context: Context,
	block: Block,
	caller_address: Address,
	state: State | None,
	reachable: frozenset[Address],
) -> CallSite | None:
	instruction = block.instructions[-1]
	site_operand = indirect_operand(instruction, context.program.machine)
	if site_operand is None:
		return None
	if state is None:
		return CallSite(
			caller_address=caller_address,
			site_address=Address(instruction.address),
			slot=None,
			target=Dead() if block.start in reachable else Unreached(),
		)
	match site_operand:
		case RegisterSite(operand=operand):
			value = lookup(state.registers, operand.reg)
			return _call_site(
				context,
				caller_address,
				instruction,
				_single(value),
				value,
				state.loaded_from.get(operand.reg),
			)
		case MemorySite(operand=operand):
			slot = _single(_site_operand_addresses(context, state, instruction, operand))
			return _call_site(
				context,
				caller_address,
				instruction,
				slot,
				load_value(context, state, instruction, operand),
				slot,
			)
		case _ as unreachable:
			assert_never(unreachable)


def _call_site(
	context: Context,
	caller_address: Address,
	instruction: CsInsn,
	slot: Address | None,
	target: ValueSet,
	loaded_from: Address | None,
) -> CallSite:
	return CallSite(
		caller_address=caller_address,
		site_address=Address(instruction.address),
		slot=slot,
		target=target,
		loaded_from=loaded_from,
		external=context.external_symbols.get(loaded_from) if loaded_from is not None else None,
	)


def _single(value: ValueSet) -> Address | None:
	match value:
		case Top():
			return None
		case Known(values=values):
			return next(iter(values)) if len(values) == 1 else None
		case _ as unreachable:
			assert_never(unreachable)
