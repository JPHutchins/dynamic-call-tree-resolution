# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Branches with link into the middle of a function (#370), checked against what QEMU runs."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, assert_never

import pytest
from salix import replace

from dynamic_call_tree_resolution import extract_call_sites, load
from dynamic_call_tree_resolution.cli import stack
from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.model import (
	Address,
	ArmCore,
	ArmProfile,
	Dead,
	Machine,
	Unreached,
	aligned,
)
from dynamic_call_tree_resolution.vsa.cfg import EntersCode, control_flow_graphs
from dynamic_call_tree_resolution.vsa.lattice import Known, Top
from tests.programs import a32, build_program
from tests.toolchains import FIXTURES, build_cortex_m3, run_cortex_m3

if TYPE_CHECKING:
	from collections.abc import Iterator, Mapping
	from pathlib import Path

	from dynamic_call_tree_resolution import CallSite, Program

_RETURNS = "bx lr"
_UNKNOWN = {"anything"}


@pytest.mark.parametrize(
	("jumps", "other", "targets"),
	[
		pytest.param(
			"""push {r4, lr}
			cmp r0, #0
			beq 1f
			ldr r4, =two
			bl 2f
			1: ldr r4, =one
			2: blx r4
			pop {r4, pc}""",
			_RETURNS,
			{"two"},
			id="a long jump",
		),
		pytest.param(
			"""push {r4, lr}
			movs r1, #1
			lsls r1, r1, #2
			cmp r0, #1
			bne 1f
			bl 2f
			1: movs r1, #0
			cmp r1, #1
			bhs 3f
			2: ldr r2, =table
			ldr r3, [r2, r1]
			blx r3
			3: pop {r4, pc}""",
			_RETURNS,
			{"two"},
			id="a long jump past the check of an index",
		),
		pytest.param(
			"""push {r4, lr}
			movs r1, #2
			cmp r0, #1
			bne 1f
			bl 2f
			1: cmp r0, #1
			bhi 5f
			mov r1, r0
			2: tbb [pc, r1]
			3: .byte (4f - 3b) / 2, (4f - 3b) / 2, (6f - 3b) / 2, 0
			4: ldr r4, =one
			b 7f
			6: ldr r4, =two
			7: blx r4
			5: pop {r4, pc}""",
			_RETURNS,
			_UNKNOWN,
			id="a long jump past the bound of a jump table",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =cell
			cmp r0, #0
			beq 1f
			bl 2f
			1: movs r3, #0
			pop {r4, pc}
			2: ldr r3, =two
			str r3, [r4]
			ldr r2, =cell
			ldr r3, [r2]
			movs r2, #0
			blx r3
			pop {r4, pc}""",
			_RETURNS,
			{"one", "two"},
			id="a long jump that takes the address of an object with it",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =one
			cmp r0, #0
			it eq
			bleq 1f
			ldr r4, =two
			1: blx r4
			pop {r4, pc}""",
			_RETURNS,
			{"one", "two"},
			id="a conditional long jump that is not taken",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =one
			bl 1f
			blx r4
			pop {r4, pc}
			1: ldr r4, =two
			bx lr""",
			_RETURNS,
			_UNKNOWN,
			id="a subroutine that changes r4",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =one
			bl other + 2
			blx r4
			pop {r4, pc}""",
			"""bx lr
			ldr r4, =two
			bx lr""",
			_UNKNOWN,
			id="a subroutine in another function that changes r4",
		),
		pytest.param(
			"""push {r4, lr}
			sub sp, #8
			ldr r4, =one
			str r4, [sp]
			bl 1f
			ldr r3, [sp]
			blx r3
			add sp, #8
			pop {r4, pc}
			1: ldr r3, =two
			str r3, [sp]
			bx lr""",
			_RETURNS,
			_UNKNOWN,
			id="a subroutine that writes a slot of the frame",
		),
		pytest.param(
			"""push {r4, r5, lr}
			sub sp, #8
			bl 1f
			ldr r3, =one
			str r3, [sp]
			ldr r3, =two
			str r3, [r5]
			ldr r3, [sp]
			blx r3
			add sp, #8
			pop {r4, r5, pc}
			1: mov r5, sp
			bx lr""",
			_RETURNS,
			_UNKNOWN,
			id="a subroutine that hands back the address of the frame",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =cell
			bl 1f
			ldr r2, =cell
			ldr r3, [r2]
			movs r2, #0
			blx r3
			pop {r4, pc}
			1: ldr r3, =two
			str r3, [r4]
			bx lr""",
			_RETURNS,
			_UNKNOWN,
			id="a subroutine that stores into an object",
		),
		pytest.param(
			"""push {r4, lr}
			bl 1f
			ldr r3, =two
			str r3, [r4]
			ldr r2, =cell
			ldr r3, [r2]
			movs r2, #0
			blx r3
			pop {r4, pc}
			1: ldr r4, =cell
			bx lr""",
			_RETURNS,
			_UNKNOWN,
			id="a subroutine that hands back the address of an object",
		),
		pytest.param(
			"""push {r4, lr}
			bl other + 2
			ldr r3, =two
			str r3, [r4]
			ldr r2, =cell
			ldr r3, [r2]
			movs r2, #0
			blx r3
			pop {r4, pc}""",
			"""bx lr
			ldr r4, =cell
			bx lr""",
			_UNKNOWN,
			id="a subroutine in another function that hands back the address of an object",
		),
		pytest.param(
			"""push {r4, lr}
			bl 1f
			ldr r3, =two
			str r3, [r4]
			ldr r2, =cell
			ldr r3, [r2]
			movs r2, #0
			blx r3
			pop {r4, pc}
			1: b other + 2""",
			"""bx lr
			ldr r4, =cell
			bx lr""",
			_UNKNOWN,
			id="a subroutine that goes on into another function, which hands back an address",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =one
			bl 1f
			blx r4
			pop {r4, pc}
			1: push {lr}
			ldr r4, =two
			pop {pc}""",
			_RETURNS,
			_UNKNOWN,
			id="a subroutine that returns by a pop",
		),
		pytest.param(
			"""push {r4, r5, lr}
			ldr r4, =one
			bl 1f
			blx r4
			pop {r4, r5, pc}
			1: mov r5, lr
			ldr r4, =two
			bx r5""",
			_RETURNS,
			_UNKNOWN,
			id="a subroutine that returns through another register",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =one
			bl 1f
			blx r4
			pop {r4, pc}
			1: cmp r0, #0
			it eq
			moveq lr, r4
			ldr r4, =two
			bx lr""",
			_RETURNS,
			_UNKNOWN,
			id="a subroutine that keeps its return address under a condition",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =one
			bl 1f
			blx r4
			pop {r4, pc}
			1: ldr r4, =two
			b past_the_end""",
			_RETURNS,
			_UNKNOWN,
			id="a subroutine that another function returns for",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =one
			mrs r2, msp
			cmp r2, #0
			beq 3f
			bl 1f
			ldr r4, =two
			3: blx r4
			pop {r4, pc}
			1: ldr r3, =past_the_end + 1
			push {r3}
			pop {pc}""",
			_RETURNS,
			{"one", "two"},
			id="a subroutine that leaves to an address it pushes",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =one
			ldr r3, =past_the_end + 1
			push {r2, r3}
			mrs r2, msp
			cmp r2, #0
			beq 3f
			bl 1f
			ldr r4, =two
			3: pop {r2, r3}
			blx r4
			pop {r4, pc}
			1: ldr pc, [sp, #4]""",
			_RETURNS,
			{"one", "two"},
			id="a subroutine that leaves to an address its caller pushed",
		),
		pytest.param(
			"""push {r4, lr}
			bl other + 4
			ldr r3, =two
			str r3, [r4]
			ldr r2, =cell
			ldr r3, [r2]
			movs r2, #0
			blx r3
			pop {r4, pc}""",
			"""bl forever
			ldr r4, =cell
			adr r3, 5f
			movs r2, #0
			ldr.w pc, [r3, r2, lsl #2]
			.balign 4
			5: .word past_the_end + 1""",
			_UNKNOWN,
			id="a subroutine that hands back an address through a table jump",
		),
		pytest.param(
			"""push {r4, lr}
			bl other + 2
			ldr r3, =two
			str r3, [r4]
			ldr r2, =cell
			ldr r3, [r2]
			movs r2, #0
			blx r3
			pop {r4, pc}""",
			"""bx lr
			push {r3, lr}
			mov r5, sp
			ldr r4, =cell
			add sp, #8
			cmp r5, #0
			it ne
			ldmne.w r5, {r3, pc}
			movs r4, #0
			cmp r5, #9
			beq 6f
			nop
			6: bx lr""",
			_UNKNOWN,
			id="a subroutine that hands back an address from inside a block",
		),
		pytest.param(
			"""push {r4, lr}
			bl 1f
			ldr r3, =two
			str r3, [r12]
			ldr r2, =cell
			ldr r3, [r2]
			movs r2, #0
			blx r3
			pop {r4, pc}
			1: ldr r12, =cell
			b past_the_end""",
			_RETURNS,
			_UNKNOWN,
			id="a subroutine that hands back an address in r12 through another function",
		),
		pytest.param(
			"""push {r4, r5, r6, lr}
			push {r4, lr}
			ldr r4, =one
			mrs r2, msp
			cmp r2, #0
			beq 3f
			bl 1f
			ldr r4, =two
			sub sp, #8
			3: blx r4
			add sp, #8
			pop {r4, r5, r6, pc}
			1: ldr r3, =past_the_end + 1
			str r3, [sp, #4]
			pop {r2, pc}""",
			_RETURNS,
			{"one", "two"},
			id="a subroutine that leaves to an address it stores over the return address",
		),
		pytest.param(
			"""push {r4, lr}
			sub sp, #8
			str r0, [sp, #4]
			cmp r0, #0
			beq 1f
			ldr r4, =two
			bl 2f
			1: ldr r4, =one
			2: blx r4
			add sp, #8
			pop {r4, pc}""",
			_RETURNS,
			{"two"},
			id="a long jump below the function's locals",
		),
		pytest.param(
			"""push {r4, lr}
			ldr r4, =two
			bl 1f
			ldr r4, =one
			blx r4
			1: blx r4
			pop {r4, pc}""",
			_RETURNS,
			{"two", "never reached"},
			id="a long jump past a call that nothing else leads to",
		),
	],
)
def test_no_target_is_left_out_where_a_branch_with_link_enters_code(
	tmp_path: Path, jumps: str, other: str, targets: set[str]
) -> None:
	elf = _linked_code(tmp_path, jumps, other)
	assert run_cortex_m3(elf).stdout.splitlines() == ["two"]
	assert _targets(load(elf)) == targets


@pytest.mark.parametrize(
	("callee", "other"),
	[
		pytest.param(
			"""push {r4, lr}
			cmp r0, #0
			beq 1f
			bl 2f
			1: bl forever
			2: pop {r4, pc}""",
			_RETURNS,
			id="behind a long jump",
		),
		pytest.param(
			"""push {r4, lr}
			cmp r0, #0
			beq 1f
			bl other + 2
			1: bl forever""",
			"""push {r4, lr}
			pop {r4, pc}""",
			id="in another function",
		),
	],
)
def test_a_function_returns_whose_only_return_a_branch_with_link_leads_to(
	tmp_path: Path, callee: str, other: str
) -> None:
	elf = _linked_code(
		tmp_path,
		"""push {r4, lr}
		bl callee
		ldr r4, =two
		blx r4
		pop {r4, pc}""",
		other,
		callee,
	)
	assert run_cortex_m3(elf).stdout.splitlines() == ["two"]
	assert _targets(load(elf)) == {"two"}


@pytest.mark.parametrize(
	"code",
	[
		pytest.param("10b500bf002801d000f001f800bf00bf10bd", id="behind the code it jumps over"),
		pytest.param(
			"10b582b000909df80730002801d000f001f800bf02b010bd",
			id="below the locals, by an access of one",
		),
		pytest.param(
			"10b52ded028b002801d000f001f800bfbdec028b10bd",
			id="below saved floating-point registers",
		),
		pytest.param(
			"10b500bf002801d000f001f800bf18bf10bd10bd", id="past a return under a condition"
		),
		pytest.param("00b500bf002801d000f001f800bf5df804fb", id="by a load that moves the stack"),
	],
)
def test_a_long_jump_to_the_functions_own_return_does_not_come_back(code: str) -> None:
	"""``push {r4, lr}; ...; cmp r0, #0; beq 1f; bl 2f; 1: nop; 2: ...; pop {r4, pc}``."""
	assert _returned(_m_profile_function(code), "f") == [()]


def test_an_arm_long_jump_to_a_return_that_a_list_stored_does_not_come_back() -> None:
	"""``stmfd sp!, {lr}; cmp r0, #0; beq 1f; bl 2f; 1: nop; 2: ldmfd sp!, {pc}``."""
	code = a32("e92d4000 e3500000 0a000000 eb000000 e320f000 e8bd8000")
	assert _returned(_arm_function(code), "f") == [()]


def test_an_arm_long_jump_may_come_back_where_a_pop_takes_a_stored_program_counter() -> None:
	"""``stmfd sp!, {lr, pc}; cmp r0, #0; beq 1f; bl 2f; 1: nop; 2: ldmfd sp!, {r4, pc}``."""
	code = a32("e92dc000 e3500000 0a000000 eb000000 e320f000 e8bd8010")
	assert _returned(_arm_function(code), "f") == [(Address(0x1010),)]


@pytest.mark.parametrize(
	"code",
	[
		pytest.param("10b500bf002801d000f001f800bfffffffff10bd", id="past what is no instruction"),
		pytest.param(
			"10b500bf002801d000f001f800bfd1f800d010bd", id="from a stack pointer in memory"
		),
		pytest.param(
			"10b500bf002801d000f001f800bfd1f804d010bd",
			id="from a stack pointer in memory, at an offset",
		),
		pytest.param(
			"10b500bf002801d000f001f800bfddf800d010bd", id="from a stack pointer in a slot"
		),
		pytest.param(
			"10b500bf002801d000f001f800bf80f3088810bd", id="from another stack by msr msp"
		),
		pytest.param(
			"10b500bf002801d000f001f800bf80f3148810bd", id="from another stack by msr control"
		),
		pytest.param(
			"10b582b0002801d000f001f800bf4df8023002b010bd", id="past a store to an unknown slot"
		),
		pytest.param(
			"10b500bf002801d000f001f800bf8df8053010bd", id="past a store into the return address"
		),
		pytest.param(
			"10b500bf002801d000f001f800bf8de8030010bd",
			id="past a stored list over the return address",
		),
		pytest.param(
			"10b582b0002801d000f001f800bf18bf02b010bd",
			id="from a stack pointer moved under a condition",
		),
		pytest.param("10b56f46002801d000f001f800bfbd4610bd", id="from a stack pointer kept in r7"),
	],
)
def test_a_long_jump_may_come_back_where_a_pop_need_not_take_the_return_address(code: str) -> None:
	"""``push {r4, lr}; ...; cmp r0, #0; beq 1f; bl 2f; 1: nop; 2: ...; pop {r4, pc}``."""
	assert _returned(_m_profile_function(code), "f") == [(Address(0x100C),)]


def _arm_function(code: bytes) -> Program:
	return build_program(
		Machine.EM_ARM,
		(("f", 0x1000, len(code)),),
		sections={0x1000: code},
		pointer_size=4,
		arm_code=((0x1000, 0x1000 + len(code)),),
	)


def _m_profile_function(code: str) -> Program:
	return replace(
		build_program(
			Machine.EM_ARM,
			(("f", 0x1000, len(bytes.fromhex(code))),),
			sections={0x1000: bytes.fromhex(code)},
			pointer_size=4,
		),
		arm_core=ArmCore(profile=ArmProfile.MICROCONTROLLER, floating_point=True),
	)


def _linked_code(tmp_path: Path, jumps: str, other: str, callee: str = _RETURNS) -> Path:
	return build_cortex_m3(
		(FIXTURES / "linked_code.c",),
		tmp_path / "image.elf",
		"-O2",
		f'-DJUMPS="{_escaped(jumps)}"',
		f'-DOTHER="{_escaped(other)}"',
		f'-DCALLEE="{_escaped(callee)}"',
	)


def _escaped(assembly: str) -> str:
	return assembly.replace("\n", "\\n")


def _targets(program: Program) -> set[str]:
	"""What the indirect calls the assembly makes were tracked to."""
	names = {aligned(address): function.name for address, function in program.functions.items()}
	return set(
		flatmap(
			partial(_target_names, names),
			(
				site
				for site in extract_call_sites(program)
				if names[aligned(site.caller_address)] in ("jumps", "other")
			),
		)
	)


def _target_names(names: Mapping[Address, str], site: CallSite) -> Iterator[str]:
	match site.target:
		case Known(values=values):
			return (names[aligned(value)] for value in values)
		case Top():
			return iter(_UNKNOWN)
		case Unreached() | Dead():
			return iter(("never reached",))
		case _ as unreachable:
			assert_never(unreachable)


@pytest.mark.parametrize(
	"callee",
	[
		pytest.param(
			"push {lr}\\n cmp r0, #0\\n beq 1f\\n bl 2f\\n 1: bl forever\\n 2: pop {pc}",
			id="behind a long jump",
		),
		pytest.param(
			"push {lr}\\n bl 1f\\n b .\\n 1: pop {pc}", id="in a block the function calls"
		),
	],
)
def test_the_calls_after_a_function_whose_return_a_branch_with_link_leads_to_count(
	tmp_path: Path, capsys: pytest.CaptureFixture[str], callee: str
) -> None:
	elf = _linked_frames(tmp_path, f'-DCALLEE="{callee}"')
	assert run_cortex_m3(elf).stdout.splitlines() == ["256 bytes deeper"]
	stack(tmp_path, elf)
	assert "reset: 296 bytes" in capsys.readouterr().out.splitlines()


def test_what_gcc_reaches_by_a_long_jump_counts(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	elf = _linked_frames(tmp_path, "-mcpu=cortex-m0plus")
	assert run_cortex_m3(elf).stdout.splitlines() == ["256 bytes deeper"]
	stack(tmp_path, elf)
	assert "reset: 304 bytes" in capsys.readouterr().out.splitlines()
	assert _returned(load(elf), "callee") == [()]


def _returned(program: Program, name: str) -> list[tuple[Address, ...]]:
	"""Where the function's branches with link into code may come back to."""
	(graph,) = (
		graph for graph in control_flow_graphs(program).values() if graph.function.name == name
	)
	return [
		block.condition.returned
		for block in graph.blocks
		if isinstance(block.condition, EntersCode)
	]


def _linked_frames(tmp_path: Path, *flags: str) -> Path:
	return build_cortex_m3(
		(FIXTURES / "linked_frames.c",),
		tmp_path / "image.elf",
		"-g",
		"-O2",
		"-fno-toplevel-reorder",
		"-fstack-usage",
		"-fcallgraph-info=su,da",
		*flags,
	)
