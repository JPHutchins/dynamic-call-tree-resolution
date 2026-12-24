# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Tests for :mod:`dynamic_call_tree_resolution.call_sites`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest

from dynamic_call_tree_resolution import (
	Address,
	CallerCandidates,
	CallSite,
	DataObject,
	Function,
	FunctionSignature,
	Machine,
	Program,
	Provenance,
	Section,
	SlotAssignment,
	assignments,
	build_comparison,
	build_report,
	call_site_candidates,
	extract_call_sites,
	load,
	matching_targets,
	null_slots,
	per_caller_candidates,
	resolve,
	signature_narrowings,
	unresolved_slots,
)
from dynamic_call_tree_resolution.call_sites import narrowed_targets
from dynamic_call_tree_resolution.callgraph import CallEdge, EdgeKind
from dynamic_call_tree_resolution.model import (
	FUNCTION_POINTER,
	Dead,
	Dispatch,
	InstructionSet,
	RtosModel,
	ThreadRoot,
	Unreached,
)
from dynamic_call_tree_resolution.points_to import instruction_runs, instruction_set_at
from dynamic_call_tree_resolution.report import slot_counts
from dynamic_call_tree_resolution.stack_analysis import INDIRECT_CALLEE, expand_indirect_calls
from dynamic_call_tree_resolution.vsa import address_taken
from dynamic_call_tree_resolution.vsa.lattice import Known, Top
from tests.programs import a32, build_program, span
from tests.sites import tracked_values
from tests.toolchains import FIXTURES, build_cortex_m3

if TYPE_CHECKING:
	from collections.abc import Collection, Mapping
	from pathlib import Path

	from dynamic_call_tree_resolution.vsa.lattice import ValueSet


def _program(
	machine: Machine,
	code: bytes,
	*,
	functions: tuple[tuple[str, int, int], ...] = (),
	objects: tuple[tuple[str, int, bytes], ...] = (),
	pointer_size: int = 8,
) -> Program:
	return build_program(
		machine,
		functions,
		objects=objects,
		sections={0x1000: code},
		pointer_size=pointer_size,
	)


def _pointer(value: int, size: int) -> bytes:
	return value.to_bytes(size, "little")


def _x86(code: bytes, *, objects: tuple[tuple[str, int, bytes], ...] = ()) -> Program:
	return _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
		objects=objects,
	)


def test_x86_memory_operand_site_resolves_through_the_slot() -> None:
	program = _x86(
		bytes.fromhex("ff 15 fa 0f 00 00"), objects=(("slot", 0x2000, _pointer(0x3000, 8)),)
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1000
	assert site.slot == 0x2000
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x3000)})


def test_a_site_in_a_block_control_flow_never_reaches_is_unreached() -> None:
	(site,) = extract_call_sites(_x86(bytes.fromhex("c3 ff d0")))
	assert (site.site_address, type(site.target)) == (0x1001, Unreached)


@pytest.mark.parametrize(
	("machine", "code", "callees"),
	[
		pytest.param(Machine.EM_ARM, "0524 0525 ac42 00d3 7047 9847 7047", (), id="cmp equal, bcc"),
		pytest.param(
			Machine.EM_ARM,
			"0524 0625 ac42 00d3 7047 9847 7047",
			(INDIRECT_CALLEE,),
			id="cmp lower, bcc",
		),
		pytest.param(
			Machine.EM_ARM,
			"0524 8442 00d3 7047 9847 7047",
			(INDIRECT_CALLEE,),
			id="cmp an unknown argument",
		),
		pytest.param(
			Machine.EM_ARM, "0524 052c 00d1 7047 9847 7047", (), id="cmp an equal immediate, bne"
		),
		pytest.param(Machine.EM_ARM, "0124 e442 00d0 7047 9847 7047", (), id="cmn 1 + 1, beq"),
		pytest.param(
			Machine.EM_ARM, "0024 013c 0125 ac42 00da 7047 9847 7047", (), id="cmp -1 with 1, bge"
		),
		pytest.param(
			Machine.EM_ARM,
			"0024 013c 0125 ac42 00d8 7047 9847 7047",
			(INDIRECT_CALLEE,),
			id="cmp 0xffffffff with 1, bhi",
		),
		pytest.param(Machine.EM_ARM, "0024 04b9 7047 9847 7047", (), id="cbnz 0"),
		pytest.param(Machine.EM_ARM, "0024 04b1 9847 7047", (), id="cbz 0 over the site"),
		pytest.param(
			Machine.EM_ARM,
			"0524 0525 ac42 0136 00d3 7047 9847 7047",
			(INDIRECT_CALLEE,),
			id="adds sets the flags after the cmp",
		),
		pytest.param(
			Machine.EM_ARM,
			"0524 0525 ac42 0446 00d3 7047 9847 7047",
			(),
			id="an operand rewritten after the cmp",
		),
		pytest.param(
			Machine.EM_ARM,
			"0524 0525 ac42 80f3 0088 00d3 7047 9847 7047",
			(INDIRECT_CALLEE,),
			id="msr writes the flags after the cmp",
		),
		pytest.param(
			Machine.EM_X86_64,
			"b8 05 00 00 00 bb 05 00 00 00 39 d8 72 01 c3 ff d1 c3",
			(INDIRECT_CALLEE,),
			id="x86-64 cmp equal, jb",
		),
		pytest.param(Machine.EM_ARM, "0024 002c 08bf 7047 9847 7047", (), id="it eq; bxeq lr on 0"),
		pytest.param(
			Machine.EM_ARM,
			"0124 002c 08bf 7047 9847 7047",
			(INDIRECT_CALLEE,),
			id="it eq; bxeq lr on 1",
		),
		pytest.param(
			Machine.EM_ARM,
			"0024 002c 08bf 20bc 9847 7047",
			(INDIRECT_CALLEE,),
			id="it eq; popeq without pc falls through",
		),
	],
)
def test_a_site_only_branches_the_values_decide_against_lead_to_calls_nothing(
	machine: Machine, code: str, callees: tuple[str, ...]
) -> None:
	program = build_program(
		machine,
		(("caller", 0x1000, len(bytes.fromhex(code))),),
		sections={0x1000: bytes.fromhex(code)},
		pointer_size=8 if machine is Machine.EM_X86_64 else 4,
	)
	assert (
		tuple(
			edge.callee
			for candidates in (per_caller_candidates(program, extract_call_sites(program), ()),)
			for edge in expand_indirect_calls(
				(CallEdge(caller="caller", callee=INDIRECT_CALLEE),),
				candidates.targets_by_caller,
				candidates.fallback,
			)
		)
		== callees
	)


@pytest.mark.parametrize(
	("code", "halt", "declared", "dead"),
	[
		pytest.param("00f002f898477047 7047 7047 7047", 0x100A, (0x1008,), True, id="declared"),
		pytest.param("00f002f898477047 7047 7047 7047", 0x100A, (), False, id="not declared"),
		pytest.param("00f002f898477047 ffe7 7047 7047", 0x100A, (0x100A,), True, id="tail branch"),
		pytest.param(
			"00f002f898477047 004c 2047 11100000 7047 7047",
			0x1010,
			(0x1010,),
			True,
			id="tail jump through a literal",
		),
		pytest.param("00f002f898477047 fee7 7047 7047", 0x100A, (), True, id="a loop"),
		pytest.param(
			"00f002f898477047 0028 08bf 7047 00f000f8 7047 7047",
			0x1012,
			(0x1012,),
			False,
			id="a predicated return first",
		),
		pytest.param(
			"00f002f898477047 08b1 00f001f8 7047 7047 7047",
			0x1010,
			(0x1010,),
			False,
			id="cbz around the call",
		),
		pytest.param(
			"00f002f898477047 1847 7047 7047", 0x100A, (0x100A,), False, id="an unknown jump"
		),
		pytest.param(
			"00f002f898477047 0028 02d0 00f000f8 7047 7047",
			0x1010,
			(0x1010,),
			False,
			id="a conditional branch to a function that returns",
		),
		pytest.param(
			"00f002f898477047 0128 04d8 dfe800f0 0103 00f002f8 00f000f8 7047",
			0x101A,
			(0x101A,),
			False,
			id="a table branch",
		),
		pytest.param(
			"00f002f898477047 dff800f0 11100000 7047 7047",
			0x1010,
			(0x1010,),
			True,
			id="a veneer that loads the program counter",
		),
		pytest.param(
			"00f002f898477047 0028 fed0 7047 7047",
			0x100C,
			(),
			False,
			id="a loop that leaves past the end of the function",
		),
	],
)
def test_the_fall_through_of_a_call_that_never_returns_is_dead(
	code: str, halt: int, declared: tuple[int, ...], dead: bool
) -> None:
	program = build_program(
		Machine.EM_ARM,
		(
			("caller", 0x1000, 8),
			("callee", 0x1008, halt - 0x1008),
			("halt", halt, 2),
			("other", halt + 2, 2),
		),
		sections={0x1000: bytes.fromhex(code)},
		pointer_size=4,
		never_returns=frozenset(declared),
	)
	assert [
		(site.site_address, isinstance(site.target, Dead))
		for site in extract_call_sites(program)
		if site.caller_address == 0x1000
	] == [(0x1004, dead)]


@pytest.mark.parametrize(
	("callee", "data_in_code", "falls"),
	[
		pytest.param("7047", (), True, id="the call returns"),
		pytest.param("fee7", (), False, id="the call never returns"),
		pytest.param("fede", (), False, id="the call only traps"),
		pytest.param("ffde", (), False, id="the call only runs an undefined instruction"),
		pytest.param("18bf fede 7047", (), True, id="the call traps under a predicate"),
		pytest.param("18bf ffde 7047", (), True, id="the call is undefined under a predicate"),
		pytest.param("1cbf 0120 fede 7047", (), True, id="the call traps second in an it block"),
		pytest.param("18bf 0120 fede 7047", (), False, id="the call traps after an it block"),
		pytest.param("91e81080 ffde", (), True, id="the call loads pc ahead of a trap"),
		pytest.param("08b1 91e81080 ffde", (), True, id="the call loads pc or traps"),
		pytest.param(
			"00bf 7047 ffde", ((0x1012, 0x1014),), True, id="the call has marked bytes, then a trap"
		),
		pytest.param(
			"7047 ffde", ((0x1010, 0x1012),), True, id="the call starts with marked bytes"
		),
	],
)
def test_a_function_that_ends_in_a_call_runs_into_the_next_only_if_the_call_returns(
	callee: str, data_in_code: tuple[tuple[int, int], ...], falls: bool
) -> None:
	program = build_program(
		Machine.EM_ARM,
		(
			("before", 0x1000, 4),
			("next", 0x1004, 2),
			("caller", 0x1008, 6),
			("callee", 0x1010, len(bytes.fromhex(callee))),
		),
		sections={
			0x1000: bytes.fromhex(f"00f006f8 0047 00bf 43f20100 fae7 00bf {callee}"),
		},
		pointer_size=4,
		data_in_code=data_in_code,
	)
	(site,) = extract_call_sites(program)
	assert tracked_values(site) == (set[int]() if falls else {0x3001})


@pytest.mark.parametrize(
	"instruction",
	[
		pytest.param("f8bd0a00", id="rfeia sp!"),
		pytest.param("e160006e", id="eret"),
		pytest.param("e7ffdefe", id="trap"),
	],
)
def test_no_path_goes_on_past_an_exception_return_or_a_trap(instruction: str) -> None:
	code = a32(f"{instruction} e12fff33 e12fff1e")
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("leaves", 0x1000, len(code)),),
			sections={0x1000: code},
			pointer_size=4,
			arm_code=((0x1000, 0x1000 + len(code)),),
		)
	)
	assert isinstance(site.target, Unreached)


@pytest.mark.parametrize(
	("branch", "entered", "targets"),
	[
		pytest.param("02e0", "43f20103 9847 7047", set[int](), id="between the value and the call"),
		pytest.param("02e0", "00bf 00bf 43f20103 9847", {0x3001}, id="before the value"),
		pytest.param(
			"02e0", "7047 00bf 43f20103 9847", {0x3001}, id="where the start does not reach"
		),
		pytest.param(
			"03e0", "43f20103 01e0 00f003f8 9847", {0x3001}, id="where the call is not reached"
		),
	],
)
def test_a_branch_into_a_functions_middle_reaches_its_sites_with_nothing_known(
	branch: str, entered: str, targets: set[int]
) -> None:
	code = bytes.fromhex(f"{branch} 00bf {entered}").ljust(0x14, b"\0") + bytes.fromhex("fee7")
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(
				("enters", 0x1000, 4),
				("entered", 0x1004, len(bytes.fromhex(entered))),
				("halt", 0x1014, 2),
			),
			sections={0x1000: code},
			pointer_size=4,
		)
	)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("code", "target"),
	[
		pytest.param(
			"10b5 0446 00f002f8 a047 10bd 7047", Top(), id="that comes back before the call"
		),
		pytest.param(
			"10b5 0446 00f001f8 00bf a047 10bd",
			Known(frozenset({Address(0x3001)})),
			id="onto the path to the call",
		),
	],
)
def test_only_a_call_into_a_functions_own_middle_that_comes_back_leaves_nothing_known(
	code: str, target: ValueSet
) -> None:
	"""``f: push {r4, lr}; mov r4, r0; bl mid; ...; blx r4``."""
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("caller", 0x1000, 10), ("f", 0x100C, len(bytes.fromhex(code)))),
			sections={0x1000: bytes.fromhex(f"43f20100 00f002f8 fee7 00bf {code}")},
			pointer_size=4,
		)
	)
	assert site.target == target


def test_an_arm_subroutine_that_stores_its_return_address_in_a_list_comes_back() -> None:
	"""``f: push {r4, lr}; mov r4, #0x3000; ...; bl 1f; mov r4, #0x4000; 3: blx r4; ...``.

	``1: stmfd sp!, {lr}; ldmfd sp!, {pc}``.
	"""
	code = a32(
		"e92d4010 e3a04a03 e3500000 0a000001 eb000002 e3a04901 e12fff34 e8bd8010 e92d4000 e8bd8000"
	)
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("f", 0x1000, len(code)),),
			sections={0x1000: code},
			pointer_size=4,
			arm_code=((0x1000, 0x1000 + len(code)),),
		)
	)
	assert tracked_values(site) == {0x3000, 0x4000}


@pytest.mark.parametrize(
	("before", "code"),
	[
		pytest.param(
			"01e0 00bf", "00bf 43f20103 0193 7860 019b 9847", id="a branch into the middle"
		),
		pytest.param("43f20103 0193", "00bf 7860 019b 9847", id="a fall into the start"),
		pytest.param(
			"82b0 00af", "43f20103 0193 7860 019b 9847", id="a fall below a frame r7 points at"
		),
	],
)
def test_a_register_control_arrives_with_may_point_at_the_frame(before: str, code: str) -> None:
	"""``str r0, [r7, #4]`` between a store to ``[sp, #4]`` and the call through what it holds."""
	start = 0x1000 + len(bytes.fromhex(before))
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("before", 0x1000, start - 0x1000), ("next", start, len(bytes.fromhex(code)))),
			sections={0x1000: bytes.fromhex(before + code)},
			pointer_size=4,
		)
	)
	assert tracked_values(site) == set()


@pytest.mark.parametrize(
	("returns", "falls"),
	[
		pytest.param("7447", False, id="bxns lr"),
		pytest.param("00bf", True, id="nop"),
	],
)
def test_a_return_to_the_nonsecure_state_ends_the_path(returns: str, falls: bool) -> None:
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("secure", 0x1000, 2), ("next", 0x1002, 2), ("caller", 0x1004, 8)),
			sections={0x1000: bytes.fromhex(f"{returns} 0047 43f20100 fff7fbff")},
			pointer_size=4,
		)
	)
	assert tracked_values(site) == (set[int]() if falls else {0x3001})


@pytest.mark.parametrize(
	("functions", "code"),
	[
		pytest.param(
			(("outer", 0x1000, 10), ("inner", 0x1004, 2), ("caller", 0x100A, 6)),
			"43f20100 00bf 8047 7047 fff7fbff fee7",
			id="out of a function inside another",
		),
		pytest.param(
			(("f", 0x1000, 8), ("next", 0x1008, 2), ("caller", 0x100A, 8)),
			"00f001f8 7047 00bf 0047 43f20100 fff7fbff",
			id="out of a block only its own function calls",
		),
		pytest.param(
			(
				("f", 0x1000, 10),
				("next", 0x100A, 2),
				("caller", 0x100C, 8),
				("stop", 0x1014, 2),
			),
			"00f002f8 00f006f8 00bf 0047 43f20100 fff7fbff fee7",
			id="out of a block only its own function calls, after a call that never returns",
		),
		pytest.param(
			(("before", 0x1000, 4), ("next", 0x1004, 2)),
			"43f20100 0047",
			id="into a function nothing calls",
		),
	],
)
def test_a_fall_reaches_the_code_it_runs_into_with_nothing_known(
	functions: tuple[tuple[str, int, int], ...], code: str
) -> None:
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM, functions, sections={0x1000: bytes.fromhex(code)}, pointer_size=4
		)
	)
	assert tracked_values(site) == set()


@pytest.mark.parametrize(
	"f",
	[
		pytest.param("7047 43f20100 00f003f8 fee7 7047", id="from code nothing enters"),
		pytest.param("7047 43f20100 00f003f8 f0e7 7047", id="from code only it enters"),
	],
)
def test_a_call_only_an_entered_middle_makes_keeps_its_target(f: str) -> None:
	"""``h: bx lr; b f + 2``, ``f: bx lr; movw r0, #0x3001; bl g; ...``, ``g: bx r0``, and a call of ``g``."""
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("h", 0x1000, 4), ("caller", 0x1004, 10), ("f", 0x1014, 14), ("g", 0x1024, 2)),
			sections={
				0x1000: bytes.fromhex(
					f"7047 08e0 43f20500 00f00cf8 fee7 000000000000 {f} 0000 0047"
				)
			},
			pointer_size=4,
		)
	)
	assert tracked_values(site) == set()


@pytest.mark.parametrize(
	("before", "noreturn", "targets"),
	[
		pytest.param("00bf00bf", True, set[int](), id="bytes nothing loads"),
		pytest.param("dff80400", True, {0x3001}, id="a word it loads, declared to never return"),
		pytest.param("dff80400", False, set[int](), id="a word it loads"),
	],
)
def test_the_function_after_marked_bytes_is_entered_with_nothing_known(
	before: str, noreturn: bool, targets: set[int]
) -> None:
	"""``before; nop; nop; .word 0, 0; next: bx r0``, and a call of ``next`` with ``r0`` known."""
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("before", 0x1000, 0x10), ("next", 0x1010, 2), ("caller", 0x1012, 8)),
			sections={
				0x1000: bytes.fromhex(f"{before} 00bf00bf 00000000 00000000 0047 43f20100 fff7fbff")
			},
			pointer_size=4,
			never_returns=frozenset({0x1000}) if noreturn else frozenset(),
			data_in_code=((0x1008, 0x1010),),
		)
	)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("middle", "targets"),
	[
		pytest.param("00bf", set[int](), id="a fall into it"),
		pytest.param("7047", {0x3001}, id="no fall into it"),
	],
)
def test_a_thread_entry_other_code_runs_into_is_entered_with_nothing_known(
	middle: str, targets: set[int]
) -> None:
	"""``before: bl mid; bx lr; mid: middle``, ``worker: bx r0``."""
	(site,) = resolve(
		build_program(
			Machine.EM_ARM,
			(("before", 0x1000, 8), ("worker", 0x1008, 2)),
			sections={
				0x1000: bytes.fromhex(f"00f001f8 7047 {middle} 0047"),
				0x2000: bytes.fromhex("09100000"),
			},
			pointer_size=4,
		),
		RtosModel(
			name="test",
			evidence=(),
			threads=(
				ThreadRoot(
					name="thread",
					entry=Address(0x1009),
					entry_slot=Address(0x2000),
					arguments=(Address(0x3001),),
				),
			),
			trampoline=None,
		),
	).sites
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("calls_other", "targets"),
	[
		pytest.param(False, {0x3001}, id="in code the thread doesn't run"),
		pytest.param(True, set[int](), id="in code the thread runs"),
	],
)
def test_a_thread_finds_nothing_known_only_where_it_enters_a_middle_itself(
	calls_other: bool, targets: set[int]
) -> None:
	"""``trampoline: bl f; ...``, ``f: nop; bx r0``, ``other: b f + 2``."""
	program = build_program(
		Machine.EM_ARM,
		(("trampoline", 0x1000, 10), ("f", 0x100A, 4), ("other", 0x100E, 2)),
		sections={
			0x1000: bytes.fromhex(
				f"00f003f8 {'00f003f8' if calls_other else '00bf00bf'} fee7 00bf 0047 fde7"
			)
		},
		pointer_size=4,
	)
	model = RtosModel(
		name="test",
		evidence=(),
		threads=(
			ThreadRoot(
				name="thread",
				entry=Address(0x3001),
				entry_slot=Address(0x2000),
				arguments=(),
			),
		),
		trampoline="trampoline",
	)
	(site,) = resolve(program, model).threads["thread"].sites
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("spans", "dead"),
	[
		pytest.param(((0x1000, 0x1004),), True, id="the fall-through leaves the inlined copy"),
		pytest.param(((0x1000, 0x1006),), False, id="the fall-through stays in the copy"),
		pytest.param(((0x1000, 0x1004), (0x1004, 0x1008)), False, id="into the copy's next range"),
		pytest.param(
			((0x1000, 0x1004), (0x1006, 0x1008)), False, id="past a gap the copy resumes after"
		),
		pytest.param((), False, id="no inlined copy"),
	],
)
def test_a_site_only_the_fall_through_out_of_an_inlined_noreturn_copy_reaches_is_dead(
	spans: tuple[tuple[int, int], ...], dead: bool
) -> None:
	code = bytes.fromhex("00bf 00bf 9847 7047")
	program = build_program(
		Machine.EM_ARM,
		(("caller", 0x1000, len(code)),),
		sections={0x1000: code},
		pointer_size=4,
		noreturn_inlines=(spans,) if spans else (),
	)
	assert [
		(site.site_address, isinstance(site.target, Dead)) for site in extract_call_sites(program)
	] == [(0x1004, dead)]


@pytest.mark.parametrize(
	("copy", "dead"),
	[
		pytest.param("00bf 00df", False, id="svc"),
		pytest.param("00df 00bf", False, id="svc, then code"),
		pytest.param("00be 00bf", False, id="bkpt, then code"),
		pytest.param("00bf 00bf", True, id="no trap"),
	],
)
def test_a_trap_that_can_return_keeps_the_path_out_of_an_inlined_noreturn_copy(
	copy: str, dead: bool
) -> None:
	"""``f: copy; blx r3; bx lr``."""
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("f", 0x1000, 8),),
			sections={0x1000: bytes.fromhex(f"{copy} 9847 7047")},
			pointer_size=4,
			noreturn_inlines=(((0x1000, 0x1004),),),
		)
	)
	assert isinstance(site.target, Dead) == dead


@pytest.mark.parametrize(
	("nothing_reaches", "dead"),
	[
		pytest.param("01e0", False, id="b 1f"),
		pytest.param("00bf", True, id="nop, then the call"),
	],
)
def test_a_site_after_a_call_that_never_returns_is_alive_if_code_nothing_reaches_goes_there(
	nothing_reaches: str, dead: bool
) -> None:
	"""``f: cbz r0, 2f; bx lr; nothing_reaches; 2: bl stops; 1: blx r3; bx lr; nop; stops: b .``."""
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("f", 0x1000, 0xE), ("stops", 0x1010, 2)),
			sections={
				0x1000: bytes.fromhex(f"08b1 7047 {nothing_reaches} 00f003f8 9847 7047 00bf fee7")
			},
			pointer_size=4,
		)
	)
	assert isinstance(site.target, Dead) == dead


def test_a_function_only_code_nothing_reaches_calls_starts_from_unknown_arguments_too() -> None:
	"""One of two calls of ``g`` is behind a call that never returns, where a return may go too.

	``f: cbz r0, 2f; bx lr; b 1f; 2: bl stops; 1: bl g; bx lr``;
	``g: push {lr}; blx r0; pop {pc}``; ``passes: movw r0, #0x3001; bl g; b .``.
	"""
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(
				("f", 0x1000, 0x10),
				("g", 0x1010, 6),
				("passes", 0x1018, 10),
				("stops", 0x1022, 2),
			),
			sections={
				0x1000: bytes.fromhex(
					"08b1 7047 01e0 00f00cf8 00f001f8 7047 00b5 8047 00bd 00bf 43f20100 fff7f8ff fee7 fee7"
				)
			},
			pointer_size=4,
		)
	)
	assert isinstance(site.target, Top)


def test_an_inlined_noreturn_copy_ends_the_path_in_x86_code() -> None:
	"""``f: nop; nop; call *%rax; ret``."""
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_X86_64,
			(("f", 0x1000, 5),),
			sections={0x1000: bytes.fromhex("9090 ffd0 c3")},
			noreturn_inlines=(((0x1000, 0x1002),),),
		)
	)
	assert isinstance(site.target, Dead)


def test_a_site_only_a_decided_against_branch_reaches_is_dead_in_a_function_that_calls_itself() -> (
	None
):
	"""``f: movs r0, #0; cbz r0, 1f; blx r3; 1: cbz r1, 2f; bl f; 2: bx lr``."""
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("f", 0x1000, 14),),
			sections={0x1000: bytes.fromhex("0020 00b1 9847 09b1 fff7faff 7047")},
			pointer_size=4,
		)
	)
	assert isinstance(site.target, Dead)


def test_a_loop_that_ends_an_inlined_noreturn_copy_and_its_function_keeps_its_back_edge() -> None:
	"""``f: movw r3, #0x3001; 1: blx r3; movw r3, #0x4001; subs r4, #1; bne 1b``."""
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("f", 0x1000, 14),),
			sections={0x1000: bytes.fromhex("43f20103 9847 44f20103 013c fad1")},
			pointer_size=4,
			noreturn_inlines=(((0x1000, 0x100E),),),
		)
	)
	assert tracked_values(site) == {0x3001, 0x4001}


@pytest.mark.parametrize(
	("code", "targets"),
	[
		pytest.param("43f20103 c0f20103 9bb2 9847", {0x3001}, id="uxth"),
		pytest.param("43f24103 dbb2 9847", {0x41}, id="uxtb"),
		pytest.param("43f20103 c0f20103 1ffa93f3 9847", set[int](), id="uxth with a rotation"),
	],
)
def test_a_zero_extend_keeps_the_low_bits_of_each_value(code: str, targets: set[int]) -> None:
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("caller", 0x1000, len(bytes.fromhex(code))),),
			sections={0x1000: bytes.fromhex(code)},
			pointer_size=4,
		)
	)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("writer", "targets"),
	[
		pytest.param(
			"42f20000 45f25551 0160 7047", set[int](), id="a word store over half the word"
		),
		pytest.param("7047", {0x3001}, id="no store"),
	],
)
def test_an_unaligned_load_sees_a_store_another_function_makes_over_part_of_it(
	writer: str, targets: set[int]
) -> None:
	caller = bytes.fromhex("42f20000 d0f80230 9847 7047")
	program = build_program(
		Machine.EM_ARM,
		(
			("writer", 0x1000, len(bytes.fromhex(writer))),
			("caller", 0x1100, len(caller)),
			("target", 0x3000, 2),
		),
		objects=(("slot", 0x2000, bytes(2) + _pointer(0x3001, 4) + bytes(2)),),
		sections={0x1000: bytes.fromhex(writer), 0x1100: caller, 0x3000: bytes.fromhex("7047")},
		writable=frozenset({0x2000}),
		pointer_size=4,
	)
	(site,) = (site for site in extract_call_sites(program) if site.caller_address == 0x1100)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("writer", "targets"),
	[
		pytest.param("41f6ff70 0170 7047", {0x3001}, id="a byte store just below the word"),
		pytest.param("41f6fe70 0180 7047", {0x3001}, id="a half store just below the word"),
		pytest.param("41f6ff70 0180 7047", set[int](), id="a half store across the word's start"),
	],
)
def test_a_narrow_store_another_function_makes_reaches_only_the_bytes_it_writes(
	writer: str, targets: set[int]
) -> None:
	caller = bytes.fromhex("42f20000 0368 9847 7047")
	program = build_program(
		Machine.EM_ARM,
		(
			("writer", 0x1000, len(bytes.fromhex(writer))),
			("caller", 0x1100, len(caller)),
			("target", 0x3000, 2),
		),
		objects=(("flags", 0x1FFC, bytes(4)), ("slot", 0x2000, _pointer(0x3001, 4))),
		sections={0x1000: bytes.fromhex(writer), 0x1100: caller, 0x3000: bytes.fromhex("7047")},
		writable=frozenset({0x1FFC, 0x2000}),
		pointer_size=4,
	)
	(site,) = (site for site in extract_call_sites(program) if site.caller_address == 0x1100)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("store", "targets"),
	[
		pytest.param("c7 05 f2 0f 00 00 01 00 00 00", {0x3000}, id="a dword just below the slot"),
		pytest.param("c7 05 f4 0f 00 00 01 00 00 00", set[int](), id="a dword across the slot"),
	],
)
def test_an_x86_narrow_store_reaches_only_the_bytes_it_writes(
	store: str, targets: set[int]
) -> None:
	code = bytes.fromhex(store) + bytes.fromhex("ff 15 f0 0f 00 00")
	program = build_program(
		Machine.EM_X86_64,
		(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
		objects=(("fields", 0x1FF8, bytes(8)), ("slot", 0x2000, _pointer(0x3000, 8))),
		sections={0x1000: code, 0x3000: bytes.fromhex("c3")},
		writable=frozenset({0x1FF8, 0x2000}),
	)
	(site,) = extract_call_sites(program)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("load", "writable", "writer", "targets"),
	[
		pytest.param("42f20000 0388", False, "7047", {0x3001}, id="ldrh from ROM"),
		pytest.param("42f20000 4378", False, "7047", set[int](), id="ldrb stays unknown"),
		pytest.param("42f20000 b0f90030", False, "7047", set[int](), id="ldrsh"),
		pytest.param(
			"42f20000 0388",
			True,
			"42f20000 43f20101 c0f20101 0160 7047",
			{0x3001},
			id="ldrh of a stored word",
		),
		pytest.param(
			"42f20000 4378",
			True,
			"42f20000 43f20101 c0f20101 0160 7047",
			set[int](),
			id="ldrb inside a stored word",
		),
		pytest.param(
			"42f20000 0388", True, "0021 1160 7047", set[int](), id="ldrh after an unknown store"
		),
		pytest.param(
			"42f20000 09b1 42f20400 0388", False, "7047", set[int](), id="ldrh of two addresses"
		),
		pytest.param(
			"42f20000 0388", True, "42f20000 0121 0180 7047", set[int](), id="ldrh of a stored half"
		),
	],
)
def test_a_narrow_load_reads_the_bytes_it_names(
	load: str, writable: bool, writer: str, targets: set[int]
) -> None:
	caller = bytes.fromhex(load) + bytes.fromhex("9847 7047")
	program = build_program(
		Machine.EM_ARM,
		(
			("writer", 0x1000, len(bytes.fromhex(writer))),
			("caller", 0x1100, len(caller)),
		),
		objects=(("slot", 0x2000, _pointer(0x7777_3001, 4)),),
		sections={0x1000: bytes.fromhex(writer), 0x1100: caller},
		writable=frozenset({0x2000}) if writable else frozenset(),
		pointer_size=4,
	)
	(site,) = (site for site in extract_call_sites(program) if site.caller_address == 0x1100)
	assert tracked_values(site) == targets


def _handler_table_program(
	functions: tuple[tuple[str, int, int], ...],
	sections: Mapping[int, bytes],
	*,
	writable: frozenset[int] = frozenset(),
	arm_code: tuple[tuple[int, int], ...] = (),
) -> Program:
	"""Handlers at 0x3000, 0x3010, 0x3020 and 0x3030; a table at 0x2000 points at the first three."""
	return build_program(
		Machine.EM_ARM,
		(*functions, *((f"handler_{index}", 0x3000 + 0x10 * index, 2) for index in range(4))),
		objects=(
			("table", 0x2000, b"".join(_pointer(0x3001 + 0x10 * index, 4) for index in range(3))),
		),
		sections={**sections, 0x3000: bytes.fromhex("7047" + "00" * 14) * 4},
		writable=writable,
		arm_code=arm_code,
		pointer_size=4,
	)


@pytest.mark.parametrize(
	("code", "arm_code", "targets"),
	[
		pytest.param("42f20006022456f8243098477047", (), {0x3021}, id="a known index shifted left"),
		pytest.param(
			"42f2000656f8203098477047", (), {0x3001, 0x3011, 0x3021}, id="an unknown index"
		),
		pytest.param(
			"081002e30420a0e3023011e733ff2fe11eff2fe1",
			((0x1000, 0x1014),),
			{0x3011},
			id="an A32 subtracted index",
		),
		pytest.param(
			"001002e30420a0e3823091e733ff2fe11eff2fe1",
			((0x1000, 0x1014),),
			{0x3021},
			id="an A32 index shifted left by one",
		),
		pytest.param(
			"001002e30420a0e3223191e733ff2fe11eff2fe1",
			((0x1000, 0x1014),),
			set[int](),
			id="an index shifted right",
		),
		pytest.param(
			"08d04de2113003e300308de50020a0e302319de733ff2fe108d08de21eff2fe1",
			((0x1000, 0x1020),),
			{0x3011},
			id="a frame slot by an index shifted left",
		),
		pytest.param(
			"08d04de2113003e300308de50020a0e322319de733ff2fe108d08de21eff2fe1",
			((0x1000, 0x1020),),
			set[int](),
			id="a frame slot by an index shifted right",
		),
	],
)
def test_a_load_scales_and_signs_its_index_as_the_operand_encodes(
	code: str, arm_code: tuple[tuple[int, int], ...], targets: set[int]
) -> None:
	caller = bytes.fromhex(code)
	(site,) = extract_call_sites(
		_handler_table_program(
			(("caller", 0x1000, len(caller)),), {0x1000: caller}, arm_code=arm_code
		)
	)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("code", "arm_code"),
	[
		pytest.param("42f2000602208300f35898477047", (), id="a Thumb-1 lsls"),
		pytest.param("42f2000602204fea8003f35898477047", (), id="a Thumb-2 lsl.w"),
		pytest.param(
			"006002e30200a0e30031a0e1033096e733ff2fe11eff2fe1", ((0x1000, 0x1018),), id="an A32 lsl"
		),
	],
)
def test_a_left_shift_by_an_immediate_scales_a_known_index(
	code: str, arm_code: tuple[tuple[int, int], ...]
) -> None:
	caller = bytes.fromhex(code)
	(site,) = extract_call_sites(
		_handler_table_program(
			(("caller", 0x1000, len(caller)),), {0x1000: caller}, arm_code=arm_code
		)
	)
	assert tracked_values(site) == {0x3021}


@pytest.mark.parametrize(
	("code", "targets"),
	[
		pytest.param("41f60003c8f200035b0098477047", {0x3000}, id="past bit 31, wrapped"),
		pytest.param("02200223834098477047", set[int](), id="by a register, unknown"),
	],
)
def test_a_left_shift_keeps_32_bits_and_only_an_immediate_amount(
	code: str, targets: set[int]
) -> None:
	body = bytes.fromhex(code)
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("caller", 0x1000, len(body)),),
			sections={0x1000: body},
			pointer_size=4,
		)
	)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("code", "arm_code"),
	[
		pytest.param("42f200060820800856f8203098477047", (), id="a Thumb-1 lsrs"),
		pytest.param("42f2000608214fea910056f8203098477047", (), id="a Thumb-2 lsr.w"),
		pytest.param(
			"006002e30800a0e32001a0e1003196e733ff2fe11eff2fe1", ((0x1000, 0x1018),), id="an A32 lsr"
		),
	],
)
def test_a_right_shift_by_an_immediate_divides_a_known_index(
	code: str, arm_code: tuple[tuple[int, int], ...]
) -> None:
	caller = bytes.fromhex(code)
	(site,) = extract_call_sites(
		_handler_table_program(
			(("caller", 0x1000, len(caller)),), {0x1000: caller}, arm_code=arm_code
		)
	)
	assert tracked_values(site) == {0x3021}


@pytest.mark.parametrize(
	("code", "targets"),
	[
		pytest.param(
			"42f2000043f20001431a5b0898477047",
			{0x7FFF_F800},
			id="a negative difference, as 32 bits",
		),
		pytest.param("08200223c34098477047", set[int](), id="by a register, unknown"),
	],
)
def test_a_right_shift_reads_32_bits_and_only_an_immediate_amount(
	code: str, targets: set[int]
) -> None:
	body = bytes.fromhex(code)
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("caller", 0x1000, len(body)),),
			sections={0x1000: body},
			pointer_size=4,
		)
	)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("code", "arm_code", "targets"),
	[
		pytest.param("42f210060820331a1b6898477047", (), {0x3021}, id="a Thumb-1 subs"),
		pytest.param(
			"42f210060220a6eb80031b6898477047", (), {0x3021}, id="a Thumb-2 sub.w shifted left"
		),
		pytest.param(
			"106002e30800a0e3003046e0003093e533ff2fe11eff2fe1",
			((0x1000, 0x1018),),
			{0x3021},
			id="an A32 sub",
		),
		pytest.param(
			"42f200060868a6eb80031b6898477047", (), set[int](), id="an unknown subtrahend"
		),
	],
)
def test_a_register_subtracted_from_a_known_address_lowers_it(
	code: str, arm_code: tuple[tuple[int, int], ...], targets: set[int]
) -> None:
	caller = bytes.fromhex(code)
	(site,) = extract_call_sites(
		_handler_table_program(
			(("caller", 0x1000, len(caller)),), {0x1000: caller}, arm_code=arm_code
		)
	)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("code", "callee", "targets"),
	[
		pytest.param(
			"42f20001106801eb800050f8041c88477047",
			None,
			set[int](),
			id="a negative displacement past the array's start",
		),
		pytest.param(
			"42f20001106801eb80000438016888477047",
			None,
			set[int](),
			id="an immediate subtracted before the access",
		),
		pytest.param(
			"42f20001106801eb8000016888477047",
			None,
			{0x3001, 0x3011, 0x3021},
			id="the array's own slots",
		),
		pytest.param(
			"42f20001106801eb8000043050f8041c88477047",
			None,
			{0x3001, 0x3011, 0x3021},
			id="an immediate the displacement takes back",
		),
		pytest.param(
			"42f20001106801eb800400f003f82168884770477047",
			0x1014,
			{0x3001, 0x3011, 0x3021},
			id="a callee-saved register across a call",
		),
		pytest.param(
			"42f20001106801eb800000f003f80168884770477047",
			0x1014,
			set[int](),
			id="a register a call clobbers",
		),
		pytest.param(
			"42f20001106801eb80000346196888477047",
			None,
			{0x3001, 0x3011, 0x3021},
			id="a moved copy",
		),
		pytest.param(
			"42f20001106801eb80001068016888477047",
			None,
			set[int](),
			id="a register loaded over",
		),
		pytest.param(
			"42f20001106801eb800050f8043b50f8041c88477047",
			None,
			{0x3001, 0x3011, 0x3021},
			id="a post-indexed load, then the start again",
		),
		pytest.param(
			"42f20001106801ebc000d0e90045a8477047",
			None,
			{0x3011},
			id="a load pair's second word",
		),
	],
)
def test_an_unknown_index_reaches_only_slots_in_its_arrays_section(
	code: str, callee: int | None, targets: set[int]
) -> None:
	"""The table at 0x2000 holds three handlers; another object just before it holds the fourth."""
	body = bytes.fromhex(code)
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(
				("caller", 0x1000, len(body) if callee is None else callee - 0x1000),
				*((("callee", callee, 2),) if callee is not None else ()),
				*((f"handler_{index}", 0x3000 + 0x10 * index, 2) for index in range(4)),
			),
			objects=(
				("before_table", 0x1FFC, _pointer(0x3031, 4)),
				(
					"table",
					0x2000,
					b"".join(_pointer(0x3001 + 0x10 * index, 4) for index in range(3)),
				),
			),
			sections={0x1000: body, 0x3000: bytes.fromhex("7047" + "00" * 14) * 4},
			pointer_size=4,
		)
	)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("code", "arm_code", "targets"),
	[
		pytest.param(
			"42f20006d6e90145a047a8477047", (), ({0x3011}, {0x3021}), id="a pair from a table"
		),
		pytest.param(
			"42f20006f6e80245336898477047", (), ({0x3021},), id="a pair advancing its base after"
		),
		pytest.param(
			"42f20006f6e90145336898477047", (), ({0x3011},), id="a pair advancing its base first"
		),
		pytest.param(
			"82b043f2010043f21101cde90001dde90045a84702b07047",
			(),
			({0x3011},),
			id="a pair a strd left in the frame",
		),
		pytest.param(
			"006002e3d440c6e135ff2fe11eff2fe1", ((0x1000, 0x1010),), ({0x3021},), id="an A32 pair"
		),
		pytest.param("dfe90145a84770470130000011300000", (), (set[int](),), id="a literal pair"),
	],
)
def test_a_load_pair_reads_two_consecutive_words(
	code: str, arm_code: tuple[tuple[int, int], ...], targets: tuple[set[int], ...]
) -> None:
	caller = bytes.fromhex(code)
	assert (
		tuple(
			tracked_values(site)
			for site in extract_call_sites(
				_handler_table_program(
					(("caller", 0x1000, len(caller)),), {0x1000: caller}, arm_code=arm_code
				)
			)
		)
		== targets
	)


@pytest.mark.parametrize(
	("code", "arm_code"),
	[
		pytest.param("42f200064ff00050b0fa80f39b00f35898477047", (), id="clz of a known value"),
		pytest.param(
			"42f20006042090faa0f3b3fa83f39b00f35898477047",
			(),
			id="a Thumb rbit then clz finds the lowest set bit",
		),
		pytest.param(
			"006002e30400a0e3303fffe6133f6fe10331a0e1033096e733ff2fe11eff2fe1",
			((0x1000, 0x1020),),
			id="an A32 rbit then clz finds the lowest set bit",
		),
	],
)
def test_a_bit_scan_of_a_known_value_indexes_one_entry(
	code: str, arm_code: tuple[tuple[int, int], ...]
) -> None:
	caller = bytes.fromhex(code)
	(site,) = extract_call_sites(
		_handler_table_program(
			(("caller", 0x1000, len(caller)),), {0x1000: caller}, arm_code=arm_code
		)
	)
	assert tracked_values(site) == {0x3021}


def test_rbit_of_an_unknown_value_stays_unknown() -> None:
	caller = bytes.fromhex("42f2000690faa0f39b00f35898477047")
	(site,) = extract_call_sites(
		_handler_table_program((("caller", 0x1000, len(caller)),), {0x1000: caller})
	)
	assert tracked_values(site) == set()


def _table_then_handler_program(caller: bytes) -> Program:
	"""The handler table at 0x2000, and past its section, at 0x2040, a word holding handler_3."""
	return build_program(
		Machine.EM_ARM,
		(
			("caller", 0x1000, len(caller)),
			*((f"handler_{index}", 0x3000 + 0x10 * index, 2) for index in range(4)),
		),
		objects=(
			("table", 0x2000, b"".join(_pointer(0x3001 + 0x10 * index, 4) for index in range(3))),
			("past", 0x2040, _pointer(0x3031, 4)),
		),
		sections={0x1000: caller, 0x3000: bytes.fromhex("7047" + "00" * 14) * 4},
		pointer_size=4,
	)


@pytest.mark.parametrize(
	"code",
	[
		pytest.param("42f20006b0fa80f39b00f35898477047", id="through the load's index register"),
		pytest.param("42f20005b0fa80f005eb8006336898477047", id="through an add"),
	],
)
def test_clz_of_an_unknown_value_indexes_only_its_table_section(code: str) -> None:
	(site,) = extract_call_sites(_table_then_handler_program(bytes.fromhex(code)))
	assert tracked_values(site) == {0x3001, 0x3011, 0x3021}


def test_a_known_index_past_its_base_section_still_reads_where_it_points() -> None:
	(site,) = extract_call_sites(
		_table_then_handler_program(bytes.fromhex("42f200064023f35898477047"))
	)
	assert tracked_values(site) == {0x3031}


def test_a_store_through_a_shifted_index_writes_the_word_it_names() -> None:
	writer = bytes.fromhex("42f20006022443f2310346f824307047")
	caller = bytes.fromhex("42f20806336898477047")
	program = _handler_table_program(
		(("writer", 0x1000, len(writer)), ("caller", 0x1100, len(caller))),
		{0x1000: writer, 0x1100: caller},
		writable=frozenset({0x2000}),
	)
	(site,) = (site for site in extract_call_sites(program) if site.caller_address == 0x1100)
	assert tracked_values(site) == {0x3021, 0x3031}


@pytest.mark.parametrize(
	("caller", "assumed", "targets"),
	[
		pytest.param("42f20000 0368 9847 7047", (), {0x3001, 0x5555}, id="no assumption"),
		pytest.param(
			"42f20000 0368 9847 7047",
			((0x2000, 0x2004),),
			{0x3001},
			id="the slot assumed unwritten",
		),
		pytest.param(
			"42f20000 0368 9847 7047",
			((0x2000, 0x2002),),
			{0x3001, 0x5555},
			id="a read past the assumed object",
		),
		pytest.param(
			"42f20010 0368 9847 7047",
			((0x2100, 0x2104),),
			set[int](),
			id="an assumed object without image bytes",
		),
	],
)
def test_a_load_from_an_object_assumed_unwritten_reads_its_image_value(
	caller: str, assumed: tuple[tuple[int, int], ...], targets: set[int]
) -> None:
	writer = bytes.fromhex("42f20000 45f25551 0160 7047")
	program = build_program(
		Machine.EM_ARM,
		(("writer", 0x1000, len(writer)), ("caller", 0x1100, len(bytes.fromhex(caller)))),
		objects=(("slot", 0x2000, _pointer(0x3001, 4)),),
		sections={0x1000: writer, 0x1100: bytes.fromhex(caller)},
		writable=frozenset({0x2000}),
		pointer_size=4,
	)
	(site,) = (
		site
		for site in resolve(program, assumed_unwritten=tuple(span(*pair) for pair in assumed)).sites
		if site.caller_address == 0x1100
	)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("only_tracked", "unwritten", "targets"),
	[
		pytest.param((), (), set[int](), id="no assumption, so the unknown store may write it"),
		pytest.param(
			((0x2000, 0x2004),), (), {0x3001, 0x5555}, id="the slot written only by tracked stores"
		),
		pytest.param(((0x2000, 0x2002),), (), set[int](), id="a read past the assumed bytes"),
		pytest.param(
			((0x2000, 0x2002), (0x1FF0, 0x2004)),
			(),
			{0x3001, 0x5555},
			id="overlapping assumed spans",
		),
		pytest.param((), ((0x2000, 0x2004),), {0x3001}, id="the slot assumed unwritten instead"),
	],
)
def test_a_slot_written_only_by_tracked_stores_keeps_them_past_an_unknown_store(
	only_tracked: tuple[tuple[int, int], ...],
	unwritten: tuple[tuple[int, int], ...],
	targets: set[int],
) -> None:
	writer = bytes.fromhex("42f20000 45f25551 0160 1060 7047")
	caller = bytes.fromhex("42f20000 0368 9847 7047")
	program = build_program(
		Machine.EM_ARM,
		(("writer", 0x1000, len(writer)), ("caller", 0x1100, len(caller))),
		objects=(("slot", 0x2000, _pointer(0x3001, 4)),),
		sections={0x1000: writer, 0x1100: caller},
		writable=frozenset({0x2000}),
		pointer_size=4,
	)
	(site,) = (
		site
		for site in resolve(
			program,
			assumed_unwritten=tuple(span(*pair) for pair in unwritten),
			only_tracked_writes=tuple(span(*pair) for pair in only_tracked),
		).sites
		if site.caller_address == 0x1100
	)
	assert tracked_values(site) == targets


@pytest.mark.parametrize(
	("machine", "code", "unplaced"),
	[
		pytest.param(
			Machine.EM_ARM, "81ed0001 7047", {0x1000}, id="an untracked store instruction"
		),
		pytest.param(
			Machine.EM_ARM, "0860 7047", {0x1000}, id="a store through an unknown pointer"
		),
		pytest.param(
			Machine.EM_ARM, "0860 0090 0860 7047", {0x1000, 0x1004}, id="every unknown store"
		),
		pytest.param(
			Machine.EM_ARM, "42f20001 0860 7047", set[int](), id="a store the analysis places"
		),
		pytest.param(
			Machine.EM_X86_64,
			"48894500 c3",
			{0x1000},
			id="a store through an unknown frame pointer",
		),
	],
)
def test_the_resolution_records_where_each_store_it_cannot_place_is(
	machine: Machine, code: str, unplaced: set[int]
) -> None:
	program = build_program(
		machine,
		(("writer", 0x1000, len(bytes.fromhex(code))),),
		objects=(("slot", 0x2000, bytes(4)),),
		sections={0x1000: bytes.fromhex(code)},
		writable=frozenset({0x2000}),
		pointer_size=4 if machine == Machine.EM_ARM else 8,
	)
	assert resolve(program).unplaced == unplaced


def test_a_store_derived_from_an_unescaped_object_still_writes_it_past_the_assumption() -> None:
	writer = bytes.fromhex("014b 43f82100 7047 00000020")
	caller = bytes.fromhex("014b 1b68 9847 7047 00000020")
	program = build_program(
		Machine.EM_ARM,
		(("writer", 0x1000, len(writer)), ("caller", 0x1100, len(caller))),
		objects=(("buf", 0x2000_0000, _pointer(0x3001, 4) + bytes(0x1FC)),),
		sections={0x1000: writer, 0x1100: caller},
		writable=frozenset({0x2000_0000}),
		pointer_size=4,
		data_in_code=((0x1008, 0x100C), (0x1108, 0x110C)),
	)
	resolution = resolve(program, only_tracked_writes=(span(0x2000_0000, 0x2000_0200),))
	(site,) = (site for site in resolution.sites if site.caller_address == 0x1100)
	assert (tracked_values(site), resolution.clobbered) == (
		frozenset[Address](),
		frozenset({span(0x2000_0000, 0x2000_0200)}),
	)


def test_a_cbz_decided_to_leave_the_function_leaves_the_rest_dead() -> None:
	program = build_program(
		Machine.EM_ARM,
		(("caller", 0x1000, 8),),
		sections={0x1000: bytes.fromhex("0024 14b1 9847 7047 00bf 7047")},
	)
	assert tuple(
		(site.site_address, type(site.target)) for site in extract_call_sites(program)
	) == ((0x1004, Dead),)


def test_a_site_only_a_decided_branch_leads_to_is_dead_and_one_no_branch_leads_to_unreached() -> (
	None
):
	program = build_program(
		Machine.EM_ARM,
		(("caller", 0x1000, 16),),
		sections={0x1000: bytes.fromhex("0524 0525 ac42 00d3 7047 9847 7047 9847")},
	)
	assert tuple(
		(site.site_address, type(site.target)) for site in extract_call_sites(program)
	) == ((0x100A, Dead), (0x100E, Unreached))


@pytest.mark.parametrize(
	("code", "loaded_from"),
	[
		pytest.param("48 8b 05 f9 0f 00 00ff d0", 0x2000, id="loaded"),
		pytest.param("48 8b 05 f9 0f 00 0048 89 c3ff d3", 0x2000, id="copied"),
		pytest.param("48 8b 05 f9 0f 00 0048 c7 c0 00 30 00 00ff d0", None, id="overwritten"),
		pytest.param(
			"48 8b 05 f9 0f 00 0048 85 c074 0748 8b 05 f5 0f 00 00ff d0",
			None,
			id="loaded from two slots on two paths",
		),
	],
)
def test_x86_register_site_records_the_one_slot_its_target_was_loaded_from(
	code: str, loaded_from: int | None
) -> None:
	(site,) = extract_call_sites(
		_x86(
			bytes.fromhex(code),
			objects=(
				("slot", 0x2000, _pointer(0x3000, 8)),
				("other", 0x2008, _pointer(0x3000, 8)),
			),
		)
	)
	assert site.loaded_from == loaded_from


@pytest.mark.parametrize(
	("machine", "code", "target"),
	[
		pytest.param(
			Machine.EM_X86_64,
			"b8 00 30 00 00ff d0",
			Known(values=frozenset({Address(0x3000)})),
			id="a 32-bit write zero-extends",
		),
		pytest.param(
			Machine.EM_X86_64,
			"48 c7 c0 00 30 00 00b8 00 20 00 00ff d0",
			Known(values=frozenset({Address(0x2000)})),
			id="a 32-bit write replaces the 64-bit value",
		),
		pytest.param(
			Machine.EM_X86_64,
			"48 c7 c0 00 30 00 00b0 01ff d0",
			Top(),
			id="an 8-bit write leaves the 64-bit value unknown",
		),
		pytest.param(
			Machine.EM_X86_64,
			"31 c0ff d0",
			Known(values=frozenset({Address(0)})),
			id="a 32-bit xor zeroes the 64-bit register",
		),
		pytest.param(
			Machine.EM_386,
			"b8 00 30 00 00b0 01ff d0",
			Top(),
			id="an 8-bit write leaves the 32-bit value unknown",
		),
	],
)
def test_an_x86_register_write_reaches_its_whole_register_family(
	machine: Machine, code: str, target: Known[Address] | Top
) -> None:
	(site,) = extract_call_sites(
		_program(
			machine,
			bytes.fromhex(code),
			functions=(("caller", 0x1000, len(bytes.fromhex(code))), ("target", 0x3000, 1)),
			pointer_size=8 if machine is Machine.EM_X86_64 else 4,
		)
	)
	assert site.target == target


@pytest.mark.parametrize(
	("machine", "code", "writable", "callees"),
	[
		pytest.param(Machine.EM_X86_64, "b8 00 00 00 00ff d0", False, (), id="x86-64 immediate"),
		pytest.param(Machine.EM_X86_64, "31 c0ff d0", False, (), id="x86-64 xor"),
		pytest.param(Machine.EM_386, "b8 00 00 00 00ff d0", False, (), id="i386 immediate"),
		pytest.param(Machine.EM_ARM, "00 2398 47", False, (), id="arm immediate"),
		pytest.param(
			Machine.EM_X86_64,
			"48 8b 05 f9 0f 00 00ff d0",
			False,
			(),
			id="loaded from a read-only slot",
		),
		pytest.param(
			Machine.EM_X86_64,
			"48 8b 05 f9 0f 00 00ff d0",
			True,
			(INDIRECT_CALLEE,),
			id="loaded from a writable slot",
		),
	],
)
def test_a_target_that_can_only_be_0_calls_nothing_unless_a_writable_slot_holds_it(
	machine: Machine, code: str, writable: bool, callees: tuple[str, ...]
) -> None:
	program = build_program(
		machine,
		(("caller", 0x1000, len(bytes.fromhex(code))),),
		objects=(("slot", 0x2000, bytes(8)),),
		sections={0x1000: bytes.fromhex(code)},
		writable=frozenset({0x2000}) if writable else frozenset(),
		pointer_size=8 if machine is Machine.EM_X86_64 else 4,
	)
	assert (
		tuple(
			edge.callee
			for candidates in (per_caller_candidates(program, extract_call_sites(program), ()),)
			for edge in expand_indirect_calls(
				(CallEdge(caller="caller", callee=INDIRECT_CALLEE),),
				candidates.targets_by_caller,
				candidates.fallback,
			)
		)
		== callees
	)


@pytest.mark.parametrize(
	("code", "dispatches"),
	[
		pytest.param(
			"48 c7 c0 00 30 00 00ff d0", (frozenset({Address(0x3000)}),), id="one indirect call"
		),
		pytest.param("48 c7 c0 00 30 00 00ff d0ff d0", (None, None), id="two indirect calls"),
	],
)
def test_a_dispatch_function_with_one_indirect_call_dispatches_it(
	code: str, dispatches: tuple[frozenset[Address] | None, ...]
) -> None:
	program = build_program(
		Machine.EM_X86_64,
		(("z_sys_init_run_level", 0x1000, len(bytes.fromhex(code))), ("target", 0x3000, 1)),
		sections={0x1000: bytes.fromhex(code), 0x3000: b"\xc3"},
	)
	model = RtosModel(
		name="zephyr",
		evidence=(),
		threads=(),
		trampoline=None,
		dispatches=(
			Dispatch(function="z_sys_init_run_level", targets=frozenset({Address(0x3000)})),
		),
	)
	assert tuple(site.dispatch for site in resolve(program, model).sites) == dispatches


@pytest.mark.parametrize(
	("code", "kinds"),
	[
		pytest.param(
			"48 c7 c0 00 30 00 00ff d0",
			{"z_sys_init_run_level": {"target": EdgeKind.DISPATCH}},
			id="a proven target within the dispatch",
		),
		pytest.param("48 c7 c0 00 40 00 00ff d0", {}, id="a proven target outside the dispatch"),
	],
)
def test_a_proven_dispatch_site_keeps_the_dispatchs_trust_only_within_its_entries(
	code: str, kinds: Mapping[str, Mapping[str, EdgeKind]]
) -> None:
	program = build_program(
		Machine.EM_X86_64,
		(
			("z_sys_init_run_level", 0x1000, len(bytes.fromhex(code))),
			("target", 0x3000, 1),
			("other", 0x4000, 1),
		),
		sections={0x1000: bytes.fromhex(code), 0x3000: b"\xc3", 0x4000: b"\xc3"},
	)
	resolution = resolve(
		program,
		RtosModel(
			name="zephyr",
			evidence=(),
			threads=(),
			trampoline=None,
			dispatches=(
				Dispatch(function="z_sys_init_run_level", targets=frozenset({Address(0x3000)})),
			),
		),
	)
	assert narrowed_targets(program, resolution.sites, resolution.assignments) == kinds


def test_an_x86_64_32_bit_copy_of_a_frame_address_escapes_the_frame() -> None:
	code = bytes.fromhex("48 c7 c0 00 30 00 0050 8d 44 24 08e8 ef 1f 00 0058 ff d0")
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_X86_64,
			(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
			sections={0x1000: code, 0x3000: b"\xc3"},
		)
	)
	assert isinstance(site.target, Top)


def test_an_x86_8_bit_write_drops_the_slot_its_register_was_loaded_from() -> None:
	(site,) = extract_call_sites(
		_x86(
			bytes.fromhex("48 8b 05 f9 0f 00 00b0 01ff d0"),
			objects=(("slot", 0x2000, _pointer(0x3000, 8)),),
		)
	)
	assert (site.target, site.loaded_from) == (Top(), None)


def test_x86_register_load_chain_dereferences() -> None:
	program = _x86(
		bytes.fromhex("48 8b 05 f9 0f 00 00ff d0"), objects=(("slot", 0x2000, _pointer(0x3000, 8)),)
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1007
	assert site.slot == 0x3000
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x3000)})


def test_x86_untracked_register_is_unresolved() -> None:
	program = _x86(bytes.fromhex("ff d0"))
	(site,) = extract_call_sites(program)
	assert (site.slot, site.target) == (None, Top())
	assert call_site_candidates(program, site, {}) == frozenset()


def test_x86_direct_call_in_window_clears_registers() -> None:
	program = _x86(
		bytes.fromhex("48 8b 05 f9 0f 00 00e8 00 00 00 00ff d0"),
		objects=(("slot", 0x2000, _pointer(0x3000, 8)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100C
	assert site.slot is None


def test_x86_callee_saved_register_survives_a_direct_call() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 00e8 00 00 00 00ff d3")
	program = _x86(code)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100C
	assert site.slot == 0x3000


def test_x86_32_direct_call_in_window_clears_caller_saved_registers() -> None:
	code = bytes.fromhex("b8 00 30 00 00e8 00 00 00 00ff d0")
	program = _program(
		Machine.EM_386,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100A
	assert site.slot is None


def test_x86_32_callee_saved_register_survives_a_direct_call() -> None:
	code = bytes.fromhex("bb 00 30 00 00e8 00 00 00 00ff d3")
	program = _program(
		Machine.EM_386,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100A
	assert site.slot == 0x3000


def test_x86_jump_to_the_site_carries_state() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 00eb 00ff d3")
	program = _x86(code)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1009
	assert site.slot == 0x3000


def test_x86_indirect_jump_in_window_kills_the_stream() -> None:
	code = bytes.fromhex("48 b8 00 30 00 00 00 00 00 00ff e0ff d0")
	program = _x86(code)
	jmp_site, call_site = extract_call_sites(program)
	assert jmp_site.site_address == 0x100A
	assert jmp_site.slot == 0x3000
	assert call_site.site_address == 0x100C
	assert call_site.slot is None


def test_x86_branch_before_the_window_restarts_it() -> None:
	code = b"\x90" * 11 + bytes.fromhex("48 c7 c3 00 30 00 0048 85 c074 e9ff d3")
	program = _x86(code)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1017
	assert site.slot == 0x3000


def test_x86_unresolvable_lea_clears_the_destination() -> None:
	code = bytes.fromhex("48 8d 45 f8ff d0")
	program = _x86(code)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1004
	assert site.slot is None


def test_x86_loop_back_edge_carries_state() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 0048 85 c075 0548 ff c8eb f6ff d3")
	program = _x86(code)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1011
	assert site.slot == 0x3000


def test_x86_conditional_paths_union_into_the_site_candidates() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 0048 85 c074 0748 c7 c3 00 40 00 00ff d3")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(
			("caller", 0x1000, len(code)),
			("target_a", 0x3000, 1),
			("target_b", 0x4000, 1),
		),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1013
	assert site.slot is None
	assert site.target == Known(values=frozenset({Address(0x3000), Address(0x4000)}))


def test_conflicting_paths_fall_back_to_the_resolved_union() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 0048 85 c074 0748 c7 c3 00 40 00 00ff d3")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(
			("caller", 0x1000, len(code)),
			("target_a", 0x3000, 1),
			("target_b", 0x4000, 1),
		),
	)
	resolved = (
		SlotAssignment(
			slot=Address(0x3000),
			path=("target_a",),
			candidates=frozenset({Address(0x3000)}),
			provenance=Provenance.ROM_CONSTANT,
			relocated=False,
		),
		SlotAssignment(
			slot=Address(0x4000),
			path=("target_b",),
			candidates=frozenset({Address(0x4000)}),
			provenance=Provenance.ROM_CONSTANT,
			relocated=False,
		),
	)
	assert per_caller_candidates(
		program, extract_call_sites(program), resolved
	) == CallerCandidates(
		targets_by_caller={"caller": frozenset({"target_a", "target_b"})},
		fallback=frozenset({"target_a", "target_b"}),
	)


def test_x86_conditional_branch_keeps_registers() -> None:
	program = _x86(
		bytes.fromhex("48 8b 05 f9 0f 00 0048 85 c074 02ff d0"),
		objects=(("slot", 0x2000, _pointer(0x3000, 8)),),
	)
	(site,) = extract_call_sites(program)
	assert site.slot == 0x3000


def test_x86_jmp_tail_site() -> None:
	program = _x86(
		bytes.fromhex("48 8b 05 f9 0f 00 00ff e0"), objects=(("slot", 0x2000, _pointer(0x3000, 8)),)
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1007
	assert site.slot == 0x3000


def test_x86_absolute_memory_operand() -> None:
	program = _x86(
		bytes.fromhex("ff 14 25 00 20 00 00"), objects=(("slot", 0x2000, _pointer(0x3000, 8)),)
	)
	(site,) = extract_call_sites(program)
	assert site.slot == 0x2000


def test_x86_indexed_memory_operand_is_unresolved() -> None:
	program = _x86(bytes.fromhex("ff 14 48"))
	(site,) = extract_call_sites(program)
	assert site.slot is None


def test_x86_frame_relative_operand_is_unresolved() -> None:
	program = _x86(bytes.fromhex("ff 55 f8"))
	(site,) = extract_call_sites(program)
	assert site.slot is None


def test_x86_register_to_register_move() -> None:
	program = _x86(
		bytes.fromhex("48 8b 05 f9 0f 00 0048 89 c2ff d2"),
		objects=(("slot", 0x2000, _pointer(0x3000, 8)),),
	)
	(site,) = extract_call_sites(program)
	assert site.slot == 0x3000


def test_x86_lea_then_memory_call() -> None:
	program = _x86(
		bytes.fromhex("48 8d 05 f9 0f 00 00ff 10"), objects=(("slot", 0x2000, _pointer(0x3000, 8)),)
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1007
	assert site.slot == 0x2000
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x3000)})


def test_x86_immediate_load_resolves_directly() -> None:
	program = _x86(bytes.fromhex("48 b8 00 30 00 00 00 00 00 00ff d0"))
	(site,) = extract_call_sites(program)
	assert site.slot == 0x3000
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x3000)})


def test_x86_elementwise_add_shifts_the_tracked_address() -> None:
	program = _x86(
		bytes.fromhex("48 8b 05 f9 0f 00 0048 83 c0 04ff d0"),
		objects=(("slot", 0x2000, _pointer(0x3000, 8)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100B
	assert site.slot == 0x3004
	assert call_site_candidates(program, site, {}) == frozenset()


def test_x86_elementwise_add_lands_on_a_resolvable_slot() -> None:
	program = _x86(
		bytes.fromhex("48 c7 c0 00 20 00 0048 83 c0 04ff 10"),
		objects=(("slot", 0x2004, _pointer(0x3000, 8)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100B
	assert site.slot == 0x2004
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x3000)})


def test_x86_definitions_beyond_the_former_window_resolve() -> None:
	program = _x86(
		bytes.fromhex("48 b8 00 30 00 00 00 00 00 00") + b"\x90" * 12 + bytes.fromhex("ff d0")
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1016
	assert site.slot == 0x3000
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_arm_thumb_bit_twins_are_deduplicated() -> None:
	body = bytes.fromhex("00 4b 98 47") + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(
			("caller", 0x1000, len(body)),
			("caller", 0x1001, len(body)),
			("target", 0x2000, 4),
		),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x1000
	assert site.site_address == 0x1002
	assert site.slot == 0x2000


def test_arm_thumb_bit_only_symbol_decodes_aligned() -> None:
	body = bytes.fromhex("00 4b 98 47") + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1001, len(body)), ("target", 0x2000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x1001
	assert site.site_address == 0x1002
	assert site.slot == 0x2000


def test_arm_literal_pool_load_resolves() -> None:
	body = bytes.fromhex("02 4b 98 47") + b"\x00\xbf" * 4 + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1002
	assert site.slot == 0x2000
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x2000)})


def test_arm_register_load_chain_dereferences_data() -> None:
	body = (
		bytes.fromhex("01 4b 18 68 80 4700 bf")
		+ _pointer(0x3000, 4)  # ldr r3,[pc,#4]; ldr r0,[r3]; blx r0; pool=0x3000
	)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		objects=(("slot", 0x3000, _pointer(0x2000, 4)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1004
	assert site.slot == 0x2000
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x2000)})


def test_site_slot_joins_resolved_assignments() -> None:
	body = bytes.fromhex("00 4b 98 47") + _pointer(0x3000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.slot == 0x3000
	assignment = SlotAssignment(
		slot=Address(0x3000),
		path=("holder", "run"),
		candidates=frozenset({Address(0x2000)}),
		provenance=Provenance.ROM_CONSTANT,
		relocated=False,
	)
	assert call_site_candidates(program, site, {Address(0x3000): assignment}) == frozenset(
		{Address(0x2000)}
	)


def test_arm_bx_lr_is_a_return_not_a_site() -> None:
	program = _program(
		Machine.EM_ARM, bytes.fromhex("70 47"), functions=(("caller", 0x1000, 2),), pointer_size=4
	)
	assert extract_call_sites(program) == ()


def test_arm_bx_tail_site() -> None:
	body = bytes.fromhex("00 4b 18 47") + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1002
	assert site.slot == 0x2000


def test_arm_register_moves() -> None:
	body = bytes.fromhex("01 4b 18 46 01 21 80 47") + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1006
	assert site.slot == 0x2000


def test_arm_stack_load_is_unresolved() -> None:
	program = _program(
		Machine.EM_ARM,
		bytes.fromhex("00 98 80 47"),
		functions=(("caller", 0x1000, 4),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.slot is None


def test_arm_load_with_untracked_base_is_unresolved() -> None:
	program = _program(
		Machine.EM_ARM,
		bytes.fromhex("18 68 80 47"),
		functions=(("caller", 0x1000, 4),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.slot is None


def test_arm_indexed_load_is_unresolved() -> None:
	program = _program(
		Machine.EM_ARM,
		bytes.fromhex("88 58 80 47"),
		functions=(("caller", 0x1000, 4),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.slot is None


def test_arm_callee_saved_register_survives_a_bl() -> None:
	body = bytes.fromhex("02 4c00 f0 00 f8a0 47") + b"\x00\xbf" * 2 + _pointer(0x3000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		objects=(("slot", 0x3000, _pointer(0x2000, 4)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1006
	assert site.slot == 0x3000
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x2000)})


def test_arm_direct_branch_to_the_site_carries_state() -> None:
	body = bytes.fromhex("02 4c00 e000 24a0 47") + b"\x00\xbf" * 2 + _pointer(0x3000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		objects=(("slot", 0x3000, _pointer(0x2000, 4)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1006
	assert site.slot == 0x3000
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x2000)})


def test_arm_cbz_to_the_site_joins_the_taken_state() -> None:
	body = bytes.fromhex("02 4c00 b100 24a0 47") + b"\x00\xbf" * 2 + _pointer(0x3000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		objects=(("slot", 0x3000, _pointer(0x2000, 4)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1006
	assert site.target == Known(values=frozenset({Address(0), Address(0x3000)}))


def test_arm_conditional_branch_past_the_site_keeps_fallthrough_state() -> None:
	body = bytes.fromhex("02 4c84 4201 d0a0 47") + b"\x00\xbf" * 2 + _pointer(0x3000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		objects=(("slot", 0x3000, _pointer(0x2000, 4)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1006
	assert site.slot == 0x3000
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x2000)})


def test_arm_movw_movt_pair_resolves() -> None:
	body = bytes.fromhex("41 f2 34 23c5 f2 78 6398 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x56781234, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1008
	assert site.slot == 0x56781234
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x56781234)})


def test_arm_movt_without_movw_is_unresolved() -> None:
	body = bytes.fromhex("c5 f2 78 6398 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1004
	assert site.slot is None
	assert isinstance(site.target, Top)


def test_arm_cbz_past_the_site_keeps_fallthrough_state() -> None:
	body = bytes.fromhex("02 4c0c b3a0 47") + b"\x00\xbf" * 3 + _pointer(0x3000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		objects=(("slot", 0x3000, _pointer(0x2000, 4)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1004
	assert site.slot == 0x3000
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x2000)})


def test_arm_empty_symbol_does_not_hide_its_sized_thumb_twin() -> None:
	body = bytes.fromhex("98 47 00 bf")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("stub", 0x1000, 0), ("caller", 0x1001, len(body))),
		pointer_size=4,
	)
	assert [site.site_address for site in extract_call_sites(program)] == [0x1000]


@pytest.mark.image
@pytest.mark.parametrize(
	("elf", "register_indirect_branches"),
	[
		("hello/zephyr/zephyr.elf", 23),
		("sensor-two-impl/zephyr/zephyr.elf", 38),
	],
)
def test_arm_fixture_extracts_every_register_indirect_branch(
	zephyr_fixtures: Path, elf: str, register_indirect_branches: int
) -> None:
	assert len(extract_call_sites(load(zephyr_fixtures / elf))) == register_indirect_branches


def test_arm_call_in_window_clears_registers() -> None:
	body = bytes.fromhex("00 4b 00 f0 fd ff 98 47") + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1006
	assert site.slot is None


def test_arm_elementwise_add_shifts_the_tracked_address() -> None:
	body = bytes.fromhex("01 4b 04 33 98 4700 bf") + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1004
	assert site.slot == 0x2004
	assert call_site_candidates(program, site, {}) == frozenset()


def test_chasing_self_referential_pointer_stops() -> None:
	program = _x86(
		bytes.fromhex("ff 15 fa 0f 00 00"), objects=(("self", 0x2000, _pointer(0x2000, 8)),)
	)
	(site,) = extract_call_sites(program)
	assert call_site_candidates(program, site, {}) == frozenset()


def test_skipped_bytes_in_the_window_are_ignored() -> None:
	body = bytes.fromhex("df f7 02 4b 98 47") + b"\x00\xbf" * 3 + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1004
	assert site.slot == 0x2000


def test_skipped_bytes_are_not_sites() -> None:
	body = bytes.fromhex("02 4b 98 47 df f7") + b"\x00\xbf" * 3 + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x2000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1002
	assert site.slot == 0x2000


def test_analyze_is_deterministic(fixture_elfs: dict[str, Path]) -> None:
	program = load(fixture_elfs["nopie"])
	assert extract_call_sites(program) == extract_call_sites(program)


def test_a_target_loaded_from_a_slot_the_dynamic_loader_fills_is_unknown(
	fixture_elfs: dict[str, Path],
) -> None:
	program = load(fixture_elfs["nopie"])
	assert {
		(program.functions[site.caller_address].name, site.target, site.external)
		for site in extract_call_sites(program)
		if program.functions[site.caller_address].name in {"_init", "_start"}
	} == {("_init", Top(), "__gmon_start__"), ("_start", Top(), "__libc_start_main")}


def test_function_without_code_bytes_has_no_sites() -> None:
	program = _program(Machine.EM_X86_64, b"", functions=(("bare", 0x5000, 4),))
	assert extract_call_sites(program) == ()


def test_fixture_main_sites_resolve_nopie(fixture_elfs: dict[str, Path]) -> None:
	program = load(fixture_elfs["nopie"])
	resolved = {assignment.slot: assignment for assignment in assignments(program)}
	main = next(function for function in program.functions.values() if function.name == "main")
	names = [
		{
			program.functions[address].name
			for address in call_site_candidates(program, site, resolved)
		}
		for site in extract_call_sites(program)
		if site.caller_address == main.address
	]
	assert names == [
		{"plain_target"},
		set(),
		{"driver_a_open"},
		{"driver_b_close"},
		{"undef_ptr_target"},
		{"node_fn"},
	]


@pytest.mark.parametrize("variant", ["pie", "o2", "nodebug"])
def test_fixture_main_sites_resolve_across_variants(
	fixture_elfs: dict[str, Path], variant: str
) -> None:
	program = load(fixture_elfs[variant])
	resolved = {assignment.slot: assignment for assignment in assignments(program)}
	main = next(function for function in program.functions.values() if function.name == "main")
	names = [
		{
			program.functions[address].name
			for address in call_site_candidates(program, site, resolved)
		}
		for site in extract_call_sites(program)
		if site.caller_address == main.address
	]
	assert len(names) == 6
	assert sum(not candidate_names for candidate_names in names) == 1  # bss_cb
	assert {
		"plain_target",
		"driver_a_open",
		"driver_b_close",
		"undef_ptr_target",
		"node_fn",
	} <= set().union(*names)


def test_per_caller_candidates_keeps_a_site_without_candidates_an_indirect_call(
	fixture_elfs: dict[str, Path],
) -> None:
	program = load(fixture_elfs["nopie"])
	resolved = assignments(program)
	candidates = per_caller_candidates(program, extract_call_sites(program), resolved)
	assert set(candidates.targets_by_caller) <= {
		function.name for function in program.functions.values()
	}
	# main's bss_cb site has no candidates
	assert INDIRECT_CALLEE in candidates.targets_by_caller["main"]
	assert candidates.fallback == {
		program.functions[address].name for address in address_taken(program)
	}
	assert {
		program.functions[address].name
		for assignment in resolved
		for address in assignment.candidates
	} < candidates.fallback


def test_x86_loop_merges_conditional_paths_into_a_union() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 0048 85 c074 0a48 c7 c3 00 40 00 0048 ff c975 efff d3")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("first", 0x3000, 1), ("second", 0x4000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1018
	assert site.target == Known(values=frozenset({Address(0x3000), Address(0x4000)}))
	assert call_site_candidates(program, site, {}) == frozenset({Address(0x3000), Address(0x4000)})


def test_x86_loop_carried_union_overflows_k_to_top() -> None:
	table = b"".join((0x3000 + index * 8).to_bytes(8, "little") for index in range(65))
	code = bytes.fromhex(
		"48 c7 c1 41 00 00 0048 c7 c3 00 20 00 0048 8b 0348 83 c3 0848 ff c975 f4ff d0"
	)
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
		objects=(("table", 0x2000, table),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x101A
	assert isinstance(site.target, Top)


def test_x86_top_index_over_baked_object_enumerates_its_slots() -> None:
	code = bytes.fromhex("48 c7 c3 00 20 00 0048 8b 04 cbff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("first", 0x3000, 1), ("second", 0x4000, 1)),
		objects=(("table", 0x2000, _pointer(0x3000, 8) + _pointer(0x4000, 8)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100B
	assert site.target == Known(values=frozenset({Address(0x3000), Address(0x4000)}))


def test_x86_top_index_without_an_enclosing_object_is_unresolved() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 0048 8b 04 cbff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100B
	assert isinstance(site.target, Top)


def test_x86_top_index_over_a_too_small_object_is_unresolved() -> None:
	program = Program(
		byte_order="little",
		pointer_size=8,
		machine=Machine.EM_X86_64,
		functions={
			Address(0x1000): Function(
				name="caller", address=Address(0x1000), size=15, signature=None
			),
		},
		objects={
			Address(0x2000): DataObject(
				name="short", address=Address(0x2000), size=2, type_name=None, signature=None
			)
		},
		layouts={},
		relocations=(),
		data_in_code=(),
		arm_code=(),
		sections={
			Address(0x1000): Section(
				data=bytes.fromhex("48 c7 c3 00 20 00 0048 8b 04 cbff d0"), writable=False
			)
		},
	)
	(site,) = extract_call_sites(program)
	assert isinstance(site.target, Top)


def _two_entry_table(objects: Mapping[Address, DataObject]) -> Program:
	return Program(
		byte_order="little",
		pointer_size=8,
		machine=Machine.EM_X86_64,
		functions={
			Address(0x1000): Function(
				name="caller", address=Address(0x1000), size=13, signature=None
			),
		},
		objects=objects,
		layouts={},
		relocations=(),
		data_in_code=(),
		arm_code=(),
		sections={
			Address(0x1000): Section(
				data=bytes.fromhex("48 c7 c3 00 20 00 0048 8b 04 cbff d0"), writable=False
			),
			Address(0x2000): Section(
				data=_pointer(0x3000, 8) + _pointer(0x4000, 8), writable=False
			),
		},
	)


def test_x86_top_index_ranges_over_the_enclosing_section() -> None:
	program = _two_entry_table(
		{
			Address(address): DataObject(
				name=name, address=Address(address), size=8, type_name=None, signature=None
			)
			for name, address in (("first_entry", 0x2000), ("second_entry", 0x2008))
		}
	)
	(site,) = extract_call_sites(program)
	assert site.target == Known(values=frozenset({Address(0x3000), Address(0x4000)}))


def test_x86_top_index_into_a_section_without_an_enclosing_object_is_unresolved() -> None:
	(site,) = extract_call_sites(_two_entry_table({}))
	assert isinstance(site.target, Top)


def test_x86_bss_slot_read_is_unknown() -> None:
	program = Program(
		byte_order="little",
		pointer_size=8,
		machine=Machine.EM_X86_64,
		functions={
			Address(0x1000): Function(
				name="caller", address=Address(0x1000), size=9, signature=None
			),
		},
		objects={
			Address(0x2000): DataObject(
				name="bss_slot", address=Address(0x2000), size=8, type_name=None, signature=None
			)
		},
		layouts={},
		relocations=(),
		data_in_code=(),
		arm_code=(),
		sections={
			Address(0x1000): Section(
				data=bytes.fromhex("48 8b 05 f9 0f 00 00ff d0"), writable=False
			)
		},
	)
	(site,) = extract_call_sites(program)
	assert isinstance(site.target, Top)


def test_x86_read_of_unmapped_memory_drops_the_value() -> None:
	code = bytes.fromhex("48 8b 05 f9 07 00 00ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
	)
	(site,) = extract_call_sites(program)
	assert site.target == Known(values=frozenset[Address]())


def test_x86_join_with_one_path_missing_the_register_is_top() -> None:
	code = bytes.fromhex("48 c7 c0 00 30 00 0048 85 c074 0748 c7 c3 00 40 00 00ff d3")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1013
	assert isinstance(site.target, Top)


def test_x86_join_with_the_other_path_missing_the_register_is_top() -> None:
	code = bytes.fromhex("48 c7 c0 00 30 00 0048 85 c075 0748 c7 c3 00 40 00 00ff d3")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1013
	assert isinstance(site.target, Top)


def test_x86_loop_instruction_top_out_the_counter_and_keep_values() -> None:
	code = bytes.fromhex("b9 03 00 00 0048 c7 c0 00 30 00 00e2 f8ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100E
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_stack_copy_survives_an_intervening_call() -> None:
	code = bytes.fromhex("5548 89 e548 c7 c3 00 30 00 0048 89 5d f8e8 00 00 00 0048 8b 45 f8ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1018
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_frame_slot_aliases_between_rbp_and_rsp() -> None:
	code = bytes.fromhex("5548 89 e548 c7 c3 00 30 00 0048 89 5d f848 8b 44 24 f8ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1014
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_push_pop_round_trip_carries_the_value() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 005358ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_push_immediate_pop_round_trip_carries_the_value() -> None:
	code = bytes.fromhex("68 00 30 00 0058ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_sub_rsp_keeps_frame_offsets_consistent() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 0048 83 ec 1048 89 1c 2448 8b 04 24ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_indexed_stack_read_with_a_known_index() -> None:
	code = bytes.fromhex(
		"5548 89 e548 c7 c3 00 30 00 0048 89 5d f848 c7 c3 00 40 00 0048 89 5d f0"
		"48 c7 c1 00 00 00 0048 8b 44 cd f8ff d0"
	)
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("first", 0x3000, 1), ("second", 0x4000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_indexed_stack_read_with_a_top_index_is_unresolved() -> None:
	code = bytes.fromhex(
		"5548 89 e548 c7 c3 00 30 00 0048 89 5d f848 c7 c3 00 40 00 0048 89 5d f0"
		"48 8b 44 cd f8ff d0"
	)
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("first", 0x3000, 1), ("second", 0x4000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert isinstance(site.target, Top)


def test_x86_store_at_a_top_stack_index_clears_the_frame() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 0048 89 5c 24 0848 89 04 cc48 8b 44 24 08ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert isinstance(site.target, Top)


@pytest.mark.parametrize(
	"code",
	[
		pytest.param(
			"48c7c300300000 48895c2410 48895c2418 0f29442410 488b442418 ffd0",
			id="movaps-covers-two-slots",
		),
		pytest.param(
			"4885ff 7407 488d5c2408 eb05 488d5c2410 48c7c100300000 48890b 488b442410 ffd0",
			id="one-of-two-offsets-leaves-the-other-unknown",
		),
		pytest.param("48c7c300300000 48895c2408 488344240808 488b442408 ffd0", id="add-to-memory"),
		pytest.param(
			"48c7c300300000 48895c2408 c744240c00000000 488b442408 ffd0",
			id="a-narrower-store-overlaps-the-slot",
		),
		pytest.param(
			"48c7c300300000 48895c2408 488d7c2410 f348ab 488b442408 ffd0",
			id="rep-stosq-has-no-known-extent",
		),
		pytest.param(
			"48c7c300300000 48895c2408 0fae442410 488b442408 ffd0",
			id="fxsave-has-no-known-extent",
		),
	],
)
def test_x86_store_clobbers_the_frame_slots_it_may_cover(code: str) -> None:
	body = bytes.fromhex(code)
	program = _program(
		Machine.EM_X86_64,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert isinstance(site.target, Top)


@pytest.mark.parametrize(
	("code", "candidates"),
	[
		pytest.param(
			"488916 4885ff 7409 48c7c300400000 eb07 48c7c308400000 48c7c100500000 48890b"
			"488b042508400000 ffd0",
			set[int](),
			id="one-of-two-addresses-after-an-unknown-store",
		),
		pytest.param("c604250140000000 488b042500400000 ffd0", set[int](), id="a-byte-in-the-slot"),
		pytest.param("48c7c300400000 8f03 488b03 ffd0", set[int](), id="pop-to-memory"),
		pytest.param("660f1f0400 488b042500400000 ffd0", {0x3000}, id="nop-writes-nothing"),
	],
)
def test_x86_store_to_writable_memory_clobbers_what_it_may_cover(
	code: str, candidates: set[int]
) -> None:
	body = bytes.fromhex(code)
	program = build_program(
		Machine.EM_X86_64,
		(("caller", 0x1000, len(body)), ("first", 0x3000, 1), ("second", 0x3100, 1)),
		objects=(("table", 0x4000, _pointer(0x3000, 8) + _pointer(0x3100, 8)),),
		sections={0x1000: body},
		writable=frozenset({0x4000}),
	)
	(site,) = extract_call_sites(program)
	assert site.target == _expected(candidates)


@pytest.mark.parametrize(
	("code", "candidates"),
	[
		pytest.param(
			"48c7c500400000 48c7c100310000 48894d00 488b042500400000 ffd0",
			{0x3000, 0x3100},
			id="store-through-a-known-rbp",
		),
		pytest.param("48c7c500400000 488b4508 ffd0", {0x3100}, id="load-through-a-known-rbp"),
		pytest.param("48c7c500400000 488d4508 488b00 ffd0", {0x3100}, id="lea-from-a-known-rbp"),
		pytest.param("48c7c500400000 4883c508 488b4500 ffd0", {0x3100}, id="add-to-a-known-rbp"),
		pytest.param("48c7c500400000 ff5508", {0x3100}, id="site-through-a-known-rbp"),
		pytest.param(
			"48894d00 488b042500400000 ffd0", set[int](), id="store-through-an-unknown-rbp"
		),
		pytest.param(
			"48c7c300300000 48895c2408 48894d00 488b442408 ffd0",
			set[int](),
			id="store-through-an-unknown-rbp-clears-the-frame",
		),
		pytest.param(
			"48c7c300300000 48895c2408 0fae4500 488b442408 ffd0",
			set[int](),
			id="fxsave-through-an-unknown-rbp-clears-the-frame",
		),
		pytest.param(
			"488d5c2408 4883c308 48c7c100310000 48894c2410 488b03 ffd0",
			{0x3100},
			id="add-to-an-sp-copy",
		),
	],
)
def test_x86_rbp_addresses_the_frame_only_as_an_sp_copy(code: str, candidates: set[int]) -> None:
	body = bytes.fromhex(code)
	program = build_program(
		Machine.EM_X86_64,
		(("caller", 0x1000, len(body)), ("first", 0x3000, 1), ("second", 0x3100, 1)),
		objects=(("table", 0x4000, _pointer(0x3000, 8) + _pointer(0x3100, 8)),),
		sections={0x1000: body},
		writable=frozenset({0x4000}),
	)
	(site,) = extract_call_sites(program)
	assert site.target == _expected(candidates)


def test_x86_inc_shifts_the_tracked_address() -> None:
	code = bytes.fromhex("48 c7 c0 ff 2f 00 0048 ff c0ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_xor_self_yields_zero_and_does_not_resolve() -> None:
	code = bytes.fromhex("48 31 c0ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
	)
	(site,) = extract_call_sites(program)
	assert site.slot == 0
	assert site.target == Known(values=frozenset({Address(0)}))
	assert call_site_candidates(program, site, {}) == frozenset()


def test_x86_lea_frame_offset_then_memory_site_resolves() -> None:
	code = bytes.fromhex("5548 89 e548 c7 c3 00 30 00 0048 89 5d f848 8d 45 f8ff 10")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1013
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_32_frame_relative_memory_site_has_no_slot_address() -> None:
	code = bytes.fromhex("ff 55 08")
	program = _program(
		Machine.EM_386,
		code,
		functions=(("caller", 0x1000, len(code)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1000
	assert site.slot is None
	assert isinstance(site.target, Top)


def test_arm_post_indexed_load_advances_the_base() -> None:
	body = bytes.fromhex("42 f2 00 0454 f8 04 3b98 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x3000, 4)),
		objects=(("slot", 0x2000, _pointer(0x3000, 4)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1008
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_arm_push_then_sp_post_indexed_load_resolves() -> None:
	body = bytes.fromhex("43 f2 00 0410 b45d f8 04 3b98 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x3000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100A
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_arm_mov_from_sp_then_load_through_it_resolves() -> None:
	body = bytes.fromhex("43 f2 00 0410 b468 4601 6888 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x3000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100A
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_arm_scaled_add_with_top_index_enumerates_the_object() -> None:
	body = bytes.fromhex("02 4a02 eb c3 0149 6888 47") + b"\x00\xbf" + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("second", 0x4000, 4), ("fourth", 0x6000, 4)),
		objects=(
			(
				"table",
				0x2000,
				_pointer(0x3000, 4)
				+ _pointer(0x4000, 4)
				+ _pointer(0x5000, 4)
				+ _pointer(0x6000, 4),
			),
		),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1008
	assert site.target == Known(values=frozenset({Address(0x4000), Address(0x6000)}))


def test_arm_non_lsl_shifted_add_tops_the_destination() -> None:
	body = bytes.fromhex("02 4a02 eb d3 0149 6888 47") + b"\x00\xbf" * 2 + _pointer(0x2000, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)),),
		objects=(("table", 0x2000, _pointer(0x3000, 4) + _pointer(0x4000, 4)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1008
	assert isinstance(site.target, Top)


def test_arm_three_operand_immediate_add_shifts_the_value() -> None:
	body = bytes.fromhex("03 4b03 f1 04 0188 47") + b"\x00\xbf" * 4 + _pointer(0x2FFC, 4)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x3000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1006
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_indexed_load_with_a_known_index_resolves() -> None:
	code = bytes.fromhex("48 c7 c3 00 20 00 0048 c7 c1 01 00 00 0048 8b 04 cbff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("first", 0x3000, 1), ("second", 0x4000, 1)),
		objects=(("table", 0x2000, _pointer(0x3000, 8) + _pointer(0x4000, 8)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1012
	assert site.target == Known(values=frozenset({Address(0x4000)}))


def test_x86_store_of_an_unknown_value_tops_the_slot() -> None:
	code = bytes.fromhex("5548 89 e548 89 4d f848 8b 45 f8ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100C
	assert isinstance(site.target, Top)


def test_x86_push_of_a_memory_operand_resolves() -> None:
	code = bytes.fromhex("48 c7 c0 00 20 00 00ff 3059ff d1")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
		objects=(("slot", 0x2000, _pointer(0x3000, 8)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100A
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_add_to_a_memory_operand_writes_no_registers() -> None:
	code = bytes.fromhex("48 83 05 f9 0f 00 00 04ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1008
	assert isinstance(site.target, Top)


def test_x86_inc_of_a_memory_operand_writes_no_registers() -> None:
	code = bytes.fromhex("48 ff 00ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1003
	assert isinstance(site.target, Top)


def test_arm_str_then_reload_from_the_frame_resolves() -> None:
	body = bytes.fromhex("82 b043 f2 00 0001 9001 9988 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x3000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100A
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_arm_add_from_sp_then_load_through_it_resolves() -> None:
	body = bytes.fromhex("43 f2 00 0410 b400 a909 6888 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x3000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100A
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_arm_pop_round_trip_carries_the_value() -> None:
	body = bytes.fromhex("43 f2 00 0410 b402 bc88 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x3000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1008
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_arm_unshifted_register_add_uses_scale_one() -> None:
	body = bytes.fromhex("42 f2 00 0200 2302 eb 03 0109 6888 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x3000, 4)),
		objects=(("slot", 0x2000, _pointer(0x3000, 4)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100C
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_known_index_with_a_top_base_is_unresolved() -> None:
	code = bytes.fromhex("48 c7 c1 01 00 00 0048 8b 04 cbff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100B
	assert isinstance(site.target, Top)


def test_x86_stack_slot_write_replaces_what_the_slot_held() -> None:
	table_one = b"".join((0x3000 + index * 8).to_bytes(8, "little") for index in range(33))
	table_two = b"".join((0x5000 + index * 8).to_bytes(8, "little") for index in range(32))
	code = bytes.fromhex(
		"5548 89 e548 c7 c3 00 20 00 0048 8b 04 cb48 89 45 f848 c7 c3 00 40 00 00"
		"48 8b 04 cb48 89 45 f848 8b 45 f8ff d0"
	)
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
		objects=(("table_one", 0x2000, table_one), ("table_two", 0x4000, table_two)),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1026
	assert site.target == Known(
		values=frozenset(Address(0x5000 + index * 8) for index in range(32))
	)


def test_x86_global_store_is_a_no_op_in_this_pass() -> None:
	code = bytes.fromhex("48 c7 c3 00 30 00 0048 89 0d f9 0f 00 00ff d3")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100E
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_xor_of_distinct_registers_tops_the_destination() -> None:
	code = bytes.fromhex("48 c7 c0 00 30 00 0048 31 d8ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100A
	assert isinstance(site.target, Top)


def test_arm_pointer_store_is_a_no_op_in_this_pass() -> None:
	body = bytes.fromhex("43 f2 00 0242 f2 00 0108 6090 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", 0x3000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100A
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_arm_post_indexed_store_advances_the_base() -> None:
	body = bytes.fromhex("42 f2 00 0143 f2 00 0041 f8 04 0b0a 6890 47")
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(("caller", 0x1000, len(body)), ("second", 0x4000, 4)),
		objects=(("slot", 0x2004, _pointer(0x4000, 4)),),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x100E
	assert site.target == Known(values=frozenset({Address(0x4000)}))


def _multi_program(
	machine: Machine,
	code_by_address: dict[int, bytes],
	functions: tuple[tuple[str, int, int], ...],
	objects: tuple[tuple[str, int, bytes], ...] = (),
	pointer_size: int = 8,
) -> Program:
	return build_program(
		machine,
		functions,
		objects=objects,
		sections=code_by_address,
		pointer_size=pointer_size,
	)


def test_x86_64_callee_is_seeded_from_the_caller_register_argument() -> None:
	program = _multi_program(
		Machine.EM_X86_64,
		{
			0x1000: bytes.fromhex("48 c7 c7 00 30 00 00e8 f4 0f 00 00"),
			0x2000: bytes.fromhex("ff d7"),
		},
		functions=(("caller", 0x1000, 12), ("callee", 0x2000, 2), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2000
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_32_callee_is_seeded_from_the_callers_first_stack_argument() -> None:
	program = _multi_program(
		Machine.EM_386,
		{
			0x1000: bytes.fromhex("68 00 30 00 00e8 f6 0f 00 00"),
			0x2000: bytes.fromhex("5589 e58b 45 08ff d0"),
		},
		functions=(("caller", 0x1000, 10), ("callee", 0x2000, 8), ("target", 0x3000, 1)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2000
	assert site.site_address == 0x2006
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_32_callee_is_seeded_from_the_callers_second_stack_argument() -> None:
	program = _multi_program(
		Machine.EM_386,
		{
			0x1000: bytes.fromhex("68 00 40 00 0068 00 30 00 00e8 f1 0f 00 00"),
			0x2000: bytes.fromhex("5589 e58b 45 0cff d0"),
		},
		functions=(("caller", 0x1000, 15), ("callee", 0x2000, 8), ("second", 0x4000, 1)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2000
	assert site.site_address == 0x2006
	assert site.target == Known(values=frozenset({Address(0x4000)}))


def test_arm_callee_is_seeded_from_the_caller_register_argument() -> None:
	program = _multi_program(
		Machine.EM_ARM,
		{
			0x1000: bytes.fromhex("43 f2 00 0000 f0 fc ff"),
			0x2000: bytes.fromhex("80 47"),
		},
		functions=(("caller", 0x1000, 8), ("callee", 0x2000, 2), ("target", 0x3000, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2000
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_arm_callee_known_only_by_its_thumb_symbol_is_seeded() -> None:
	program = _multi_program(
		Machine.EM_ARM,
		{
			0x1000: bytes.fromhex("43 f2 01 0000 f0 fc ff"),
			0x2000: bytes.fromhex("80 47"),
		},
		functions=(("caller", 0x1001, 8), ("callee", 0x2001, 2), ("target", 0x3001, 4)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2001
	assert site.target == Known(values=frozenset({Address(0x3001)}))


def test_seeds_propagate_along_a_call_chain() -> None:
	program = _multi_program(
		Machine.EM_X86_64,
		{
			0x1000: bytes.fromhex("48 c7 c7 00 30 00 00e8 f4 0f 00 00"),
			0x2000: bytes.fromhex("e8 fb 1f 00 00"),
			0x4000: bytes.fromhex("ff d7"),
		},
		functions=(
			("first", 0x1000, 12),
			("middle", 0x2000, 5),
			("leaf", 0x4000, 2),
			("target", 0x3000, 1),
		),
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x4000
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_callee_seed_joins_across_callers() -> None:
	program = _multi_program(
		Machine.EM_X86_64,
		{
			0x1000: bytes.fromhex("48 c7 c7 00 30 00 00e8 f4 0f 00 00"),
			0x1200: bytes.fromhex("48 c7 c7 00 40 00 00e8 f4 0d 00 00"),
			0x2000: bytes.fromhex("ff d7"),
		},
		functions=(
			("first_caller", 0x1000, 12),
			("second_caller", 0x1200, 12),
			("callee", 0x2000, 2),
			("first", 0x3000, 1),
			("second", 0x4000, 1),
		),
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2000
	assert site.target == Known(values=frozenset({Address(0x3000), Address(0x4000)}))


def test_cross_function_global_write_propagates_between_rounds() -> None:
	program = _multi_program(
		Machine.EM_X86_64,
		{
			0x1000: bytes.fromhex("48 c7 05 f5 3f 00 0000 30 00 00c3"),
			0x2000: bytes.fromhex("48 8b 05 f9 2f 00 00ff d0"),
		},
		functions=(("writer", 0x1000, 12), ("reader", 0x2000, 9), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2000
	assert site.site_address == 0x2007
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_global_write_chain_propagates_to_a_fixpoint() -> None:
	program = _multi_program(
		Machine.EM_X86_64,
		{
			0x1000: bytes.fromhex("48 c7 05 f5 0f 00 0000 30 00 00c3"),
			0x1100: bytes.fromhex("48 8b 05 f9 0e 00 0048 89 05 02 0f 00 00c3"),
			0x1200: bytes.fromhex("48 8b 05 09 0e 00 0048 89 05 12 0e 00 00c3"),
			0x1300: bytes.fromhex("48 8b 05 19 0d 00 0048 89 05 22 0d 00 00c3"),
			0x1400: bytes.fromhex("48 8b 05 29 0c 00 0048 89 05 32 0c 00 00c3"),
			0x1500: bytes.fromhex("48 8b 05 39 0b 00 00ff d0"),
		},
		functions=(
			("first", 0x1000, 12),
			("second", 0x1100, 16),
			("third", 0x1200, 16),
			("fourth", 0x1300, 16),
			("fifth", 0x1400, 16),
			("reader", 0x1500, 9),
			("target", 0x3000, 1),
		),
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x1500
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_global_write_union_overflow_is_top() -> None:
	table_one = b"".join((0x3000 + index * 8).to_bytes(8, "little") for index in range(33))
	table_two = b"".join((0x5000 + index * 8).to_bytes(8, "little") for index in range(33))
	program = _multi_program(
		Machine.EM_X86_64,
		{
			0x1000: bytes.fromhex("48 c7 c3 00 60 00 0048 8b 04 cb48 89 05 ee 0f 00 00c3"),
			0x1100: bytes.fromhex("48 c7 c3 00 70 00 0048 8b 04 cb48 89 05 ee 0e 00 00c3"),
			0x1200: bytes.fromhex("48 8b 05 f9 0d 00 00ff d0"),
		},
		functions=(
			("first_writer", 0x1000, 19),
			("second_writer", 0x1100, 19),
			("reader", 0x1200, 9),
		),
		objects=(("table_one", 0x6000, table_one), ("table_two", 0x7000, table_two)),
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x1200
	assert isinstance(site.target, Top)


def test_recursive_seeding_converges() -> None:
	program = _multi_program(
		Machine.EM_X86_64,
		{0x1000: bytes.fromhex("e8 fb ff ff ffff d7")},
		functions=(("recursive", 0x1000, 7),),
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x1000
	assert site.site_address == 0x1005
	assert isinstance(site.target, Top)


def test_x86_call_arguments_with_a_top_stack_pointer_are_top() -> None:
	code = bytes.fromhex("83 e4 f0e8 00 00 00 00ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)),),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1008
	assert isinstance(site.target, Top)


def test_x86_32_callee_seed_joins_across_callers() -> None:
	program = _multi_program(
		Machine.EM_386,
		{
			0x1000: bytes.fromhex("68 00 30 00 00e8 f6 0f 00 00"),
			0x1100: bytes.fromhex("68 00 40 00 00e8 f6 0e 00 00"),
			0x2000: bytes.fromhex("5589 e58b 45 08ff d0"),
		},
		functions=(
			("first_caller", 0x1000, 10),
			("second_caller", 0x1100, 10),
			("callee", 0x2000, 8),
			("first", 0x3000, 1),
			("second", 0x4000, 1),
		),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2000
	assert site.target == Known(values=frozenset({Address(0x3000), Address(0x4000)}))


def test_x86_64_callee_seed_overflow_is_top() -> None:
	table_one = b"".join((0x3000 + index * 8).to_bytes(8, "little") for index in range(33))
	table_two = b"".join((0x5000 + index * 8).to_bytes(8, "little") for index in range(33))
	program = _multi_program(
		Machine.EM_X86_64,
		{
			0x1000: bytes.fromhex("48 c7 c3 00 60 00 0048 8b 3c cbe8 f0 0f 00 00"),
			0x1100: bytes.fromhex("48 c7 c3 00 70 00 0048 8b 3c cbe8 f0 0e 00 00"),
			0x2000: bytes.fromhex("ff d7"),
		},
		functions=(
			("first_caller", 0x1000, 16),
			("second_caller", 0x1100, 16),
			("callee", 0x2000, 2),
		),
		objects=(("table_one", 0x6000, table_one), ("table_two", 0x7000, table_two)),
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2000
	assert isinstance(site.target, Top)


def test_x86_32_callee_seed_overflow_is_top() -> None:
	table_one = b"".join((0x3000 + index * 4).to_bytes(4, "little") for index in range(33))
	table_two = b"".join((0x5000 + index * 4).to_bytes(4, "little") for index in range(33))
	program = _multi_program(
		Machine.EM_386,
		{
			0x1000: bytes.fromhex("bb 00 60 00 008b 04 8b50e8 f2 0f 00 00"),
			0x1100: bytes.fromhex("bb 00 70 00 008b 04 8b50e8 f2 0e 00 00"),
			0x2000: bytes.fromhex("5589 e58b 45 08ff d0"),
		},
		functions=(
			("first_caller", 0x1000, 14),
			("second_caller", 0x1100, 14),
			("callee", 0x2000, 8),
		),
		objects=(("table_one", 0x6000, table_one), ("table_two", 0x7000, table_two)),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2000
	assert isinstance(site.target, Top)


def test_a_global_write_feeding_a_call_argument_grows_the_seed_late() -> None:
	program = _multi_program(
		Machine.EM_X86_64,
		{
			0x1000: bytes.fromhex("48 c7 05 f5 3f 00 0000 30 00 00c3"),
			0x1100: bytes.fromhex("48 8b 3d f9 3e 00 00e8 f4 0e 00 00"),
			0x2000: bytes.fromhex("ff d7"),
		},
		functions=(
			("writer", 0x1000, 12),
			("caller", 0x1100, 12),
			("callee", 0x2000, 2),
			("target", 0x3000, 1),
		),
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x2000
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_the_round_budget_exhausts_on_a_deep_chain() -> None:
	program = _multi_program(
		Machine.EM_X86_64,
		{
			0x1000: bytes.fromhex("48 c7 c7 00 30 00 0048 89 3d f2 0f 00 00e8 ed 00 00 00"),
			0x1100: bytes.fromhex("48 89 3d 09 0f 00 00e8 f4 00 00 00"),
			0x1200: bytes.fromhex("48 89 3d 19 0e 00 00e8 f4 00 00 00"),
			0x1300: bytes.fromhex("48 89 3d 29 0d 00 00e8 f4 00 00 00"),
			0x1400: bytes.fromhex("48 89 3d 39 0c 00 00e8 f4 00 00 00"),
			0x1500: bytes.fromhex("48 89 3d 49 0b 00 00e8 f4 00 00 00"),
			0x1600: bytes.fromhex("48 89 3d 59 0a 00 00e8 f4 00 00 00"),
			0x1700: bytes.fromhex("48 89 3d 69 09 00 00c3"),
			0x1800: bytes.fromhex("48 8b 05 79 08 00 00ff d0"),
		},
		functions=(
			("first", 0x1000, 19),
			("second", 0x1100, 12),
			("third", 0x1200, 12),
			("fourth", 0x1300, 12),
			("fifth", 0x1400, 12),
			("sixth", 0x1500, 12),
			("seventh", 0x1600, 12),
			("eighth", 0x1700, 8),
			("reader", 0x1800, 9),
			("target", 0x3000, 1),
		),
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x1800
	assert site.target == Known(values=frozenset[Address]())


def test_x86_32_tail_jump_seeds_the_callee_from_the_arguments_above_the_return_address() -> None:
	program = _multi_program(
		Machine.EM_386,
		{
			0x1000: bytes.fromhex("68 00 30 00 00e8 f6 00 00 00c3"),
			0x1100: bytes.fromhex("e9 fb 00 00 00"),
			0x1200: bytes.fromhex("5589 e58b 45 08ff d05dc3"),
		},
		functions=(
			("main", 0x1000, 11),
			("forwarder", 0x1100, 5),
			("callee", 0x1200, 10),
			("target", 0x3000, 1),
		),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.caller_address == 0x1200
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def test_x86_32_seed_is_top_where_any_caller_passes_top() -> None:
	program = _multi_program(
		Machine.EM_386,
		{
			0x1000: bytes.fromhex("5368 00 30 00 00e8 f5 0f 00 00"),
			0x1100: bytes.fromhex("68 00 40 00 0053e8 f5 0e 00 00"),
			0x2000: bytes.fromhex("5589 e58b 45 08ff d08b 45 0cff d0"),
		},
		functions=(
			("first_caller", 0x1000, 11),
			("second_caller", 0x1100, 11),
			("callee", 0x2000, 13),
			("first", 0x3000, 1),
			("second", 0x4000, 1),
		),
		pointer_size=4,
	)
	first_site, second_site = extract_call_sites(program)
	assert (first_site.site_address, second_site.site_address) == (0x2006, 0x200B)
	assert (first_site.target, second_site.target) == (Top(), Top())


def test_x86_global_store_then_load_resolves_within_the_function() -> None:
	code = bytes.fromhex("48 c7 c0 00 30 00 0048 89 05 f2 0f 00 0048 8b 05 eb 0f 00 00ff d0")
	program = _program(
		Machine.EM_X86_64,
		code,
		functions=(("caller", 0x1000, len(code)), ("target", 0x3000, 1)),
	)
	(site,) = extract_call_sites(program)
	assert site.site_address == 0x1015
	assert site.target == Known(values=frozenset({Address(0x3000)}))


def _signature_program() -> Program:
	return Program(
		byte_order="little",
		pointer_size=8,
		machine=Machine.EM_X86_64,
		functions={
			Address(0x1000): Function(
				name="caller",
				address=Address(0x1000),
				size=12,
				signature=FunctionSignature(return_type="int", parameters=("int",)),
			),
			Address(0x3000): Function(
				name="matching_one",
				address=Address(0x3000),
				size=1,
				signature=FunctionSignature(return_type="void", parameters=("int",)),
			),
			Address(0x4000): Function(
				name="matching_two",
				address=Address(0x4000),
				size=1,
				signature=FunctionSignature(return_type="void", parameters=("int",)),
			),
			Address(0x5000): Function(
				name="non_matching",
				address=Address(0x5000),
				size=1,
				signature=FunctionSignature(return_type="int", parameters=()),
			),
		},
		objects={
			Address(0x2000): DataObject(
				name="bss_slot",
				address=Address(0x2000),
				size=8,
				type_name=None,
				signature=FunctionSignature(return_type="void", parameters=("int",)),
			)
		},
		layouts={},
		relocations=(),
		data_in_code=(),
		arm_code=(),
		sections={
			Address(0x1000): Section(
				data=bytes.fromhex("48 c7 c0 00 20 00 00ff d0"), writable=False
			),
			Address(0x6000): Section(data=(0x3000).to_bytes(8, "little"), writable=False),
		},
	)


def test_matching_targets_filters_by_exact_signature() -> None:
	program = _signature_program()
	signature = FunctionSignature(return_type="void", parameters=("int",))
	assert matching_targets(program, signature) == frozenset({Address(0x3000), Address(0x4000)})
	assert matching_targets(
		program, FunctionSignature(return_type="int", parameters=())
	) == frozenset({Address(0x5000)})
	assert (
		matching_targets(program, FunctionSignature(return_type="void", parameters=()))
		== frozenset()
	)


def test_chase_of_an_unreadable_slot_narrows_to_the_address_taken_functions_of_its_signature() -> (
	None
):
	program = _signature_program()
	(site,) = extract_call_sites(program)
	narrowings = signature_narrowings(
		program, {Address(0x2000): FunctionSignature(return_type="void", parameters=("int",))}
	)
	assert site.target == Known(values=frozenset({Address(0x2000)}))
	assert call_site_candidates(program, site, {}, narrowings) == frozenset({Address(0x3000)})


def test_unreadable_memory_site_narrows_to_its_slot_signature() -> None:
	program = Program(
		byte_order="little",
		pointer_size=8,
		machine=Machine.EM_X86_64,
		functions={
			Address(0x1000): Function(
				name="caller", address=Address(0x1000), size=6, signature=None
			),
			Address(0x3000): Function(
				name="matching",
				address=Address(0x3000),
				size=1,
				signature=FunctionSignature(return_type="void", parameters=("int",)),
			),
		},
		objects={
			Address(0x2000): DataObject(
				name="bss_slot",
				address=Address(0x2000),
				size=8,
				type_name=None,
				signature=FunctionSignature(return_type="void", parameters=("int",)),
			)
		},
		layouts={},
		relocations=(),
		data_in_code=(),
		arm_code=(),
		sections={
			Address(0x1000): Section(data=bytes.fromhex("ff 15 fa 0f 00 00"), writable=False),
			Address(0x6000): Section(data=(0x3000).to_bytes(8, "little"), writable=False),
		},
	)
	(site,) = extract_call_sites(program)
	assert site.slot == 0x2000
	assert isinstance(site.target, Top)
	narrowings = signature_narrowings(
		program, {Address(0x2000): FunctionSignature(return_type="void", parameters=("int",))}
	)
	assert call_site_candidates(program, site, {}, narrowings) == frozenset({Address(0x3000)})


def _bss_slot_site_program() -> Program:
	return Program(
		byte_order="little",
		pointer_size=8,
		machine=Machine.EM_X86_64,
		functions={
			Address(0x1000): Function(
				name="caller", address=Address(0x1000), size=6, signature=None
			),
			Address(0x3000): Function(
				name="matching",
				address=Address(0x3000),
				size=1,
				signature=FunctionSignature(return_type="void", parameters=("int",)),
			),
			Address(0x4000): Function(
				name="non_matching",
				address=Address(0x4000),
				size=1,
				signature=FunctionSignature(return_type="int", parameters=()),
			),
			Address(0x5000): Function(
				name="never_stored",
				address=Address(0x5000),
				size=1,
				signature=FunctionSignature(return_type="void", parameters=("int",)),
			),
		},
		objects={
			Address(0x2000): DataObject(
				name="bss_slot",
				address=Address(0x2000),
				size=8,
				type_name="function pointer",
				signature=FunctionSignature(return_type="void", parameters=("int",)),
			)
		},
		layouts={},
		relocations=(),
		data_in_code=(),
		arm_code=(),
		sections={
			Address(0x1000): Section(data=bytes.fromhex("ff 15 fa 0f 00 00"), writable=False),
			Address(0x6000): Section(
				data=(0x4000).to_bytes(8, "little") + (0x3000).to_bytes(8, "little"),
				writable=False,
			),
		},
	)


@pytest.mark.parametrize(
	("narrow_by_signature", "expected"),
	[(False, frozenset[str]()), (True, frozenset({"matching"}))],
)
def test_report_narrows_a_bss_site_to_its_slot_signature_only_when_asked(
	narrow_by_signature: bool, expected: frozenset[str]
) -> None:
	program = _bss_slot_site_program()
	report = build_report(
		program, (), extract_call_sites(program), narrow_by_signature=narrow_by_signature
	)
	(site_report,) = report.call_sites
	assert frozenset(candidate.name for candidate in site_report.candidates) == expected


def test_stack_expansion_narrows_a_bss_site_to_its_slot_signature_only_when_asked() -> None:
	program = _bss_slot_site_program()
	sites = extract_call_sites(program)
	assert per_caller_candidates(program, sites, ()) == CallerCandidates(
		targets_by_caller={"caller": frozenset({INDIRECT_CALLEE})},
		fallback=frozenset({"matching", "non_matching"}),
	)
	assert per_caller_candidates(program, sites, (), narrow_by_signature=True) == CallerCandidates(
		targets_by_caller={"caller": frozenset({"matching"})},
		fallback=frozenset({"matching", "non_matching"}),
	)


def test_comparison_counts_a_narrowed_site_as_resolved_only_when_asked() -> None:
	program = _bss_slot_site_program()
	assert (
		build_comparison("bss.elf", program).resolved_call_sites,
		build_comparison("bss.elf", program, narrow_by_signature=True).resolved_call_sites,
	) == (0, 1)


@pytest.mark.parametrize(
	("machine", "code", "functions", "objects", "taken"),
	[
		pytest.param(
			Machine.EM_X86_64,
			"c3",
			(("caller", 0x1000, 1), ("target", 0x3000, 1)),
			(("slot", 0x2000, (0x3000).to_bytes(8, "little")),),
			{"target"},
			id="x86-64 data slot",
		),
		pytest.param(
			Machine.EM_386,
			"68 00 30 00 00",
			(("caller", 0x1000, 5), ("target", 0x3000, 1)),
			(),
			{"target"},
			id="x86 push imm32 stored in code",
		),
		pytest.param(
			Machine.EM_X86_64,
			"bf 00 30 00 00",
			(("caller", 0x1000, 5), ("target", 0x3000, 1)),
			(),
			{"target"},
			id="x86-64 mov imm32",
		),
		pytest.param(
			Machine.EM_X86_64,
			"48 8d 3d f9 1f 00 00",
			(("caller", 0x1000, 7), ("target", 0x3000, 1)),
			(),
			{"target"},
			id="x86-64 rip-relative lea",
		),
		pytest.param(
			Machine.EM_X86_64,
			"e8 fb 1f 00 00",
			(("caller", 0x1000, 5), ("target", 0x3000, 1)),
			(),
			set[str](),
			id="x86-64 call target",
		),
		pytest.param(
			Machine.EM_ARM,
			"40 f2 01 00 c0 f2 01 00",
			(("caller", 0x1001, 8), ("target", 0x10001, 2)),
			(),
			{"target"},
			id="thumb movw movt",
		),
		pytest.param(
			Machine.EM_ARM,
			"c0 f2 01 00",
			(("caller", 0x1001, 4), ("target", 0x10001, 2)),
			(),
			set[str](),
			id="thumb movt alone",
		),
		pytest.param(
			Machine.EM_ARM,
			"c4 bf 40 f2 01 00 c0 f2 01 00",
			(("caller", 0x1001, 10), ("target", 0x10001, 2)),
			(),
			{"target"},
			id="thumb predicated movw movt",
		),
		pytest.param(
			Machine.EM_ARM,
			"c8 bf 0f f2 04 00",
			(("caller", 0x1001, 6), ("target", 0x1009, 2)),
			(),
			{"target"},
			id="thumb predicated addw pc",
		),
		pytest.param(
			Machine.EM_ARM,
			"c8 bf 01 a0",
			(("caller", 0x1001, 4), ("target", 0x1009, 2)),
			(),
			{"target"},
			id="thumb predicated adr",
		),
		pytest.param(
			Machine.EM_ARM,
			"01 a0",
			(("caller", 0x1001, 2), ("target", 0x1009, 2)),
			(),
			{"target"},
			id="thumb adr",
		),
		pytest.param(
			Machine.EM_ARM,
			"0f f2 04 00",
			(("caller", 0x1001, 4), ("target", 0x1009, 2)),
			(),
			{"target"},
			id="thumb addw pc",
		),
		pytest.param(
			Machine.EM_ARM,
			"af f2 08 00",
			(("caller", 0x1001, 4), ("target", 0xFFD, 2)),
			(),
			{"target"},
			id="thumb subw pc",
		),
		pytest.param(
			Machine.EM_ARM,
			"00 f0 fe ff",
			(("caller", 0x1001, 4), ("target", 0x2001, 2)),
			(),
			set[str](),
			id="thumb bl target",
		),
	],
)
def test_address_taken_finds_stored_and_computed_function_addresses(
	machine: Machine,
	code: str,
	functions: tuple[tuple[str, int, int], ...],
	objects: tuple[tuple[str, int, bytes], ...],
	taken: set[str],
) -> None:
	program = _program(
		machine,
		bytes.fromhex(code),
		functions=functions,
		objects=objects,
		pointer_size=8 if machine == Machine.EM_X86_64 else 4,
	)
	assert {program.functions[address].name for address in address_taken(program)} == taken


def test_address_taken_finds_a_function_above_64_kib_only_a_predicated_movw_movt_pair_builds(
	tmp_path: Path,
) -> None:
	source = tmp_path / "far.c"
	source.write_text(
		"[[gnu::used, gnu::noinline]] void pad(void) {\n"
		'\t__asm__ volatile(".space 70000");\n'
		"}\n\n" + (FIXTURES / "reproducers" / "code_address_callback.c").read_text()
	)
	program = load(
		build_cortex_m3(
			(source,),
			tmp_path / "far.elf",
			"-O2",
			"-mslow-flash-data",
			"-fno-toplevel-reorder",
		)
	)
	(deep,) = (
		address for address, function in program.functions.items() if function.name == "deep"
	)
	assert (deep > 0xFFFF, program.link_references, deep in address_taken(program)) == (
		True,
		(),
		True,
	)


@pytest.mark.image
@pytest.mark.parametrize(
	"elf",
	[
		"hello/zephyr/zephyr.elf",
		"sensor-two-impl/zephyr/zephyr.elf",
		"counter-su/zephyr/zephyr.exe",
	],
)
def test_every_function_a_site_candidate_names_is_address_taken(
	zephyr_fixtures: Path, elf: str
) -> None:
	program = load(zephyr_fixtures / elf)
	taken = address_taken(program)
	assert [
		program.functions[address].name
		for site in extract_call_sites(program)
		for address in tracked_values(site)
		if address in program.functions and address not in taken
	] == []


@pytest.mark.parametrize(
	("machine", "code", "target", "candidates"),
	[
		pytest.param(
			Machine.EM_ARM,
			"42f20004 c0f20004 abbe a047",
			0x2000,
			{0x2000},
			id="thumb-bkpt-keeps-r4",
		),
		pytest.param(
			Machine.EM_ARM, "42f20004 c0f20004 03df a047", 0x2000, {0x2000}, id="thumb-svc-keeps-r4"
		),
		pytest.param(
			Machine.EM_ARM,
			"42f20000 c0f20000 abbe 8047",
			0x2000,
			set[int](),
			id="thumb-bkpt-clobbers-r0",
		),
		pytest.param(
			Machine.EM_ARM,
			"42f20004 c0f20004 00de a047",
			0x2000,
			Unreached(),
			id="thumb-udf-is-terminal",
		),
		pytest.param(
			Machine.EM_X86_64, "48c7c300300000 cc ffd3", 0x3000, {0x3000}, id="x86-int3-keeps-rbx"
		),
		pytest.param(
			Machine.EM_X86_64,
			"48c7c300300000 0f05 ffd3",
			0x3000,
			{0x3000},
			id="x86-syscall-keeps-rbx",
		),
		pytest.param(
			Machine.EM_X86_64, "48c7c300300000 cd80 ffd3", 0x3000, {0x3000}, id="x86-int-keeps-rbx"
		),
		pytest.param(
			Machine.EM_X86_64, "48c7c300300000 f4 ffd3", 0x3000, {0x3000}, id="x86-hlt-keeps-rbx"
		),
		pytest.param(
			Machine.EM_X86_64,
			"48c7c000300000 cc ffd0",
			0x3000,
			set[int](),
			id="x86-int3-clobbers-rax",
		),
		pytest.param(
			Machine.EM_X86_64,
			"48c7c300300000 0f0b ffd3",
			0x3000,
			Unreached(),
			id="x86-ud2-is-terminal",
		),
	],
)
def test_a_returning_trap_falls_through_and_clobbers_caller_saved_registers(
	machine: Machine, code: str, target: int, candidates: set[int] | Unreached
) -> None:
	body = bytes.fromhex(code)
	program = _program(
		machine,
		body,
		functions=(("caller", 0x1000, len(body)), ("target", target, 4)),
		pointer_size=4 if machine == Machine.EM_ARM else 8,
	)
	(site,) = extract_call_sites(program)
	assert site.target == _expected(candidates)


@pytest.mark.parametrize(
	("code", "candidates"),
	[
		pytest.param(
			"42f20003 0193 43f20002 0128 c8bf 0192 019b 9847",
			{0x2000, 0x3000},
			id="strgt-joins-the-slot",
		),
		pytest.param(
			"42f20003 0128 c8bf 43f20003 9847", {0x2000, 0x3000}, id="movwgt-joins-the-register"
		),
		pytest.param("42f20002 43f20003 cde90223 039c a047", {0x3000}, id="strd-writes-two-words"),
		pytest.param(
			"6846 43f20001 45f20002 06c0 50f8043c 9847", {0x5000}, id="stm-writes-and-advances"
		),
		pytest.param("42f20003 0193 8df80530 019c a047", set[int](), id="strb-overlaps-the-slot"),
		pytest.param(
			"42f20003 4df80c3c 2ded020b 5df8044c a047", {0x2000}, id="vpush-moves-sp-past-the-slot"
		),
		pytest.param(
			"6846 42f20003 0093 a0ec020b 009c a047", set[int](), id="vstmia-covers-the-slot"
		),
		pytest.param("42f20002 6946 41e80032 9047", set[int](), id="strex-writes-its-status"),
		pytest.param("42f20003 0093 80ed0021 009c a047", set[int](), id="stc-has-no-known-extent"),
	],
)
def test_thumb_store_writes_the_words_it_covers(code: str, candidates: set[int]) -> None:
	body = bytes.fromhex(code)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(
			("caller", 0x1000, len(body)),
			("first", 0x2000, 4),
			("second", 0x3000, 4),
			("third", 0x5000, 4),
		),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.target == _expected(candidates)


@pytest.mark.parametrize(
	("code", "targets"),
	[
		pytest.param(
			"052001b543f201030093009b984701bd",
			{0x3001},
			id="a store to one slot replaces what it held",
		),
		pytest.param(
			"052003b56a46002918bf01aa43f201031360009b984703bd",
			{5, 0x3001},
			id="a store to one of two slots keeps both",
		),
	],
)
def test_a_frame_store_replaces_a_slot_only_when_it_must_write_it(
	code: str, targets: set[int]
) -> None:
	body = bytes.fromhex(code)
	(site,) = extract_call_sites(
		build_program(
			Machine.EM_ARM,
			(("caller", 0x1000, len(body)), ("target", 0x3000, 2)),
			sections={0x1000: body, 0x3000: bytes.fromhex("7047")},
			pointer_size=4,
		)
	)
	assert tracked_values(site) == targets


def _thumb_slot_program(sections: Mapping[int, bytes]) -> Program:
	return build_program(
		Machine.EM_ARM,
		(
			*((f"code_{address:x}", address, len(code)) for address, code in sections.items()),
			("first", 0x2000, 4),
			("second", 0x3000, 4),
		),
		objects=(("slot", 0x4000, _pointer(0x2000, 4)),),
		sections=sections,
		writable=frozenset({0x4000}),
		pointer_size=4,
	)


def test_thumb_predicated_store_reaches_other_readers() -> None:
	program = _thumb_slot_program(
		{
			0x1000: bytes.fromhex("44f20001 43f20002 0128 c8bf 0a60 7047"),
			0x1100: bytes.fromhex("44f20001 0b68 9847"),
		}
	)
	(site,) = extract_call_sites(program)
	assert site.target == Known(values=frozenset({Address(0x2000), Address(0x3000)}))


def test_thumb_predicated_store_after_an_unknown_store_is_unknown() -> None:
	program = _thumb_slot_program(
		{0x1000: bytes.fromhex("2c60 44f20001 43f20002 0128 c8bf 0a60 0b68 9847")}
	)
	(site,) = extract_call_sites(program)
	assert isinstance(site.target, Top)


@pytest.mark.parametrize(
	("code", "callee", "candidates"),
	[
		pytest.param("42f20003019300f002f8019b98477047", 0xE, {0x2000}, id="kept-without-escape"),
		pytest.param(
			"42f20003 0193 6846 00f002f8 019b 9847 7047", 0x10, set[int](), id="passed-in-r0"
		),
		pytest.param(
			"6946 44f20002 1160 42f20003 0193 00f002f8 019b 9847 7047",
			0x16,
			set[int](),
			id="stored-to-a-global",
		),
		pytest.param(
			"0028 00d0 6946 42f20003 0193 00f002f8 019b 9847 7047",
			0x14,
			set[int](),
			id="lost-in-a-join",
		),
		pytest.param(
			"6c46 44f00100 42f20003 0193 00f002f8 019b 9847 7047",
			0x14,
			set[int](),
			id="derived-by-orr",
		),
		pytest.param(
			"6c46 2578 42f20003 0193 00f002f8 019b 9847 7047",
			0x12,
			{0x2000},
			id="kept-after-a-byte-load-through-it",
		),
		pytest.param(
			"0deb0100 42f20003 0193 00f002f8 019b 9847 7047",
			0x12,
			set[int](),
			id="indexed-by-add",
		),
		pytest.param(
			"6c46 201d 42f20003 0193 00f002f8 019b 9847 7047",
			0x12,
			set[int](),
			id="offset-by-adds-from-a-copy",
		),
		pytest.param(
			"6c46 a01e 42f20003 0193 00f002f8 019b 9847 7047",
			0x12,
			set[int](),
			id="offset-by-subs-from-a-copy",
		),
		pytest.param(
			"6c46 44f00100 42f20003 0193 2a60 019b 9847",
			0x12,
			set[int](),
			id="unknown-store-after-an-escape",
		),
		pytest.param(
			"42f20003 0193 2a60 019b 9847", 0xC, {0x2000}, id="unknown-store-without-escape"
		),
	],
)
def test_thumb_frame_survives_calls_and_unknown_stores_until_its_address_escapes(
	code: str, callee: int, candidates: set[int]
) -> None:
	body = bytes.fromhex(code)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(
			("caller", 0x1000, callee),
			*((("callee", 0x1000 + callee, len(body) - callee),) if callee < len(body) else ()),
			("first", 0x2000, 4),
		),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.target == _expected(candidates)


def test_thumb_call_forgets_the_writes_on_its_path() -> None:
	body = bytes.fromhex("44f20004 42f20003 2360 00f002f8 2368 9847 44f20001 43f20002 0a60 7047")
	program = build_program(
		Machine.EM_ARM,
		(
			("global_case", 0x1000, 0x12),
			("install", 0x1012, len(body) - 0x12),
			("a", 0x2000, 4),
			("b", 0x3000, 4),
			("baked", 0x5000, 4),
		),
		objects=(("handler", 0x4000, _pointer(0x5000, 4)),),
		sections={0x1000: body},
		writable=frozenset({0x4000}),
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.target == Known(
		values=frozenset({Address(0x2000), Address(0x3000), Address(0x5000)})
	)


def test_thumb_trap_leaves_the_writes_before_it_in_the_summary() -> None:
	program = _thumb_slot_program(
		{
			0x1000: bytes.fromhex("44f20001 43f20002 0a60 00df 7047"),
			0x1100: bytes.fromhex("44f20001 0b68 9847"),
		}
	)
	(site,) = extract_call_sites(program)
	assert site.target == Known(values=frozenset({Address(0x2000), Address(0x3000)}))


@pytest.mark.parametrize(
	("code", "callee"),
	[
		pytest.param(
			"48c7c100300000 48894c2408 488d7c2410 e807000000 488b442408 ffd0 c3",
			0x1D,
			id="passed-in-rdi",
		),
		pytest.param(
			"48c7c100300000 48894c2408 488d442410 50 e807000000 488b442410 ffd0 c3",
			0x1E,
			id="pushed",
		),
		pytest.param(
			"488d442410 48c7c300400000 480103 48c7c100300000 48894c2408 e807000000 488b442408"
			"ffd0 c3",
			0x27,
			id="added-to-memory",
		),
	],
)
def test_x86_call_clears_the_frame_after_its_address_escapes(code: str, callee: int) -> None:
	body = bytes.fromhex(code)
	program = _program(
		Machine.EM_X86_64,
		body,
		functions=(
			("caller", 0x1000, callee),
			("callee", 0x1000 + callee, len(body) - callee),
			("target", 0x3000, 1),
		),
	)
	(site,) = extract_call_sites(program)
	assert isinstance(site.target, Top)


def _hook_program(
	machine: Machine, code: bytes, *, writable: bool, pointer_size: int, escaped: bool = False
) -> Program:
	return Program(
		byte_order="little",
		pointer_size=pointer_size,
		machine=Machine(machine),
		functions={
			Address(address): Function(
				name=name, address=Address(address), size=size, signature=None
			)
			for name, address, size in (
				("code", 0x1000, len(code)),
				("a", 0x2000, 4),
				("b", 0x3000, 4),
			)
		},
		objects={
			Address(0x4000): DataObject(
				name="hook",
				address=Address(0x4000),
				size=pointer_size,
				type_name=FUNCTION_POINTER,
				signature=None,
			)
		},
		layouts={},
		relocations=(),
		data_in_code=(),
		arm_code=(),
		sections={
			Address(0x1000): Section(data=code, writable=False),
			Address(0x4000): Section(data=_pointer(0x2000, pointer_size), writable=writable),
			**(
				{Address(0x5000): Section(data=_pointer(0x4000, pointer_size), writable=False)}
				if escaped
				else {}
			),
		},
	)


@pytest.mark.parametrize(
	("code", "candidates"),
	[
		pytest.param("44f20001 43f20002 0a60 7047", {0x2000, 0x3000}, id="a-stored-function"),
		pytest.param("44f20001 40f20002 0a60 7047", {0x2000}, id="a-stored-null"),
		pytest.param("44f20001 45f20002 0a60 7047", None, id="a-stored-non-function"),
	],
)
def test_ram_initializer_holds_what_the_program_stores_to_its_slot(
	code: str, candidates: set[int] | None
) -> None:
	program = _hook_program(Machine.EM_ARM, bytes.fromhex(code), writable=True, pointer_size=4)
	resolved = resolve(program).assignments
	assert {
		assignment.slot: (assignment.provenance, assignment.candidates) for assignment in resolved
	} == (
		{
			Address(0x4000): (
				Provenance.RAM_INITIALIZER,
				frozenset(Address(address) for address in candidates),
			)
		}
		if candidates is not None
		else {}
	)
	assert (
		slot_counts(
			resolved, unresolved_slots(program, resolved), null_slots(program, resolved)
		).total_slots
		== 1
	)


def _hook_table(code: Mapping[int, str]) -> Program:
	"""``hooks`` starts with a pointer to ``a`` and has more slots than the analysis enumerates."""
	return build_program(
		Machine.EM_ARM,
		(
			*(
				(f"code_{address:x}", address, len(bytes.fromhex(body)))
				for address, body in code.items()
			),
			("a", 0x2000, 2),
			("b", 0x3000, 2),
		),
		objects=(("hooks", 0x4000, _pointer(0x2000, 4) + bytes(0x200)),),
		sections={
			**{address: bytes.fromhex(body) for address, body in code.items()},
			0x2000: bytes.fromhex("7047"),
			0x3000: bytes.fromhex("7047"),
		},
		writable=frozenset({0x4000}),
		pointer_size=4,
	)


def test_a_hook_no_store_reaches_reads_its_initializer() -> None:
	"""``movw r3, #0x4000; ldr r3, [r3]; blx r3``."""
	(site,) = extract_call_sites(_hook_table({0x1000: "44f200031b6898477047"}))
	assert site.target == Known(values=frozenset({Address(0x2000)}))


@pytest.mark.parametrize(
	"code",
	[
		pytest.param({0x1000: "44f2000343f821001b6898477047"}, id="in-the-same-function"),
		pytest.param(
			{0x1000: "10b500f07df844f200031b68984710bd", 0x1100: "44f2000343f821007047"},
			id="in-a-callee",
		),
	],
)
def test_a_store_the_analysis_cant_place_clobbers_the_object_its_address_came_from(
	code: Mapping[int, str],
) -> None:
	"""``movw r3, #0x4000; str.w r0, [r3, r1, lsl #2]`` writes ``hooks[i]`` for an ``i`` the
	analysis doesn't know, past the slots it enumerates; then ``ldr r3, [r3]; blx r3``."""
	(site,) = extract_call_sites(_hook_table(code))
	assert isinstance(site.target, Top)


@pytest.mark.parametrize(
	("writable", "escaped", "candidates"),
	[
		pytest.param(True, True, set[int](), id="escaped-ram-initializer-is-unresolved"),
		pytest.param(True, False, {0x2000}, id="unescaped-ram-initializer-keeps-its-value"),
		pytest.param(False, True, {0x2000}, id="rom-constant-keeps-its-value"),
	],
)
def test_unknown_store_unresolves_only_escaped_writable_slots(
	writable: bool, escaped: bool, candidates: set[int]
) -> None:
	program = _hook_program(
		Machine.EM_ARM,
		bytes.fromhex("2c60 7047"),
		writable=writable,
		pointer_size=4,
		escaped=escaped,
	)
	resolved = resolve(program).assignments
	assert {candidate for assignment in resolved for candidate in assignment.candidates} == {
		Address(address) for address in candidates
	}
	assert (
		slot_counts(
			resolved, unresolved_slots(program, resolved), null_slots(program, resolved)
		).total_slots
		== 1
	)


@pytest.mark.parametrize(
	("writable", "candidates"),
	[
		pytest.param(True, set[int](), id="writable-slot-is-not-read"),
		pytest.param(False, {0x2000}, id="read-only-slot-is-read"),
	],
)
def test_chasing_a_slot_reads_its_image_value_only_when_read_only(
	writable: bool, candidates: set[int]
) -> None:
	program = _hook_program(
		Machine.EM_ARM, bytes.fromhex("7047"), writable=writable, pointer_size=4
	)
	site = CallSite(
		caller_address=Address(0x1000),
		site_address=Address(0x1000),
		slot=None,
		target=Known(values=frozenset({Address(0x4000)})),
	)
	assert call_site_candidates(program, site, {}) == frozenset(
		Address(address) for address in candidates
	)


def test_site_through_an_unresolved_slot_keeps_its_member_path() -> None:
	program = _hook_program(
		Machine.EM_X86_64, bytes.fromhex("488916 ff142500400000"), writable=True, pointer_size=8
	)
	resolution = resolve(program)
	(site,) = build_report(program, resolution.assignments, resolution.sites).call_sites
	assert site.member_path == "hook"
	assert site.candidates == ()


@pytest.mark.parametrize(
	("code", "callee", "sites"),
	[
		pytest.param("42f20003 0128 c8bf 9847 7047", None, [{0x2000}], id="blxgt-is-a-site"),
		pytest.param(
			"42f20003 43f20004 0028 18bf 1847 a047",
			None,
			[{0x2000}, {0x3000}],
			id="bxne-is-a-site-and-falls-through",
		),
		pytest.param(
			"42f20000 0129 c8bf 00f001f8 8047 7047", 0xE, [set[int]()], id="blgt-clobbers-r0"
		),
		pytest.param("42f20003 0028 18bf 7047 9847", None, [{0x2000}], id="bxne-lr-falls-through"),
		pytest.param(
			"10b5 42f20003 0028 18bf 10bd 9847", None, [{0x2000}], id="popne-pc-falls-through"
		),
	],
)
def test_thumb_predicated_transfer_also_falls_through(
	code: str, callee: int | None, sites: list[set[int]]
) -> None:
	body = bytes.fromhex(code)
	caller_size = callee if callee is not None else len(body)
	program = _program(
		Machine.EM_ARM,
		body,
		functions=(
			("caller", 0x1000, caller_size),
			*((("callee", 0x1000 + caller_size, len(body) - caller_size),) if callee else ()),
			("first", 0x2000, 4),
			("second", 0x3000, 4),
		),
		pointer_size=4,
	)
	assert [
		candidates
		for _, candidates in sorted(
			(site.site_address, site.target) for site in extract_call_sites(program)
		)
	] == [_expected(expected) for expected in sites]


@pytest.mark.parametrize(
	("code", "candidates"),
	[
		pytest.param("44f20004 54f8043f 6568 a847", {0x5000}, id="ldr-advances-its-base"),
		pytest.param("42f20003 4df8083d 009c a047", {0x2000}, id="str-advances-sp"),
	],
)
def test_thumb_pre_indexed_writeback_advances_the_base(code: str, candidates: set[int]) -> None:
	body = bytes.fromhex(code)
	program = build_program(
		Machine.EM_ARM,
		(("caller", 0x1000, len(body)), ("a", 0x2000, 4), ("b", 0x3000, 4), ("c", 0x5000, 4)),
		objects=(
			("table", 0x4000, _pointer(0x2000, 4) + _pointer(0x3000, 4) + _pointer(0x5000, 4)),
		),
		sections={0x1000: body},
		pointer_size=4,
	)
	(site,) = extract_call_sites(program)
	assert site.target == _expected(candidates)


@pytest.mark.parametrize(
	("data_in_code", "sites"),
	[
		pytest.param(((0x1008, 0x100C),), [{0x2000}], id="a-marked-literal-is-not-decoded"),
		pytest.param((), [{0x2000}, Unreached()], id="an-unmarked-literal-decodes-as-blx"),
	],
)
def test_thumb_data_in_code_is_not_decoded(
	data_in_code: tuple[tuple[int, int], ...], sites: list[set[int] | Unreached]
) -> None:
	body = bytes.fromhex("42f20003 9847 7047 90470000")
	program = build_program(
		Machine.EM_ARM,
		(("caller", 0x1000, len(body)), ("first", 0x2000, 4)),
		sections={0x1000: body},
		pointer_size=4,
		data_in_code=data_in_code,
	)
	assert [
		candidates
		for _, candidates in sorted(
			(site.site_address, site.target) for site in extract_call_sites(program)
		)
	] == [_expected(expected) for expected in sites]


def _thumb_dispatch_program(code: str, data_in_code: tuple[tuple[int, int], ...] = ()) -> Program:
	body = bytes.fromhex(code)
	return build_program(
		Machine.EM_ARM,
		(
			("caller", 0x1000, len(body)),
			*((f"case_{address:x}", address, 4) for address in (0x2000, 0x3000, 0x5000, 0x6000)),
		),
		objects=(("table", 0x4000, _pointer(0x2000, 4) + _pointer(0x3000, 4)),),
		sections={0x1000: body},
		pointer_size=4,
		data_in_code=data_in_code,
	)


_TBB: Final = "02280cd8dfe800f00205080042f2000307e043f2000304e045f2000301e046f2000398477047"


@pytest.mark.parametrize(
	("code", "data_in_code"),
	[
		pytest.param(_TBB, (), id="tbb"),
		pytest.param(_TBB, ((0x1008, 0x100C),), id="tbb-with-a-marked-table"),
		pytest.param(
			"02280dd8dfe810f003000600090042f2000307e043f2000304e045f2000301e046f2000398477047",
			(),
			id="tbh",
		),
		pytest.param(
			"022812d801a252f820f000bf191000001f1000002510000042f2000307e043f2000304e045f2000301e0"
			"46f200039847704700bf",
			(),
			id="adr-and-ldr-pc",
		),
		pytest.param(
			"02280bd807a252f820f042f2000307e043f2000304e045f2000301e046f20003984770470b100000"
			"1110000017100000",
			(),
			id="a-table-after-the-cases",
		),
		pytest.param(
			"08a202280ad852f820f042f2000307e043f2000304e045f2000301e046f20003984770470b100000"
			"1110000017100000",
			(),
			id="adr-before-the-bound",
		),
	],
)
def test_thumb_bounded_dispatch_reaches_every_case(
	code: str, data_in_code: tuple[tuple[int, int], ...]
) -> None:
	(site,) = extract_call_sites(_thumb_dispatch_program(code, data_in_code))
	assert site.target == Known(
		values=frozenset(Address(address) for address in (0x2000, 0x3000, 0x5000, 0x6000))
	)


@pytest.mark.parametrize(
	"code",
	[
		pytest.param(
			"002901d002280cd8dfe800f00205080042f2000307e043f2000304e045f2000301e046f2000398477047",
			id="a-branch-into-the-dispatch-bypasses-the-bound",
		),
		pytest.param(
			"00290cd0dfe800f00205080042f2000307e043f2000304e045f2000301e046f2000398477047",
			id="no-bound",
		),
		pytest.param(
			"002906d0874442f2000304e043f2000301e046f2000398477047", id="add-pc-has-no-table"
		),
		pytest.param(
			"022809d8874442f2000307e043f2000304e045f2000301e046f2000398477047",
			id="add-pc-after-a-bound",
		),
		pytest.param(
			"dfe800f0000042f2000304e043f2000301e046f2000398477047", id="dispatch-before-any-guard"
		),
		pytest.param(
			"c82808d8dfe800f0010342f2000304e043f2000301e046f2000398477047",
			id="table-past-the-section",
		),
		pytest.param(
			"012808d8dfe800f07f7f42f2000304e043f2000301e046f2000398477047",
			id="targets-outside-the-function",
		),
		pytest.param(
			"012808d80a4652f820f042f2000304e043f2000301e046f2000398477047",
			id="ldr-pc-without-adr",
		),
		pytest.param(
			"02280cd8dfe800f00305080042f2000307e043f2000304e045f2000301e046f2000398477047",
			id="a-target-inside-an-instruction",
		),
	],
)
def test_thumb_unbounded_dispatch_reaches_every_block(code: str) -> None:
	sites = [
		site
		for site in extract_call_sites(_thumb_dispatch_program(code))
		if isinstance(site.target, Known)
	]
	assert sites == []


@pytest.mark.parametrize(
	("code", "candidates"),
	[
		pytest.param("00b5 42f20003 5df804fb 9847", Unreached(), id="ldr-pc-from-sp-returns"),
		pytest.param("42f20003 f746 9847", Unreached(), id="mov-pc-lr-returns"),
		pytest.param("42f20003 9f46", {0x2000}, id="mov-pc-is-a-site"),
		pytest.param("44f20003 d3f804f0", {0x3000}, id="ldr-pc-is-a-site"),
	],
)
def test_thumb_pc_write_is_a_return_or_a_site(code: str, candidates: set[int] | Unreached) -> None:
	(site,) = extract_call_sites(_thumb_dispatch_program(code))
	assert site.target == _expected(candidates)


@pytest.mark.parametrize(
	("arm_code", "sites"),
	[
		pytest.param(((0x1000, 0x1008),), [{0x2000}], id="a32-reads-pc-plus-eight"),
		pytest.param((), [], id="unmarked-decodes-as-thumb"),
	],
)
def test_a32_code_decodes_only_inside_its_mapping_span(
	arm_code: tuple[tuple[int, int], ...], sites: list[set[int]]
) -> None:
	body = a32("e59f3000 e12fff33") + _pointer(0x2000, 4)
	program = build_program(
		Machine.EM_ARM,
		(("caller", 0x1000, len(body)), ("a", 0x2000, 4), ("b", 0x3000, 4)),
		sections={0x1000: body},
		pointer_size=4,
		data_in_code=((0x1008, 0x100C),),
		arm_code=arm_code,
	)
	assert [site.target for site in extract_call_sites(program)] == [
		_expected(expected) for expected in sites
	]


def test_a32_and_thumb_functions_each_decode_in_their_own_set() -> None:
	body = (
		a32("e59f3000 e12fff33")
		+ _pointer(0x3001, 4)
		+ bytes.fromhex("004b 9847")
		+ _pointer(0x2000, 4)
	)
	program = build_program(
		Machine.EM_ARM,
		(
			("arm_caller", 0x1000, 0xC),
			("thumb_caller", 0x100D, 8),
			("a", 0x2000, 4),
			("b", 0x3001, 4),
		),
		sections={0x1000: body},
		pointer_size=4,
		data_in_code=((0x1008, 0x100C), (0x1010, 0x1014)),
		arm_code=((0x1000, 0x1008),),
	)
	assert sorted((site.site_address, site.target) for site in extract_call_sites(program)) == [
		(Address(0x1004), Known(values=frozenset({Address(0x3001)}))),
		(Address(0x100E), Known(values=frozenset({Address(0x2000)}))),
	]


def test_a32_pc_relative_load_with_an_index_is_unknown() -> None:
	body = a32("e79f3102 e12fff33") + _pointer(0x2000, 4)
	program = build_program(
		Machine.EM_ARM,
		(("caller", 0x1000, len(body)), ("a", 0x2000, 4)),
		sections={0x1000: body},
		pointer_size=4,
		data_in_code=((0x1008, 0x100C),),
		arm_code=((0x1000, 0x1008),),
	)
	(site,) = extract_call_sites(program)
	assert isinstance(site.target, Top)


@pytest.mark.parametrize(
	("restore", "candidates"),
	[
		pytest.param("e24dd000", {0x2000}, id="from-sp"),
		pytest.param("e28db004 e24bd004", {0x2000}, id="from-an-sp-copy"),
		pytest.param("e24bd000", set[int](), id="from-an-unknown-register"),
	],
)
def test_a32_sp_rebuilt_from_a_register_keeps_the_frame_only_when_it_is_an_sp_copy(
	restore: str, candidates: set[int]
) -> None:
	body = a32(f"e3a03a02 e58d3000 {restore} e59d3000 e12fff33")
	program = build_program(
		Machine.EM_ARM,
		(("caller", 0x1000, len(body)), ("a", 0x2000, 4)),
		sections={0x1000: body},
		pointer_size=4,
		arm_code=((0x1000, 0x1000 + len(body)),),
	)
	(site,) = extract_call_sites(program)
	assert site.target == _expected(candidates)


@pytest.mark.parametrize(
	("caller", "body", "targets", "arm_code"),
	[
		pytest.param(
			0x1000, a32("e28f0008 e24f0010"), (0xFFC, 0x1010), ((0xFFC, 0x1014),), id="a32-to-a32"
		),
		pytest.param(
			0x1000, a32("e28f0008 e24f0010"), (0xFFD, 0x1011), ((0x1000, 0x1008),), id="a32-to-t32"
		),
		pytest.param(
			0x1001, bytes.fromhex("01a07047"), (0x1008,), ((0x1008, 0x100C),), id="t32-to-a32"
		),
		pytest.param(0x1001, bytes.fromhex("01a07047"), (0x1009,), (), id="t32-to-t32"),
	],
)
def test_a_pc_relative_address_takes_the_thumb_bit_of_its_target(
	caller: int, body: bytes, targets: tuple[int, ...], arm_code: tuple[tuple[int, int], ...]
) -> None:
	program = build_program(
		Machine.EM_ARM,
		(("caller", caller, len(body)), *((f"f_{target:x}", target, 4) for target in targets)),
		sections={0x1000: body},
		pointer_size=4,
		arm_code=arm_code,
	)
	assert address_taken(program) == frozenset(Address(target) for target in targets)


def test_instruction_runs_split_where_a32_code_ends() -> None:
	program = build_program(
		Machine.EM_ARM,
		(("mixed", 0x1000, 16),),
		sections={0x1000: bytes(16)},
		pointer_size=4,
		data_in_code=((0x1008, 0x100C),),
		arm_code=((0x1000, 0x1004),),
	)
	assert [
		(run.start, len(run.code), instruction_set_at(program, run.start))
		for run in instruction_runs(program, Address(0x1000), 16)
	] == [
		(0x1000, 4, InstructionSet.A32),
		(0x1004, 4, InstructionSet.T32),
		(0x100C, 4, InstructionSet.T32),
	]


def _a32_dispatch_program(
	code: str, data_in_code: tuple[tuple[int, int], ...], *, writable: bool = False
) -> Program:
	body = bytes.fromhex(code)
	return build_program(
		Machine.EM_ARM,
		(
			("caller", 0x1000, len(body)),
			*((f"case_{address:x}", address, 4) for address in (0x2000, 0x3000, 0x5000, 0x6000)),
		),
		sections={0x1000: body},
		writable=frozenset({0x1000}) if writable else frozenset(),
		pointer_size=4,
		data_in_code=data_in_code,
		arm_code=((0x1000, 0x1000 + len(body)),),
	)


@pytest.mark.parametrize(
	("code", "data_in_code"),
	[
		pytest.param(
			"2c309fe5020050e30600008a00f193e7001002e3040000ea001003e3020000ea001005e3000000ea"
			"001006e331ff2fe11eff2fe138100000101000001810000020100000",
			((0x1034, 0x1044),),
			id="word-table-via-a-literal",
		),
		pytest.param(
			"2c308fe2020050e30600008a00f193e7001002e3040000ea001003e3020000ea001005e3000000ea"
			"001006e331ff2fe11eff2fe1101000001810000020100000",
			((0x1034, 0x1040),),
			id="word-table-via-adr",
		),
		pytest.param(
			"383001e3003040e3020050e30600008a00f193e7001002e3040000ea001003e3020000ea001005e3"
			"000000ea001006e331ff2fe11eff2fe1141000001c10000024100000",
			((0x1038, 0x1044),),
			id="word-table-via-movw-movt",
		),
		pytest.param(
			"34309fe5020050e30800008a0000d3e700f18fe000f020e3001002e3040000ea001003e3020000ea"
			"001005e3000000ea001006e331ff2fe11eff2fe14010000000020400",
			((0x103C, 0x1044),),
			id="byte-offsets",
		),
		pytest.param(
			"3c309fe510402de9020050e30900008a000080e0b00093e100f18fe000f020e3001002e3040000ea"
			"001003e3020000ea001005e3000000ea001006e331ff2fe11080bde8481000000000020004000000",
			((0x1044, 0x1050),),
			id="halfword-offsets-after-a-push",
		),
		pytest.param(
			"38309fe5020050e30900008a8000a0e1b00093e100f18fe000f020e3001002e3040000ea001003e3"
			"020000ea001005e3000000ea001006e331ff2fe11eff2fe1441000000000020004000000",
			((0x1040, 0x104C),),
			id="halfword-offsets-scaled-by-lsl",
		),
	],
)
def test_a32_bounded_dispatch_reaches_every_case(
	code: str, data_in_code: tuple[tuple[int, int], ...]
) -> None:
	(site,) = extract_call_sites(_a32_dispatch_program(code, data_in_code))
	assert site.target == Known(
		values=frozenset(Address(address) for address in (0x2000, 0x3000, 0x5000, 0x6000))
	)


@pytest.mark.parametrize(
	("code", "data_in_code"),
	[
		pytest.param(
			"34309fe5020050e30600008a00f193e7001002e3040000ea001003e3020000ea001005e3000000ea"
			"001006e331ff2fe1012052e2f2ffff1a1eff2fe140100000101000001810000020100000",
			((0x103C, 0x104C),),
			id="a-branch-past-the-literal-load",
		),
		pytest.param(
			"38309fe5020050e30900008a000052e30000d31700f18fe000f020e3001002e3040000ea001003e3"
			"020000ea001005e3000000ea001006e331ff2fe11eff2fe14410000000020400",
			((0x1040, 0x1048),),
			id="a-predicated-index-load",
		),
		pytest.param(
			"30309fe5020050e30700008a003023e000f193e7001002e3040000ea001003e3020000ea001005e3"
			"000000ea001006e331ff2fe11eff2fe13c100000141000001c10000024100000",
			((0x1038, 0x1048),),
			id="a-clobbered-base",
		),
		pytest.param(
			"34309fe5020050e30800008a0000d3e700f18f9000f020e3001002e3040000ea001003e3020000ea"
			"001005e3000000ea001006e331ff2fe11eff2fe14010000000020400",
			((0x103C, 0x1044),),
			id="a-predicated-dispatch",
		),
		pytest.param(
			"2c309fe5020050e30600008a00f113e7001002e3040000ea001003e3020000ea001005e3000000ea"
			"001006e331ff2fe11eff2fe138100000101000001810000020100000",
			((0x1034, 0x1044),),
			id="a-subtracted-index",
		),
		pytest.param(
			"34309fe5020050e30800008a0000d3e720f18fe000f020e3001002e3040000ea001003e3020000ea"
			"001005e3000000ea001006e331ff2fe11eff2fe14010000000020400",
			((0x103C, 0x1044),),
			id="a-shift-other-than-lsl",
		),
		pytest.param(
			"30309fe5020050e30700008a00009de500f193e7001002e3040000ea001003e3020000ea001005e3"
			"000000ea001006e331ff2fe11eff2fe13c100000141000001c10000024100000",
			((0x1038, 0x1048),),
			id="an-index-from-memory",
		),
		pytest.param(
			"30309fe5020050e30700008a1002a0e100f093e7001002e3040000ea001003e3020000ea001005e3"
			"000000ea001006e331ff2fe11eff2fe13c100000141000001c10000024100000",
			((0x1038, 0x1048),),
			id="a-register-shifted-index",
		),
		pytest.param(
			"003040e3020050e30600008a00f193e7001002e3040000ea001003e3020000ea001005e3000000ea"
			"001006e331ff2fe11eff2fe1101000001810000020100000",
			((0x1034, 0x1040),),
			id="movt-of-an-unknown-register",
		),
	],
)
def test_a32_unbounded_dispatch_reaches_every_block(
	code: str, data_in_code: tuple[tuple[int, int], ...]
) -> None:
	sites = extract_call_sites(_a32_dispatch_program(code, data_in_code))
	assert [site for site in sites if isinstance(site.target, Known)] == []


@pytest.mark.parametrize(
	("writable", "candidates"),
	[
		pytest.param(False, {0x2000, 0x3000, 0x5000, 0x6000}, id="read-only"),
		pytest.param(True, set[int](), id="writable"),
	],
)
def test_a32_dispatch_reads_its_table_only_from_read_only_memory(
	writable: bool, candidates: set[int]
) -> None:
	program = _a32_dispatch_program(
		"2c309fe5020050e30600008a00f193e7001002e3040000ea001003e3020000ea001005e3000000ea"
		"001006e331ff2fe11eff2fe138100000101000001810000020100000",
		((0x1034, 0x1044),),
		writable=writable,
	)
	(site,) = extract_call_sites(program)
	assert site.target == _expected(candidates)


@pytest.mark.parametrize(
	("compare", "candidates"),
	[
		pytest.param("e3500fff", {0x2000, 0x6000}, id="1021-cases"),
		pytest.param("e3500b01", set[int](), id="1025-cases"),
	],
)
def test_a32_dispatch_past_the_case_limit_is_unbounded(compare: str, candidates: set[int]) -> None:
	code = a32(
		f"e59f302c {compare} 8a000006 e793f100 e3021000 ea000004 e3031000 ea000002 e3051000"
		" ea000000 e3061000 e12fff31 e12fff1e"
	)
	program = _a32_dispatch_program(
		(code + _pointer(0x1038, 4) + _pointer(0x1010, 4) * 1025).hex(),
		((0x1034, 0x1038 + 4 * 1025),),
	)
	(site,) = extract_call_sites(program)
	assert site.target == _expected(candidates)


def _expected(candidates: Collection[int] | Unreached) -> ValueSet | Unreached:
	if isinstance(candidates, Unreached):
		return candidates
	return (
		Known(values=frozenset(Address(address) for address in candidates))
		if frozenset(candidates)
		else Top()
	)
