# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Frames measured from the code of functions without a ``.su`` record (#195, #214)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec
import pytest

from dynamic_call_tree_resolution import Address, Machine, StackEntryReport, UnboundedStack, load
from dynamic_call_tree_resolution.cli import stack
from dynamic_call_tree_resolution.vsa.cfg import control_flow_graphs, function_falls
from dynamic_call_tree_resolution.vsa.frames import code_depths, code_measure
from tests.programs import build_program
from tests.toolchains import FIXTURES, build_cortex_m3, run_cortex_m3

if TYPE_CHECKING:
	from pathlib import Path


def _depths(elf: Path, names: tuple[str, ...]) -> dict[str, int | None]:
	program = load(elf)
	depths = code_depths(
		code_measure(program, function_falls(control_flow_graphs(program))),
		frozenset(start for name in names for start in program.symbol_addresses[name]),
	)
	return {name: depths.get(start) for name in names for start in program.symbol_addresses[name]}


def test_a_functions_depth_is_what_its_code_moves_the_stack_by_and_its_callees_add(
	tmp_path: Path,
) -> None:
	assert _depths(
		build_cortex_m3((FIXTURES / "code_frames.c",), tmp_path / "image.elf", "-g", "-O2"),
		(
			"leaf_push",
			"calls_leaf",
			"tail_to_leaf",
			"unsized",
			"variable_sub",
			"indirect",
			"self_call",
		),
	) == {
		"leaf_push": 20,
		"calls_leaf": 8 + 20,
		"tail_to_leaf": 20,
		"unsized": 12,
		"variable_sub": None,
		"indirect": None,
		"self_call": None,
	}


def test_control_that_runs_past_a_functions_end_adds_the_function_it_runs_into(
	tmp_path: Path,
) -> None:
	assert _depths(
		build_cortex_m3((FIXTURES / "code_falls.c",), tmp_path / "image.elf", "-g", "-O2"),
		(
			"falls_into_push",
			"falls_after_call",
			"falls_when_not_taken",
			"pushes_then_falls",
			"falls_into_padding",
			"ends_in_noreturn",
			"ends_in_trap",
			"ends_in_a_call_that_traps",
			"branches_into_middle",
			"falls_only_from_its_middle",
			"ends_at_its_literal",
			"ends_at_an_unloaded_word",
			"ends_hand_encoded",
		),
	) == {
		"falls_into_push": 20,
		"falls_after_call": 8 + 20,
		"falls_when_not_taken": 20,
		"pushes_then_falls": 16 + 20,
		"falls_into_padding": None,
		"ends_in_noreturn": 8,
		"ends_in_trap": 0,
		"ends_in_a_call_that_traps": 8,
		"branches_into_middle": None,
		"falls_only_from_its_middle": 0,
		"ends_at_its_literal": 8 + 20,
		"ends_at_an_unloaded_word": None,
		"ends_hand_encoded": None,
	}


@pytest.mark.parametrize(
	("names", "depth"),
	[
		pytest.param("dff80490", 0, id="ldr.w r9, [pc, #4]"),
		pytest.param("9ff80400", 0, id="ldrb.w r0, [pc, #4]"),
		pytest.param("bff80400", 0, id="ldrh.w r0, [pc, #4]"),
		pytest.param("bff90400", 0, id="ldrsh.w r0, [pc, #4]"),
		pytest.param("dfe90101", 0, id="ldrd r0, r1, [pc, #4]"),
		pytest.param("9fed017a", 0, id="vldr s14, [pc, #4]"),
		pytest.param("0ff20400", 0, id="adr.w r0, #4"),
		pytest.param("01a000bf", 0, id="adr r0, #4"),
		pytest.param("dff80890", None, id="the word after it"),
		pytest.param("d1f80490", None, id="ldr.w r9, [r1, #4]"),
		pytest.param("00bf00bf", None, id="nothing"),
		pytest.param("ffffffff", None, id="nothing, in bytes that decode to nothing"),
	],
)
def test_only_an_address_the_function_names_ends_the_path_that_runs_into_it(
	names: str, depth: int | None
) -> None:
	"""``f: names 1f; bl returns; 1: .word 0, 0; returns: bx lr``."""
	program = build_program(
		Machine.EM_ARM,
		(("f", 0x1000, 0x10), ("returns", 0x1010, 2)),
		sections={0x1000: bytes.fromhex(f"{names} 00f004f8 0000000000000000 7047")},
		pointer_size=4,
		data_in_code=((0x1008, 0x1010),),
	)
	assert (
		code_depths(
			code_measure(program, function_falls(control_flow_graphs(program))),
			frozenset({Address(0x1000)}),
		).get(Address(0x1000))
		== depth
	)


def test_an_address_that_starts_no_function_has_no_depth(tmp_path: Path) -> None:
	program = load(
		build_cortex_m3((FIXTURES / "code_frames.c",), tmp_path / "image.elf", "-g", "-O2")
	)
	assert (
		code_depths(
			code_measure(program, function_falls(control_flow_graphs(program))),
			frozenset(Address(start + 2) for start in program.symbol_addresses["leaf_push"]),
		)
		== {}
	)


@pytest.mark.image
def test_the_library_code_the_sensor_threads_reach_measures_as_its_disassembly_counts(
	zephyr_fixtures: Path,
) -> None:
	assert _depths(
		zephyr_fixtures / "sensor-threads" / "zephyr" / "zephyr.elf",
		(
			"memset",
			"strcmp",
			"__aeabi_memcpy8",
			"__udivmoddi4",
			"__aeabi_idiv0",
			"__aeabi_ldivmod",
			"z_arm_pendsv",
			"z_SysNmiOnReset",
			"__l_vfprintf",
			"__start",
			"z_arm_svc",
			"z_arm_hard_fault",
		),
	) == {
		"memset": 0,
		"strcmp": 0,
		"__aeabi_memcpy8": 8,
		"__udivmoddi4": 32,
		"__aeabi_idiv0": 0,
		"__aeabi_ldivmod": 16 + 32,
		"z_arm_pendsv": 0,
		"z_SysNmiOnReset": 0,
		"__l_vfprintf": None,
		"__start": None,
		"z_arm_svc": None,
		"z_arm_hard_fault": None,
	}


def test_a_su_record_wins_over_the_code_and_only_callees_without_one_are_measured(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	elf = build_cortex_m3((FIXTURES / "code_frames.c",), tmp_path / "image.elf", "-g", "-O2")
	(tmp_path / "main.c.ci").write_text(
		'graph: { title: "main.c"\n'
		'node: { title: "main" label: "main\\nmain.c:1:5\\n16 bytes (static)" }\n'
		'edge: { sourcename: "main" targetname: "leaf_push" }\n'
		'edge: { sourcename: "main" targetname: "calls_leaf" }\n'
		"}\n"
	)
	(tmp_path / "main.c.su").write_text(
		"main.c:1:5:main\t16\tstatic\nmain.c:2:6:leaf_push\t4\tstatic\n"
	)
	stack(tmp_path, elf=elf, path="main")
	assert capsys.readouterr().out.splitlines()[1:] == [
		"main: 44 bytes (measured: 1)",
		"main +16 = 16 bytes",
		"calls_leaf +28 = 44 bytes via static (measured)",
	]


def test_a_register_call_its_ci_record_leaves_out_joins_the_graph_from_the_code(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	elf = build_cortex_m3((FIXTURES / "code_frames.c",), tmp_path / "image.elf", "-g", "-O2")
	(tmp_path / "main.c.ci").write_text(
		'graph: { edge: { sourcename: "main" targetname: "indirect" } }\n'
	)
	(tmp_path / "main.c.su").write_text(
		"main.c:1:5:main\t16\tstatic\nmain.c:2:6:indirect\t8\tstatic\n"
	)
	stack(tmp_path, elf=elf, path="main")
	assert capsys.readouterr().out.splitlines()[1:] == [
		"main: 44 bytes (measured: 1)",
		"main +16 = 16 bytes",
		"indirect +8 = 24 bytes via static",
		"leaf_push +20 = 44 bytes via indirect: candidate (measured)",
	]


def test_a_function_that_calls_through_a_register_counts_its_own_frame_and_its_site(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	elf = build_cortex_m3(
		(FIXTURES / "reproducers" / "own_frame.c",), tmp_path / "image.elf", "-O2", "-g"
	)
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	stack(build_directory, elf, path="reset")
	assert capsys.readouterr().out.splitlines()[1:] == [
		"reset: unbounded, at least 64 bytes (unmeasured: 1, measured: 4)",
		"reset +24 = 24 bytes (measured)",
		"main +8 = 32 bytes via binary (measured)",
		"dispatch +32 = 64 bytes via binary (measured)",
		"handler +0 = 64 bytes via indirect: fallback (measured)",
	]


def test_a_threads_own_tree_holds_the_function_its_assembly_runs_into(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	stack(
		tmp_path,
		build_cortex_m3(
			(FIXTURES / "thread_falls.c",),
			tmp_path / "image.elf",
			"-g",
			"-O2",
			"-fstack-usage",
			"-fcallgraph-info=su,da",
		),
		path="tid",
	)
	assert capsys.readouterr().out.splitlines()[1:] == [
		"tid: 296 bytes (measured: 2, exception frame: 36 bytes)",
		"tid +4 = 4 bytes",
		"worker +0 = 4 bytes via thread record",
		"falls +0 = 4 bytes via static (measured)",
		"calls +256 = 260 bytes via binary (measured)",
		"(exception frame) +36 = 296 bytes",
	]


@pytest.mark.parametrize(
	("first", "observed", "rows"),
	[
		pytest.param(
			"nop\\n nop",
			("256 bytes deeper",),
			{
				"tid: 320 bytes (exception frame: 36 bytes)",
				"reset: 308 bytes",
			},
			id="into the next function",
		),
		pytest.param(
			"nop",
			("256 bytes deeper",),
			{
				"tid: unbounded, at least 56 bytes (unmeasured: 1, exception frame: 36 bytes)",
				"reset: unbounded, at least 44 bytes (unmeasured: 1)",
			},
			id="into the padding after it",
		),
		pytest.param(
			"b second + 2",
			None,
			{
				"tid: unbounded, at least 56 bytes (unmeasured: 1, exception frame: 36 bytes)",
				"reset: unbounded, at least 44 bytes (unmeasured: 1)",
			},
			id="into another's middle",
		),
		pytest.param(
			"b stray",
			None,
			{
				"tid: unbounded, at least 56 bytes (unmeasured: 1, exception frame: 36 bytes)",
				"reset: unbounded, at least 44 bytes (unmeasured: 1)",
			},
			id="into code without a symbol type",
		),
		pytest.param(
			"push {lr}\\n adr lr, 1f + 1\\n b returns\\n 1: ldr lr, [sp], #4\\n b second + 2",
			None,
			{
				"tid: unbounded, at least 56 bytes (unmeasured: 1, exception frame: 36 bytes)",
				"reset: unbounded, at least 44 bytes (unmeasured: 1)",
			},
			id="into another's middle, from code only a return reaches",
		),
		pytest.param(
			"nop\\n movw r3, :lower16:stops\\n movt r3, :upper16:stops\\n"
			" cmp r0, #0\\n it ne\\n blxne r3",
			("256 bytes deeper",),
			{"tid: 320 bytes (exception frame: 36 bytes)", "reset: 308 bytes"},
			id="past a conditional call of what never returns",
		),
		pytest.param(
			"b rom",
			None,
			{
				"tid: unbounded, at least 56 bytes (unmeasured: 1, exception frame: 36 bytes)",
				"reset: unbounded, at least 44 bytes (unmeasured: 1)",
			},
			id="into code below every function",
		),
		pytest.param(
			"b tid",
			None,
			{
				"tid: unbounded, at least 56 bytes (unmeasured: 1, exception frame: 36 bytes)",
				"reset: unbounded, at least 44 bytes (unmeasured: 1)",
			},
			id="into code whose label is a thread's name",
		),
	],
)
def test_no_exact_row_leaves_out_what_a_recorded_function_runs_into(
	tmp_path: Path,
	capsys: pytest.CaptureFixture[str],
	first: str,
	observed: tuple[str, ...] | None,
	rows: set[str],
) -> None:
	elf = build_cortex_m3(
		(FIXTURES / "recorded_falls.c",),
		tmp_path / "image.elf",
		"-g",
		"-O2",
		"-fno-toplevel-reorder",
		"-fstack-usage",
		"-fcallgraph-info=su,da",
		f'-DFIRST="{first}"',
		"-Wl,--defsym=rom=0x9",
		"-Wl,--defsym=tid=0xb",
	)
	assert observed is None or tuple(run_cortex_m3(elf).stdout.splitlines()) == observed
	stack(tmp_path, elf)
	assert rows <= set(capsys.readouterr().out.splitlines())


def test_a_recorded_functions_end_is_where_its_code_ends_whatever_its_symbol_is_called(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	"""``fail`` ends in a call through a pointer that only ever reaches ``stop``, which loops."""
	stack(
		tmp_path,
		build_cortex_m3(
			(FIXTURES / "recorded_ends.c",),
			tmp_path / "image.elf",
			"-g",
			"-O2",
			"-fno-toplevel-reorder",
			"-fstack-usage",
			"-fcallgraph-info=su,da",
		),
	)
	assert {"reset: 280 bytes", "handler: 256 bytes"} <= set(capsys.readouterr().out.splitlines())


def _recorded_paths(tmp_path: Path, *flags: str, reset: str = "0x30101") -> Path:
	return build_cortex_m3(
		(FIXTURES / "recorded_paths.c", FIXTURES / "recorded_paths_other.c"),
		tmp_path / "image.elf",
		"-g",
		"-O2",
		"-fno-toplevel-reorder",
		"-fstack-usage",
		"-fcallgraph-info=su,da",
		"-Wl,--defsym=rom_function=0x30001",
		f"-Wl,--defsym=rom_reset={reset}",
		*flags,
	)


def test_an_overlapping_functions_target_does_not_end_the_path_of_another(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	"""``outer`` and ``inner`` end in one call, which only ``outer`` makes to what never returns."""
	stack(tmp_path, _recorded_paths(tmp_path))
	assert "calls_inner: 272 bytes (measured: 1)" in capsys.readouterr().out.splitlines()


def test_an_assumed_frame_bounds_a_recorded_call_of_code_without_a_symbol_type(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	stack(tmp_path, _recorded_paths(tmp_path), assume_frame=("rom_function=64",))
	assert {
		"calls_rom: 72 bytes (assumed frame: 1)",
		"calls_rom_in_assembly: 68 bytes (assumed frame: 1)",
	} <= set(capsys.readouterr().out.splitlines())


def test_a_recorded_call_keeps_the_name_it_uses_for_code_with_two(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	stack(
		tmp_path,
		_recorded_paths(tmp_path, "-DALIAS", "-Wl,--defsym=rom_alias=0x30001"),
		assume_frame=("rom_function=64",),
	)
	assert "calls_rom: 72 bytes (assumed frame: 1)" in capsys.readouterr().out.splitlines()


def test_a_call_of_what_every_declaration_says_never_returns_ends_the_path(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	stack(tmp_path, _recorded_paths(tmp_path), assume_frame=("rom_reset=64",))
	assert "ends_in_reset: 72 bytes (assumed frame: 1)" in capsys.readouterr().out.splitlines()


@pytest.mark.parametrize(
	("flags", "reset", "unmeasured"),
	[
		pytest.param(("-DRESET_ATTRIBUTE=",), "0x30101", 2, id="a plain declaration"),
		pytest.param(("-DPLAIN_DECLARATION",), "0x30101", 2, id="declarations that disagree"),
		pytest.param(
			("-DRESET_ATTRIBUTE=", "-DSTATIC_FUNCTION"),
			"0x30101",
			2,
			id="another unit's static function",
		),
		pytest.param(("-DWEAK_DEFINITION",), "0x30101", 1, id="a replaced function that returns"),
		pytest.param(
			("-DALIAS", "-Wl,--defsym=rom_alias=0x30101"),
			"0x30101",
			2,
			id="another symbol there that may return",
		),
		pytest.param((), "after_reset+0", 1, id="a label at a function that returns"),
		pytest.param((), "0x15", 2, id="a label inside a function"),
	],
)
def test_a_call_that_may_come_back_keeps_the_path_after_it(
	tmp_path: Path,
	capsys: pytest.CaptureFixture[str],
	flags: tuple[str, ...],
	reset: str,
	unmeasured: int,
) -> None:
	elf = _recorded_paths(tmp_path, *flags, reset=reset)
	program = load(elf)
	assert program.never_returns <= {address & ~1 for address in program.functions}
	stack(tmp_path, elf)
	assert (
		f"ends_in_reset: unbounded, at least 8 bytes (unmeasured: {unmeasured})"
		in capsys.readouterr().out.splitlines()
	)


def test_a_local_label_is_not_what_an_external_declaration_names(tmp_path: Path) -> None:
	assert load(_recorded_paths(tmp_path, "-DLOCAL_LABEL")).never_returns & {
		0x30100,
		0x30200,
	} == {0x30100}


def test_a_fall_that_closes_a_cycle_keeps_the_cycles_row(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	stack(tmp_path, _recorded_paths(tmp_path))
	assert (
		"cycle_second: unbounded, at least 264 bytes (recursion: 2)"
		in capsys.readouterr().out.splitlines()
	)


def test_a_function_that_branches_through_a_register_stays_unmeasured(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	elf = build_cortex_m3(
		(FIXTURES / "reproducers" / "own_frame.c",), tmp_path / "image.elf", "-O2", "-g"
	)
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	stack(build_directory, elf, json=True)
	assert [
		(row.bound.unmeasured, row.bound.measured)
		for row in msgspec.json.decode(capsys.readouterr().out, type=tuple[StackEntryReport, ...])
		if row.entry == "reset" and isinstance(row.bound, UnboundedStack)
	] == [(("forward",), ("dispatch", "handler", "main", "reset"))]


@pytest.mark.image
def test_library_code_without_su_adds_its_own_frame_and_its_register_calls_to_a_path(
	zephyr_fixtures: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	artifacts = zephyr_fixtures / "sensor-threads"
	stack(artifacts, artifacts / "zephyr" / "zephyr.elf", path="boot_banner")
	assert capsys.readouterr().out.splitlines()[1:8] == [
		"boot_banner: unbounded, at least 920 bytes (recursion: 46, measured: 8)",
		"boot_banner +8 = 8 bytes (recursion)",
		"printk +16 = 24 bytes via static (recursion)",
		"vprintk +0 = 24 bytes via static (recursion)",
		"vprintk_core +32 = 56 bytes via static (recursion)",
		"__l_vfprintf +80 = 136 bytes via static (measured, recursion)",
		"adt7420_attr_get +16 = 152 bytes via indirect: fallback (recursion)",
	]
