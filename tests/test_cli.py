# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Tests for :mod:`dynamic_call_tree_resolution.cli`."""

import re
import sys
from typing import TYPE_CHECKING, Final

import msgspec
import pytest
from elftools.elf.enums import ENUM_E_MACHINE

from dynamic_call_tree_resolution import (
	AddressTakenReport,
	AnalysisReport,
	AnalysisSummary,
	BoundedStack,
	CallEdge,
	CallSiteReport,
	ComparisonReport,
	EdgeKind,
	PathStepReport,
	Reason,
	SignatureReport,
	StackEntryReport,
	StackPathReport,
	StackReport,
	Unbounded,
	UnboundedStack,
	load,
)
from dynamic_call_tree_resolution.cli import analyze, compare, main, referrers, stack, summary
from dynamic_call_tree_resolution.cli.render import render
from dynamic_call_tree_resolution.model import Uncounted
from dynamic_call_tree_resolution.stack_analysis import INDIRECT_CALLEE
from tests.dctr import dctr
from tests.expected import EXPECTED_PATHS
from tests.records import write_records
from tests.toolchains import FIXTURES, build_cortex_m3

if TYPE_CHECKING:
	from pathlib import Path

_MAIN_CALLS_INDIRECTLY: Final = (CallEdge(caller="main", callee=INDIRECT_CALLEE),)


def test_cli_analyze_json(fixture_elfs: dict[str, Path]) -> None:
	report = msgspec.json.decode(
		dctr("analyze", "--json", str(fixture_elfs["nopie"])), type=AnalysisReport
	)
	assert report.resolved_slots == 11
	assert {assignment.member_path for assignment in report.assignments} == EXPECTED_PATHS


def test_cli_analyze_plain_text(
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	analyze(fixture_elfs["nopie"])
	output = capsys.readouterr().out
	assert "dev_a.api.open: driver_a_open" in output
	assert "bss_cb: <unresolved>" in output
	assert "main@0x" in output


def test_cli_referrers_json_names_the_holder_of_each_address_taken_functions_slots(
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	referrers(fixture_elfs["nopie"], json=True)
	report = msgspec.json.decode(capsys.readouterr().out, type=tuple[AddressTakenReport, ...])
	assert {row.name: tuple(referrer.holder for referrer in row.referrers) for row in report} == {
		"__do_global_dtors_aux": ("__do_global_dtors_aux_fini_array_entry",),
		"_fini": (None,),
		"_init": (None,),
		"anon_fn": ("holder2",),
		"dev_init": ("dev_a", "dev_b", "dev_c"),
		"driver_a_close": ("ops_a",),
		"driver_a_open": ("ops_a",),
		"driver_b_close": ("ops_b",),
		"driver_b_open": ("ops_b",),
		"frame_dummy": ("__frame_dummy_init_array_entry",),
		"main": ("_start",),
		"node_fn": ("node_a",),
		"plain_target": ("plain_cb",),
		"undef_ptr_target": ("holder",),
	}


def test_cli_referrers_prints_each_slot_after_its_holder_or_alone(
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	referrers(fixture_elfs["nopie"])
	assert [
		re.sub(r"0x[0-9a-f]+", "0x…", line)
		for line in capsys.readouterr().out.splitlines()
		if line.startswith(("dev_init: ", "_fini: "))
	] == ["_fini: 0x…", "dev_init: dev_a@0x…, dev_b@0x…, dev_c@0x…"]


def test_cli_compare_json(fixture_elfs: dict[str, Path]) -> None:
	comparisons = msgspec.json.decode(
		dctr("compare", "--json", str(fixture_elfs["nopie"])), type=list[ComparisonReport]
	)
	assert [comparison.elf for comparison in comparisons] == ["device_model.nopie.elf"]
	assert comparisons[0].call_sites == 10


def test_cli_compare_json_in_process(
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	compare([fixture_elfs["nopie"]], json=True)
	comparisons = msgspec.json.decode(capsys.readouterr().out, type=list[ComparisonReport])
	assert comparisons[0].call_sites == 10


def test_cli_compare_plain_text_and_directories(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	directory = tmp_path / "elfs"
	directory.mkdir()
	(directory / "a.elf").write_bytes(fixture_elfs["nopie"].read_bytes())
	(directory / "b.elf").write_bytes(fixture_elfs["nopie"].read_bytes())
	compare([directory])
	output = capsys.readouterr().out
	assert output.count("EM_X86_64") == 2
	assert "11/2/13" in output
	assert "7/7/10" in output


def test_cli_main_entry(
	fixture_elfs: dict[str, Path],
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
) -> None:
	monkeypatch.setattr(sys, "argv", ["dctr", "analyze", "--json", str(fixture_elfs["nopie"])])
	with pytest.raises(SystemExit):
		main()
	report = msgspec.json.decode(capsys.readouterr().out, type=AnalysisReport)
	assert report.resolved_slots == 11


def test_cli_analyze_labels_read_only_residue(
	fixture_elfs: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
	analyze(fixture_elfs["residue"])
	assert {
		"rom_ops.stop: <null>",
		"rom_arm.run: <not a function>",
		"ram_ops.stop: <unresolved>",
		"bss_ops.run: <unresolved>",
	} <= set(capsys.readouterr().out.splitlines())


def test_cli_analyze_marks_what_it_does_not_enumerate(
	fixture_elfs: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
	analyze(fixture_elfs["arrays"])
	assert "tailed_bus.tail: <not enumerated: array of unknown size>" in (
		capsys.readouterr().out.splitlines()
	)


def test_cli_stack_plain_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
	build_directory = tmp_path / "build"
	nested = build_directory / "zephyr" / "CMakeFiles" / "zephyr.dir"
	nested.mkdir(parents=True)
	(nested / "main.c.ci").write_text(
		'graph: { edge: { sourcename: "main" targetname: "worker" } }\n'
	)
	(nested / "main.c.su").write_text("main.c:1:1:main\t16\tstatic\n")
	(nested / "worker.c.su").write_text("worker.c:2:1:worker\t32\tstatic\n")
	stack(build_directory)
	assert "main: 48 bytes" in capsys.readouterr().out


def test_cli_stack_with_elf_expands_indirect_sites(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(
		build_directory,
		fixture_elfs["nopie"],
		{"main": 16, "plain_target": 64},
		_MAIN_CALLS_INDIRECTLY,
	)
	stack(build_directory, elf=fixture_elfs["nopie"])
	output = capsys.readouterr().out
	assert output.splitlines() == [
		"resolved slots: 11 | indirect call sites: 1 | not in the image: 0 | membership: names",
		"main: unbounded, at least 80 bytes (recursion: 1, unmeasured: 13)",
		"_init: unbounded, at least 0 bytes (unmeasured: 2)",
		"_start: unbounded, at least 0 bytes (unmeasured: 2)",
		"plain_target: 64 bytes",
	]


def test_cli_stack_header_says_when_sites_are_narrowed_by_signature(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(build_directory, fixture_elfs["nopie"], {"main": 16}, _MAIN_CALLS_INDIRECTLY)
	stack(build_directory, elf=fixture_elfs["nopie"], narrow_by_signature=True)
	assert capsys.readouterr().out.splitlines()[0] == (
		"resolved slots: 11 | indirect call sites: 1 | not in the image: 0 | membership: names"
		" | narrowed by signature"
	)


def test_cli_stack_with_elf_drops_entries_the_linker_discarded(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(
		build_directory,
		fixture_elfs["nopie"],
		{"main": 16, "plain_target": 64, "discarded_helper": 512},
		(CallEdge(caller="main", callee="plain_target"),),
	)
	stack(build_directory, fixture_elfs["nopie"])
	assert capsys.readouterr().out.splitlines() == [
		"resolved slots: 11 | indirect call sites: 0 | not in the image: 1 | membership: names",
		"main: unbounded, at least 80 bytes (recursion: 1, unmeasured: 13)",
		"_init: unbounded, at least 0 bytes (unmeasured: 2)",
		"_start: unbounded, at least 0 bytes (unmeasured: 2)",
	]


def test_cli_stack_with_elf_makes_an_entry_of_what_only_discarded_functions_call(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(
		build_directory,
		fixture_elfs["nopie"],
		{"plain_target": 64, "discarded_helper": 512},
		(CallEdge(caller="discarded_helper", callee="plain_target"),),
	)
	stack(build_directory, fixture_elfs["nopie"])
	assert capsys.readouterr().out.splitlines() == [
		"resolved slots: 11 | indirect call sites: 0 | not in the image: 1 | membership: names",
		"main: unbounded, at least 64 bytes (recursion: 1, unmeasured: 14)",
		"_init: unbounded, at least 0 bytes (unmeasured: 2)",
		"_start: unbounded, at least 0 bytes (unmeasured: 2)",
		"plain_target: 64 bytes",
	]


def test_cli_stack_with_elf_makes_each_static_thread_an_entry(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(
		build_directory,
		fixture_elfs["threads"],
		{"z_thread_entry": 16, "rom_thread": 32, "escaped_thread": 48, "ram_thread": 24},
		(
			CallEdge(caller="z_thread_entry", callee=INDIRECT_CALLEE),
			CallEdge(caller="z_thread_entry", callee="ram_thread"),
		),
	)
	stack(build_directory, fixture_elfs["threads"])
	rows = capsys.readouterr().out.splitlines()
	assert (
		[row for row in rows if row.split(":")[0] in {"rom_tid", "escaped_tid"}],
		[row for row in rows if row.split(":")[0] in {"rom_thread", "escaped_thread"}],
	) == (["escaped_tid: 64 bytes", "rom_tid: 48 bytes"], [])


def test_cli_stack_keeps_a_threads_row_when_a_local_holds_its_records_address(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	assert _tid_rows(tmp_path / "direct", capsys) == ["tid: 296 bytes (exception frame: 36 bytes)"]
	assert _tid_rows(tmp_path / "through_local", capsys, "-DTHROUGH_LOCAL") == [
		"tid: 296 bytes (exception frame: 36 bytes)"
	]


def _tid_rows(build_directory: Path, capsys: pytest.CaptureFixture[str], *flags: str) -> list[str]:
	build_directory.mkdir()
	elf = build_cortex_m3(
		(FIXTURES / "reproducers" / "thread_through_local.c",),
		build_directory / "image.elf",
		"-g",
		"-O2",
		"-fstack-usage",
		"-fcallgraph-info=su,da",
		*flags,
	)
	stack(build_directory, elf)
	return [row for row in capsys.readouterr().out.splitlines() if row.startswith("tid:")]


def test_cli_stack_with_elf_bounds_each_thread_of_a_shared_entry_by_its_own_record(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(
		build_directory,
		fixture_elfs["shared_threads"],
		{"z_thread_entry": 16, "sensor_thread": 32, "run_small": 8, "run_big": 64},
		(
			CallEdge(caller="z_thread_entry", callee=INDIRECT_CALLEE),
			CallEdge(caller="sensor_thread", callee=INDIRECT_CALLEE),
		),
	)
	stack(build_directory, fixture_elfs["shared_threads"])
	rows = capsys.readouterr().out.splitlines()
	stack(build_directory, fixture_elfs["shared_threads"], path="small_tid")
	assert (
		[row for row in rows if row.split(":")[0] in {"small_tid", "big_tid"}],
		capsys.readouterr().out.splitlines()[2:],
	) == (
		["big_tid: 112 bytes", "small_tid: 56 bytes"],
		[
			"small_tid +16 = 16 bytes",
			"sensor_thread +32 = 48 bytes via thread record",
			"run_small +8 = 56 bytes via indirect: candidate",
		],
	)


def _signature_thread_build(tmp_path: Path, elf: Path) -> Path:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(
		build_directory,
		elf,
		{"z_thread_entry": 16, "handle": 8, "other": 64, "worker": 32},
		(
			CallEdge(caller="z_thread_entry", callee=INDIRECT_CALLEE),
			CallEdge(caller="worker", callee=INDIRECT_CALLEE),
		),
	)
	return build_directory


def test_cli_stack_narrows_a_threads_site_by_its_slot_signature_only_when_asked(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = _signature_thread_build(tmp_path, fixture_elfs["signature_thread"])
	stack(build_directory, fixture_elfs["signature_thread"], path="worker_tid")
	unnarrowed = capsys.readouterr().out.splitlines()[1:]
	stack(
		build_directory,
		fixture_elfs["signature_thread"],
		path="worker_tid",
		narrow_by_signature=True,
	)
	assert (unnarrowed, capsys.readouterr().out.splitlines()[1:]) == (
		[
			"worker_tid: unbounded, at least 144 bytes (recursion: 1, unmeasured: 6)",
			"worker_tid +16 = 16 bytes",
			"worker +32 = 48 bytes via thread record",
			"worker +32 = 80 bytes via indirect: fallback (recursion)",
			"other +64 = 144 bytes via indirect: fallback",
		],
		[
			"worker_tid: 56 bytes (narrowed by signature: 1)",
			"worker_tid +16 = 16 bytes",
			"worker +32 = 48 bytes via thread record (narrowed by signature)",
			"handle +8 = 56 bytes via indirect: signature",
		],
	)


def test_cli_stack_json_names_the_callers_a_narrowing_resolved_only_when_asked(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = _signature_thread_build(tmp_path, fixture_elfs["signature_thread"])
	stack(build_directory, fixture_elfs["signature_thread"], json=True)
	unnarrowed = _worker_bound(capsys.readouterr().out)
	stack(build_directory, fixture_elfs["signature_thread"], json=True, narrow_by_signature=True)
	narrowed = _worker_bound(capsys.readouterr().out)
	assert (
		(unnarrowed.narrowed_by_signature, unnarrowed.narrowed_by_field),
		(narrowed.narrowed_by_signature, narrowed.narrowed_by_field),
	) == (((), ()), (("worker",), ()))


def _worker_bound(out: str) -> BoundedStack | UnboundedStack:
	(bound,) = (
		row.bound
		for row in msgspec.json.decode(out, type=tuple[StackEntryReport, ...])
		if row.entry == "worker_tid"
	)
	return bound


def test_cli_analyze_json_marks_a_site_its_slot_signature_narrowed_only_when_asked(
	fixture_elfs: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
	analyze(fixture_elfs["signature_thread"], json=True)
	unnarrowed = _worker_site(capsys.readouterr().out)
	analyze(fixture_elfs["signature_thread"], json=True, narrow_by_signature=True)
	narrowed = _worker_site(capsys.readouterr().out)
	assert (
		(unnarrowed.signature, unnarrowed.candidates),
		(narrowed.signature, tuple(candidate.name for candidate in narrowed.candidates)),
	) == (
		(None, ()),
		(SignatureReport(return_type="void", parameters=("int",)), ("handle",)),
	)


def test_cli_analyze_prints_the_signature_it_narrowed_a_site_to(
	fixture_elfs: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
	analyze(fixture_elfs["signature_thread"], narrow_by_signature=True)
	assert [
		line.split(": ", 1)[1]
		for line in capsys.readouterr().out.splitlines()
		if line.startswith("worker@")
	] == ["handle (narrowed by signature void (int), unsound under casts)"]


def test_cli_analyze_narrows_an_arm_site_by_the_signature_of_the_slot_it_loaded_its_target_from(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	analyze(
		build_cortex_m3((FIXTURES / "signature_thread.c",), tmp_path / "image.elf", "-O2", "-g"),
		narrow_by_signature=True,
	)
	assert [
		line.split(": ", 1)[1]
		for line in capsys.readouterr().out.splitlines()
		if line.startswith("worker@")
	] == ["handle (narrowed by signature void (int), unsound under casts)"]


def _worker_site(out: str) -> CallSiteReport:
	(site,) = (
		site
		for site in msgspec.json.decode(out, type=AnalysisReport).call_sites
		if site.caller == "worker"
	)
	return site


def test_cli_stack_json_carries_every_name(
	tmp_path: Path,
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	(build_directory / "main.c.ci").write_text(
		'graph: { edge: { sourcename: "main" targetname: "__indirect_call" } }\n'
	)
	(build_directory / "main.c.su").write_text("main.c:1:1:main\t16\tstatic\n")
	stack(build_directory, json=True)
	assert msgspec.json.decode(capsys.readouterr().out, type=tuple[StackEntryReport, ...]) == (
		StackEntryReport(
			entry="main",
			bound=UnboundedStack(
				at_least_bytes=16, recursion=(), unmeasured=(), dynamic=(), unresolved=("main",)
			),
		),
	)


def _path_build(tmp_path: Path) -> Path:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	(build_directory / "main.c.ci").write_text(
		'graph: { edge: { sourcename: "main" targetname: "worker" } '
		'edge: { sourcename: "main" targetname: "__indirect_call" } }\n'
	)
	(build_directory / "main.c.su").write_text("main.c:1:1:main\t16\tstatic\n")
	(build_directory / "worker.c.su").write_text("worker.c:2:1:worker\t32\tdynamic\n")
	return build_directory


def test_cli_stack_path_prints_the_entry_and_its_deepest_path(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	stack(_path_build(tmp_path), path="main")
	assert capsys.readouterr().out.splitlines() == [
		"main: unbounded, at least 48 bytes (dynamic: 1, unresolved: 1)",
		"main +16 = 16 bytes (unresolved)",
		"worker +32 = 48 bytes via static (dynamic)",
	]


def test_cli_stack_path_json_carries_every_step(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	stack(_path_build(tmp_path), path="main", json=True)
	assert msgspec.json.decode(capsys.readouterr().out, type=StackPathReport) == StackPathReport(
		entry="main",
		bound=UnboundedStack(
			at_least_bytes=48,
			recursion=(),
			unmeasured=(),
			dynamic=("worker",),
			unresolved=("main",),
		),
		path=(
			PathStepReport(
				function="main",
				frame_bytes=16,
				cumulative_bytes=16,
				edge=(),
				flags=(Reason.UNRESOLVED,),
			),
			PathStepReport(
				function="worker",
				frame_bytes=32,
				cumulative_bytes=48,
				edge=(EdgeKind.STATIC,),
				flags=(Reason.DYNAMIC,),
			),
		),
	)


def test_cli_stack_path_of_an_unknown_entry_is_an_error(tmp_path: Path) -> None:
	with pytest.raises(ValueError, match="nope is not a stack entry"):
		stack(_path_build(tmp_path), path="nope")


def test_cli_stack_path_with_elf_names_the_indirect_edge(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(
		build_directory,
		fixture_elfs["nopie"],
		{"main": 16, "plain_target": 64},
		_MAIN_CALLS_INDIRECTLY,
	)
	stack(build_directory, elf=fixture_elfs["nopie"], path="main")
	assert capsys.readouterr().out.splitlines() == [
		"resolved slots: 11 | indirect call sites: 1 | not in the image: 0 | membership: names",
		"main: unbounded, at least 80 bytes (recursion: 1, unmeasured: 13)",
		"main +16 = 16 bytes (recursion)",
		"plain_target +64 = 80 bytes via indirect: candidate",
	]


@pytest.mark.image
@pytest.mark.parametrize(
	("build", "image", "row"),
	[
		pytest.param("synchronization", "zephyr.elf", "console_out: 16 bytes", id="Arm"),
		pytest.param("counter-su", "zephyr.exe", "console_out: unbounded", id="x86"),
	],
)
def test_cli_stack_drops_the_fallback_of_a_function_whose_calls_all_resolved_only_on_arm(
	zephyr_fixtures: Path, capsys: pytest.CaptureFixture[str], build: str, image: str, row: str
) -> None:
	stack(zephyr_fixtures / build, zephyr_fixtures / build / "zephyr" / image, path="console_out")
	assert capsys.readouterr().out.splitlines()[1].startswith(row)


def test_cli_analyze_names_the_external_function_a_slot_the_dynamic_loader_fills_calls(
	fixture_elfs: dict[str, Path],
) -> None:
	report = msgspec.json.decode(
		dctr("analyze", "--json", str(fixture_elfs["nopie"])), type=AnalysisReport
	)
	assert {
		(site.caller, site.external, site.candidates)
		for site in report.call_sites
		if site.external is not None
	} == {("_init", "__gmon_start__", ()), ("_start", "__libc_start_main", ())}


@pytest.mark.parametrize(
	("caller", "external"), [("_start", "__libc_start_main"), ("_init", "__gmon_start__")]
)
def test_cli_stack_path_with_elf_ends_a_call_through_a_loader_filled_slot_at_its_external(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
	caller: str,
	external: str,
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	(build_directory / "start.c.ci").write_text(
		f'graph: {{ edge: {{ sourcename: "{caller}" targetname: "__indirect_call" }} }}\n'
	)
	stack(build_directory, elf=fixture_elfs["nopie"], path=caller)
	assert capsys.readouterr().out.splitlines()[1:] == [
		f"{caller}: unbounded, at least 0 bytes (unmeasured: 2)",
		f"{caller} +0 = 0 bytes (unmeasured)",
		f"{external} +0 = 0 bytes via indirect: external (unmeasured)",
	]


def test_cli_analyze_marks_the_sites_whose_target_can_only_be_0(
	fixture_elfs: dict[str, Path],
) -> None:
	report = msgspec.json.decode(
		dctr("analyze", "--json", str(fixture_elfs["nopie"])), type=AnalysisReport
	)
	assert {site.caller for site in report.call_sites if site.null} == {
		"deregister_tm_clones",
		"register_tm_clones",
	}


def test_cli_stack_path_with_elf_makes_no_call_through_a_target_that_can_only_be_0(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	(symbol,) = load(fixture_elfs["nopie"]).function_symbols["register_tm_clones"]
	(build_directory / f"{symbol.file}.ci").write_text(
		'graph: { edge: { sourcename: "register_tm_clones" targetname: "__indirect_call" } }\n'
	)
	stack(build_directory, elf=fixture_elfs["nopie"], path="register_tm_clones")
	assert capsys.readouterr().out.splitlines()[1:] == [
		"register_tm_clones: unbounded, at least 0 bytes (unmeasured: 1)",
		"register_tm_clones +0 = 0 bytes (unmeasured)",
	]


def test_cli_stack_without_an_elf_reports_every_indirect_call_as_unresolved(
	tmp_path: Path,
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	nested = build_directory / "zephyr" / "CMakeFiles" / "zephyr.dir"
	nested.mkdir(parents=True)
	(nested / "main.c.ci").write_text(
		'graph: { edge: { sourcename: "main" targetname: "__indirect_call" } }\n'
	)
	(nested / "main.c.su").write_text("main.c:1:1:main\t16\tstatic\n")
	stack(build_directory)
	assert capsys.readouterr().out.splitlines() == [
		"main: unbounded, at least 16 bytes (unresolved: 1)",
	]


def test_cli_bad_input_prints_one_line(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr(sys, "argv", ["dctr", "analyze", str(tmp_path / "missing.elf")])
	with pytest.raises(SystemExit) as error:
		main()
	assert str(error.value).startswith("dctr: ")


def test_cli_compare_warns_on_empty_directory(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	empty = tmp_path / "empty"
	empty.mkdir()
	compare([empty])
	assert f"warning: {empty}: no .elf files" in capsys.readouterr().err


def test_cli_compare_skips_oversized_elfs(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	directory = tmp_path / "elftest"
	directory.mkdir()
	oversized = directory / "oversized.elf"
	with oversized.open("wb") as stream:
		stream.truncate(51 * 1024 * 1024)
	compare([directory])
	assert "too large" in capsys.readouterr().err


def test_cli_compare_skips_unsupported_machines_and_rolls_up_the_rest(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	directory = tmp_path / "elfs"
	directory.mkdir()
	image = fixture_elfs["nopie"].read_bytes()
	riscv = directory / "a.elf"
	riscv.write_bytes(image[:18] + ENUM_E_MACHINE["EM_RISCV"].to_bytes(2, "little") + image[20:])
	(directory / "b.elf").write_bytes(image)
	compare([directory])
	captured = capsys.readouterr()
	assert f"warning: skipping {riscv} (EM_RISCV; unsupported machine)" in captured.err
	assert [line.split()[0] for line in captured.out.splitlines()[1:]] == ["b.elf"]


def test_cli_stack_accepts_positional_elf(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(
		build_directory,
		fixture_elfs["nopie"],
		{"main": 16, "plain_target": 64},
		_MAIN_CALLS_INDIRECTLY,
	)
	stack(build_directory, fixture_elfs["nopie"])
	assert "main: unbounded, at least 80 bytes (recursion: 1, unmeasured: 13)" in (
		capsys.readouterr().out
	)


def test_cli_summary_expands_an_unresolved_site_to_every_address_taken_function(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(build_directory, fixture_elfs["null"], {"main": 16}, _MAIN_CALLS_INDIRECTLY)
	summary(build_directory, fixture_elfs["null"])
	report = msgspec.json.decode(capsys.readouterr().out, type=AnalysisSummary)
	assert (report.entry_points, report.discarded_entry_points) == (3, 0)
	assert isinstance(report.worst_case, UnboundedStack)
	assert (report.worst_case.recursion, report.worst_case.unresolved) == (("main",), ())


def test_cli_summary_json(
	tmp_path: Path,
	fixture_elfs: dict[str, Path],
	capsys: pytest.CaptureFixture[str],
) -> None:
	build_directory = tmp_path / "build"
	build_directory.mkdir()
	write_records(build_directory, fixture_elfs["nopie"], {"main": 16}, _MAIN_CALLS_INDIRECTLY)
	summary(build_directory, fixture_elfs["nopie"])
	report = msgspec.json.decode(capsys.readouterr().out, type=AnalysisSummary)
	assert report.resolved_slots == 11
	assert report.total_slots == 13
	assert report.unresolved_slots == 2
	assert report.indirect_call_sites == 1
	assert report.worst_case_entry == "main"
	assert isinstance(report.worst_case, UnboundedStack)
	assert report.worst_case.at_least_bytes == 16


def test_a_threads_row_names_each_addition_the_rtos_model_leaves_out_and_shows_no_margin() -> None:
	assert render(
		StackReport(
			entry="worker",
			bound=Unbounded(
				at_least=100,
				recursion=frozenset(),
				unmeasured=frozenset(),
				dynamic=frozenset(),
				unresolved=frozenset(),
				stack_reservation=16,
				exception_frame=6 * 232,
				exception_frames=6,
				stack_sentinel=4,
				not_counted=frozenset({Uncounted.SWITCH_FRAME, Uncounted.EXCEPTION_FRAMES}),
			),
			stack_size=1024,
		)
	) == (
		"worker: unbounded, at least 100 bytes (stack reservation: 16 bytes, exception frames: 6, "
		"232 bytes each, stack sentinel: 4 bytes, not counted: exception frames, not counted: "
		"switch frame, stack: 1024 bytes)"
	)
