# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Joining ``.ci`` nodes and ``.su`` records to the image's functions (#155)."""

from __future__ import annotations

import re
from collections import Counter
from functools import partial
from itertools import chain
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

import pytest

from dynamic_call_tree_resolution import load
from dynamic_call_tree_resolution.callgraph import callgraph_files, edge_nodes, node_locations
from dynamic_call_tree_resolution.cli.artifacts import build_artifacts, loaded
from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.identity import Joined, joined_to_image, stack_names
from dynamic_call_tree_resolution.identity.records import node_name
from dynamic_call_tree_resolution.model import Machine, SourceLocation
from dynamic_call_tree_resolution.stack_analysis import frame_key
from dynamic_call_tree_resolution.stack_usage import stack_usage_files
from tests.programs import build_program

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator
	from pathlib import Path

	from dynamic_call_tree_resolution.callgraph import CallEdge, CallgraphFile
	from dynamic_call_tree_resolution.model import Address, Program
	from dynamic_call_tree_resolution.stack_usage import StackUsage


@pytest.mark.image
def test_load_reads_each_functions_declaration_and_every_symbol_at_its_address(
	zephyr_fixtures: Path,
) -> None:
	program = load(zephyr_fixtures / "sensor-two-impl" / "zephyr" / "zephyr.elf")
	assert (
		[
			(PurePosixPath(declaration.unit.source).parts[-7:], declaration.location)
			for declaration in flatmap(
				program.declarations.__getitem__,
				sorted(program.symbol_addresses["bus_fault.isra.0"]),
			)
		],
		sorted(
			PurePosixPath(declaration.unit.source).name
			for declaration in flatmap(
				program.declarations.__getitem__, program.symbol_addresses["uart_stellaris_init"]
			)
		),
		program.symbol_addresses["z_reschedule"] == program.symbol_addresses["reschedule"],
		program.symbol_addresses["__l_vfprintf"].isdisjoint(program.declarations),
	) == (
		[
			(
				("testbeds", "zephyr", "arch", "arm", "core", "cortex_m", "fault.c"),
				SourceLocation(file="fault.c", line=345, column=12),
			)
		],
		["soc_config.c", "uart_stellaris.c"],
		True,
		True,
	)


def _joined(build_directory: Path, elf: Path) -> Joined:
	program = load(elf)
	return joined_to_image(
		program,
		stack_names(program),
		callgraph_files(build_directory),
		stack_usage_files(build_directory),
	)


@pytest.mark.image
def test_an_alias_joins_the_body_its_ci_records_under_another_name(zephyr_fixtures: Path) -> None:
	build_directory = zephyr_fixtures / "sensor-two-impl"
	assert {
		("z_impl_k_wakeup", "z_reschedule_locked"),
		("z_reschedule_locked", "z_reschedule"),
		("z_reschedule", "z_swap_irqlock"),
	} <= {
		(frame_key(edge.caller), frame_key(edge.callee))
		for edge in _joined(build_directory, build_directory / "zephyr" / "zephyr.elf").edges
	}


@pytest.mark.image
def test_two_functions_sharing_a_name_become_two_nodes_each_with_its_own_frame(
	zephyr_fixtures: Path,
) -> None:
	build_directory = zephyr_fixtures / "sensor-two-impl"
	joined = _joined(build_directory, build_directory / "zephyr" / "zephyr.elf")
	assert (
		sorted({name for name in flatmap(edge_nodes, joined.edges) if name.startswith("elapsed")}),
		sorted(
			(usage.function, usage.bytes)
			for usage in joined.frames
			if usage.function.startswith("uart_stellaris_init")
		),
	) == (
		["elapsed@cortex_m_systick.c", "elapsed@timeout.c"],
		[("uart_stellaris_init@soc_config.c", 0), ("uart_stellaris_init@uart_stellaris.c", 20)],
	)


def _framed_without_their_calls(
	program: Program,
	callgraphs: tuple[CallgraphFile, ...],
	edges: Iterable[CallEdge],
	frames: Iterable[StackUsage],
) -> frozenset[str]:
	names = stack_names(program)
	return (
		frozenset(
			frame_key(names[address])
			for address in flatmap(partial(_functions_that_call, program), callgraphs)
			if address in names
		)
		& frozenset(frame_key(frame.function) for frame in frames)
	) - frozenset(frame_key(edge.caller) for edge in edges)


def _functions_that_call(program: Program, file: CallgraphFile) -> Iterator[Address]:
	"""The functions a file has calls of: declared where a caller is, or alone of its name."""
	callers = frozenset(edge.caller for edge in file.edges)
	locations = frozenset(
		location for title, location in node_locations(file).items() if title in callers
	)
	return chain(
		(
			address
			for address, copies in program.declarations.items()
			if any(
				declaration.unit.source == file.source and declaration.location in locations
				for declaration in copies
			)
		),
		flatmap(
			lambda addresses: addresses if len(addresses) == 1 else (),
			(
				program.symbol_addresses.get(node_name(file.source, caller), frozenset())
				for caller in callers
			),
		),
	)


@pytest.mark.image
@pytest.mark.parametrize(
	"image",
	[
		"counter-su/zephyr/zephyr.exe",
		*(
			f"{testbed}/zephyr/zephyr.elf"
			for testbed in (
				"logger",
				"sensor-threads",
				"sensor-two-impl",
				"synchronization",
				"synchronization-r52",
				"userspace",
			)
		),
	],
)
def test_no_function_has_a_frame_without_its_calls(zephyr_fixtures: Path, image: str) -> None:
	elf = zephyr_fixtures / image
	artifacts = build_artifacts(elf.parents[1], loaded(elf))
	assert not _framed_without_their_calls(
		load(elf), callgraph_files(elf.parents[1]), artifacts.edges, artifacts.frames
	)


@pytest.mark.image
@pytest.mark.parametrize(
	("image", "clones"),
	[("sensor-two-impl/zephyr/zephyr.elf", 7), ("counter-su/zephyr/zephyr.exe", 25)],
)
def test_every_clone_has_exactly_one_record(zephyr_fixtures: Path, image: str, clones: int) -> None:
	elf = zephyr_fixtures / image
	program = load(elf)
	names = stack_names(program)
	records = Counter(
		frame.function
		for frame in joined_to_image(
			program,
			names,
			callgraph_files(elf.parents[1]),
			stack_usage_files(elf.parents[1]),
		).frames
	)
	addresses = frozenset(
		chain.from_iterable(
			starts
			for name, starts in program.symbol_addresses.items()
			if re.search(r"\.(isra|constprop|part|cold)\b", name)
		)
	)
	assert (len(addresses), {records[names[address]] for address in addresses}) == (clones, {1})


@pytest.mark.image
def test_names_that_collide_are_qualified_by_the_shortest_path_that_tells_them_apart(
	zephyr_fixtures: Path,
) -> None:
	assert sorted(
		name
		for name in stack_names(
			load(zephyr_fixtures / "counter-su" / "zephyr" / "zephyr.exe")
		).values()
		if name.startswith("main@")
	) == ["main@common/src/main.c", "main@counter/src/main.c"]


def test_a_colliding_function_without_a_declaration_is_qualified_by_its_address() -> None:
	assert sorted(
		stack_names(
			build_program(Machine.EM_X86_64, (("twin", 0x1000, 4), ("twin.isra.0", 0x2000, 4)))
		).values()
	) == ["twin@0x1000", "twin@0x2000"]
