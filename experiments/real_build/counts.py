# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""How often a build holds the patterns that open bugs are about.

``python -m experiments.real_build.counts BUILD...``, with ``arm-none-eabi-*`` on PATH.
"""

from __future__ import annotations

import re
import subprocess
import sys
from itertools import groupby
from pathlib import Path
from typing import TYPE_CHECKING, Final

from capstone import arm_const
from salix import Struct, replace

from dynamic_call_tree_resolution.cli.artifacts import loaded
from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.model import Address
from dynamic_call_tree_resolution.vsa.abi import ARM_CALLS, disassemblers
from dynamic_call_tree_resolution.vsa.cfg import every_instruction, function_graph
from dynamic_call_tree_resolution.vsa.interpret import block_states
from dynamic_call_tree_resolution.vsa.links import function_extent, functions_by_start
from dynamic_call_tree_resolution.vsa.memory import context_for
from dynamic_call_tree_resolution.vsa.state import NO_WRITES, top_seed

if TYPE_CHECKING:
	from collections.abc import Iterator, Mapping

	from capstone import CsInsn

	from dynamic_call_tree_resolution.cli.artifacts import Image
	from dynamic_call_tree_resolution.vsa.state import State

_KEPT: Final = re.compile(
	r"^ \.text\.(?P<name>\S+)\s+0x(?P<address>[0-9a-f]+)\s+0x(?P<size>[0-9a-f]+) (?P<object>\S+)$",
	re.MULTILINE,
)
_CONTRIBUTES: Final = re.compile(
	r"^ \.text\S*\s+0x[0-9a-f]+\s+0x(?P<size>[0-9a-f]+) (?P<object>\S+)$", re.MULTILINE
)
_MEMORY_MAP: Final = "\nLinker script and memory map"
_ARGUMENTS: Final = {
	arm_const.ARM_REG_R0: "r0",
	arm_const.ARM_REG_R1: "r1",
	arm_const.ARM_REG_R2: "r2",
	arm_const.ARM_REG_R3: "r3",
}


class Record(Struct, order=True):
	"""A function that GCC left a ``.su`` record of."""

	function: str
	object: str
	"""The object's file name."""


class Replaced(Struct):
	"""A name that GCC recorded in one object and the image takes from another."""

	name: str
	recorded: frozenset[str]
	linked: frozenset[str]


class HeldOffset(Struct):
	"""An argument register that still counts as a frame address after a call."""

	function: str
	call: Address
	register: str
	used: str
	"""The next instruction that reads it, before any write, call or branch."""


def recorded(build: Path) -> tuple[Record, ...]:
	return tuple(
		sorted(
			Record(function=line.split("\t")[0].rsplit(":", 1)[-1], object=f"{usage.stem}.obj")
			for usage in build.rglob("*.su")
			for line in usage.read_text().splitlines()
		)
	)


def linked_objects(build: Path) -> frozenset[str]:
	"""The objects the image holds code of, as the link map names them."""
	return frozenset(
		found["object"]
		for found in _CONTRIBUTES.finditer(_memory_map(build))
		if int(found["size"], 16)
	)


def without_callgraph(build: Path) -> tuple[str, ...]:
	graphs = frozenset(f"{path.stem}.obj" for path in build.rglob("*.ci"))
	return tuple(sorted(name for name in linked_objects(build) if _member(name) not in graphs))


def replaced(build: Path) -> tuple[Replaced, ...]:
	kept = {
		name: frozenset(_member(found["object"]) for found in group)
		for name, group in groupby(
			sorted(_KEPT.finditer(_memory_map(build)), key=_section_name), key=_section_name
		)
	}
	image_globals = _global_functions(build / "zephyr/zephyr.elf")
	by_name = {
		name: frozenset(record.object for record in group)
		for name, group in groupby(recorded(build), key=_function)
	}
	return tuple(
		Replaced(name=name, recorded=objects, linked=kept.get(name, frozenset()))
		for name, objects in by_name.items()
		if name in image_globals and not objects <= kept.get(name, frozenset())
	)


def _member(name: str) -> str:
	return name.rsplit("/", 1)[-1].removesuffix(")").rsplit("(", 1)[-1]


def _section_name(found: re.Match[str]) -> str:
	return found["name"]


def _function(record: Record) -> str:
	return record.function


def _memory_map(build: Path) -> str:
	return (build / "zephyr/zephyr_final.map").read_text().partition(_MEMORY_MAP)[2]


def _global_functions(elf: Path) -> frozenset[str]:
	listing = subprocess.run(
		["arm-none-eabi-nm", str(elf)], text=True, capture_output=True, check=True
	).stdout
	return frozenset(
		fields[2]
		for fields in map(str.split, listing.splitlines())
		if len(fields) == 3 and fields[1] in "TW"
	)


def held_offsets(image: Image) -> tuple[HeldOffset, ...]:
	return tuple(flatmap(lambda start: _held_in(image, start), sorted(image.names)))


def _held_in(image: Image, start: Address) -> Iterator[HeldOffset]:
	program = image.program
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
		return
	context = context_for(program, NO_WRITES)
	states = block_states(context, graph.blocks, top_seed(program.machine)).in_states
	instructions = tuple(every_instruction(graph.blocks))
	yield from (
		HeldOffset(
			function=image.names[start],
			call=Address(call.address),
			register=name,
			used=_next_use(instructions[index:], register),
		)
		for index, call in enumerate(instructions, start=1)
		if call.id in ARM_CALLS
		for register, name in _ARGUMENTS.items()
		if register in _offsets(states, Address(call.address + call.size))
	)


def _offsets(states: Mapping[Address, State], address: Address) -> frozenset[int]:
	"""The registers that hold frame addresses at the start of the block after a call."""
	return frozenset(states[address].sp_offsets) if address in states else frozenset()


def _next_use(instructions: tuple[CsInsn, ...], register: int) -> str:
	for instruction in instructions:
		read, written = instruction.regs_access()
		if register in read:
			return f"{instruction.address:#x}: {instruction.mnemonic} {instruction.op_str}"
		if (
			register in written
			or instruction.id in ARM_CALLS
			or arm_const.ARM_GRP_JUMP in instruction.groups
			or arm_const.ARM_REG_PC in written
		):
			return ""
	return ""


def main(builds: tuple[str, ...]) -> None:
	for build in map(Path, builds):
		image = loaded(build / "zephyr/zephyr.elf")
		print(f"== {build.name}")
		objects = linked_objects(build)
		bare = without_callgraph(build)
		print(f"objects with code in the image: {len(objects)}; without a .ci: {len(bare)}")
		for name in bare:
			print(f"  {name}")
		names = replaced(build)
		print(f"recorded names that the image takes from elsewhere: {len(names)}")
		for found in names:
			print(
				f"  {found.name}: recorded {sorted(found.recorded)}, linked {sorted(found.linked)}"
			)
		held = held_offsets(image)
		used = tuple(one for one in held if one.used)
		print(
			f"argument registers still frame addresses after a call: {len(held)}; read: {len(used)}"
		)
		for one in used:
			print(f"  {one.function} {one.call:#x} {one.register}: {one.used}")


if __name__ == "__main__":
	main(tuple(sys.argv[1:]))
