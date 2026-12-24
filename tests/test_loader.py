# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Tests for :mod:`dynamic_call_tree_resolution.loader`."""

from __future__ import annotations

import re
import struct
import subprocess
from collections import Counter, deque
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from elftools.common.exceptions import ELFError
from elftools.elf.elffile import ELFFile
from elftools.elf.enums import ENUM_RELOC_TYPE_ARM, ENUM_RELOC_TYPE_i386, ENUM_RELOC_TYPE_x64
from salix import Struct, replace

from dynamic_call_tree_resolution import (
	Address,
	ArrayMember,
	EmbeddedStructMember,
	Function,
	FunctionPointerMember,
	FunctionSignature,
	ReferenceKind,
	Relocation,
	SkippedMember,
	SkipReason,
	StructPointerMember,
	assignments,
	load,
	not_enumerated,
)
from dynamic_call_tree_resolution.loader import (
	ArmRelocation,
	I386Relocation,
	X64Relocation,
	defined_function_names,
	line_locations,
)
from dynamic_call_tree_resolution.loader.dwarf import every_die
from dynamic_call_tree_resolution.model import (
	ArmCore,
	ArmProfile,
	InstructionSet,
	MemberExtent,
	SourceLocation,
	aligned,
	render_path,
)
from dynamic_call_tree_resolution.points_to import instruction_set_at, pointer_at, read_pointer
from dynamic_call_tree_resolution.points_to.objects import covering_object, object_index_of
from dynamic_call_tree_resolution.vsa import address_taken, linked_address_taken
from tests.programs import span
from tests.toolchains import (
	FIXTURES,
	build_cortex_a15,
	build_cortex_m3,
	build_cortex_m3_unit,
	host_cc,
)

if TYPE_CHECKING:
	from collections.abc import Callable, Mapping
	from enum import IntEnum

	from elftools.dwarf.die import DIE

	from dynamic_call_tree_resolution import Program


def test_load_functions_from_dwarf_and_symtab(fixture_elfs: dict[str, Path]) -> None:
	names = {function.name for function in load(fixture_elfs["pie"]).functions.values()}
	assert {"driver_a_open", "driver_b_close", "plain_target", "main"} <= names
	assert "puts" not in names


def test_load_without_dwarf(fixture_elfs: dict[str, Path]) -> None:
	program = load(fixture_elfs["nodebug"])
	names = {function.name for function in program.functions.values()}
	assert "driver_a_open" in names
	assert "plain_target" in names
	assert program.layouts == {}


@pytest.mark.image
def test_a_cortex_m3_image_stripped_of_debug_information_loads_from_its_symbols(
	tmp_path: Path,
) -> None:
	built = build_cortex_m3(
		(FIXTURES / "reproducers" / "config_loop.c",), tmp_path / "debug.elf", "-O2", "-g"
	)
	stripped = tmp_path / "stripped.elf"
	subprocess.run(
		["arm-none-eabi-objcopy", "--strip-debug", str(built), str(stripped)],
		check=True,
		capture_output=True,
	)
	with stripped.open("rb") as stream:
		has_dwarf = ELFFile(stream).has_dwarf_info()
	program = load(stripped)
	assert (
		has_dwarf,
		{"run", "hook", "main"} <= {function.name for function in program.functions.values()},
		{function.signature for function in program.functions.values()},
		program.layouts,
		program.never_returns,
	) == (False, True, {None}, {}, frozenset())


def test_a_dwarf_3_image_sizes_its_functions_as_dwarf_4_does(
	fixture_elfs: dict[str, Path],
) -> None:
	assert {
		function.name: function.size for function in load(fixture_elfs["dwarf3"]).functions.values()
	} == {
		function.name: function.size for function in load(fixture_elfs["dwarf4"]).functions.values()
	}


class _Entry(Struct):
	offset: int
	tag: str | int | None


def _entry(die: DIE) -> _Entry:
	return _Entry(die.offset, die.tag)


def _entry_once_its_children_are_read(die: DIE) -> _Entry:
	deque(die.iter_children(), maxlen=0)
	return _entry(die)


@pytest.mark.parametrize("entry", [_entry, _entry_once_its_children_are_read])
def test_every_die_walks_each_entry_once_in_the_order_readelf_lists_them(
	tmp_path: Path, entry: Callable[[DIE], _Entry]
) -> None:
	assembly = tmp_path / "childless_unit.s"
	assembly.write_text('.section .note.GNU-stack,"",%progbits\n.text\nspin:\n\tnop\n')
	elf = tmp_path / "units.elf"
	subprocess.run(
		host_cc(
			"-g",
			"-no-pie",
			*map(str, (FIXTURES / "multi_use.c", assembly, FIXTURES / "multi_def.c")),
			"-o",
			str(elf),
		),
		check=True,
		capture_output=True,
	)
	with elf.open("rb") as stream:
		dwarf = ELFFile(stream).get_dwarf_info(relocate_dwarf_sections=False)
		walked = list(map(entry, every_die(dwarf)))
		units_have_children = {unit.get_top_DIE().has_children for unit in dwarf.iter_CUs()}
	assert (walked, units_have_children) == (_listed_entries(elf), {True, False})


def _listed_entries(elf: Path) -> list[_Entry]:
	listing = subprocess.run(
		["readelf", "--debug-dump=info", str(elf)], check=True, capture_output=True, text=True
	).stdout
	return [
		_Entry(int(line["offset"], 16), line["tag"])
		for line in re.finditer(
			r"^ <\w+><(?P<offset>\w+)>: Abbrev Number: \d+ \((?P<tag>\w+)\)$", listing, re.MULTILINE
		)
	]


@pytest.mark.image
def test_line_locations_needs_one_kept_sequence_and_a_line_in_every_row_covering_an_address(
	tmp_path: Path,
) -> None:
	elf = build_cortex_m3((FIXTURES / "reproducers" / "line_rows.s",), tmp_path / "rows.elf")
	program = load(elf)
	(code,) = (
		address & ~1 for address, function in program.functions.items() if function.name == "main"
	)
	(slot,) = (address for address, item in program.objects.items() if item.name == "slot")
	assert line_locations(elf, (*(Address(code + offset) for offset in range(0, 22, 2)), slot)) == {
		code: frozenset({SourceLocation(file="line_rows.c", line=3, column=0)}),
		code + 2: frozenset(
			{
				SourceLocation(file="line_rows.c", line=4, column=0),
				SourceLocation(file="line_rows.c", line=5, column=0),
			}
		),
	}


@pytest.mark.image
def test_line_locations_places_a_compiled_return_at_its_source_line(tmp_path: Path) -> None:
	elf = build_cortex_m3(
		(FIXTURES / "reproducers" / "field_cast.c",), tmp_path / "image.elf", "-g", "-O2"
	)
	(pick,) = (
		Address((address & ~1) + 2)
		for address, function in load(elf).functions.items()
		if function.name == "pick"
	)
	assert {replace(location, column=0) for location in line_locations(elf, (pick,))[pick]} == {
		SourceLocation(file="field_cast.c", line=19, column=0)
	}


@pytest.mark.image
def test_a_big_endian_arm_image_reads_its_pointers_big_endian(tmp_path: Path) -> None:
	elf = tmp_path / "big.elf"
	subprocess.run(
		[
			"arm-none-eabi-gcc",
			"-std=gnu2x",
			"-mcpu=cortex-a15",
			"-marm",
			"-mbig-endian",
			"-nostdlib",
			"-O2",
			"-e",
			"main",
			str(FIXTURES / "minimal.c"),
			"-o",
			str(elf),
		],
		check=True,
		capture_output=True,
	)
	program = load(elf)
	(slot,) = (data for data in program.objects.values() if data.name == "ping_cb")
	(ping,) = (function for function in program.functions.values() if function.name == "ping")
	assert (program.byte_order, pointer_at(program, slot.address)) == ("big", ping.address)


def test_a_dwarf_2_image_places_its_struct_members_as_dwarf_4_does(
	fixture_elfs: dict[str, Path],
) -> None:
	assert {
		name: {member: extent.offset for member, extent in layout.extents.items()}
		for name, layout in load(fixture_elfs["dwarf2"]).layouts.items()
		if "<anonymous>@" not in name
	} == {
		name: {member: extent.offset for member, extent in layout.extents.items()}
		for name, layout in load(fixture_elfs["dwarf4"]).layouts.items()
		if "<anonymous>@" not in name
	}


def test_an_atomic_function_pointer_member_is_a_slot(fixture_elfs: dict[str, Path]) -> None:
	program = load(fixture_elfs["atomic"])
	(target,) = (
		function.address for function in program.functions.values() if function.name == "target"
	)
	assert [
		(render_path(assignment.path), assignment.candidates) for assignment in assignments(program)
	] == [("atomic_ops.run", frozenset({target}))]


def test_load_layouts(fixture_elfs: dict[str, Path]) -> None:
	program = load(fixture_elfs["pie"])
	assert {key for key in program.layouts if "<anonymous>@" not in key} == {
		"struct ops",
		"struct device",
		"struct device_ops",
		"struct handler_holder",
		"struct node",
		"struct container",
		"struct anon_wrapper",
		"struct embedded_holder",
		"union un",
		"struct bitpacked",
		"anon_t",
	}
	assert sum("<anonymous>@" in key for key in program.layouts) == 2
	assert program.layouts["struct anon_wrapper"].members == (
		StructPointerMember(kind="struct_pointer", name="anon", offset=0, pointee="anon_t"),
	)
	assert program.layouts["struct ops"].members == (
		FunctionPointerMember(
			kind="function_pointer",
			name="open",
			offset=0,
			signature=FunctionSignature(return_type="int", parameters=("void *", "int")),
		),
		FunctionPointerMember(
			kind="function_pointer",
			name="close",
			offset=8,
			signature=FunctionSignature(return_type="int", parameters=("void *",)),
		),
	)
	assert program.layouts["struct device"].members == (
		StructPointerMember(kind="struct_pointer", name="api", offset=0, pointee="struct ops"),
		StructPointerMember(kind="struct_pointer", name="context", offset=8, pointee=None),
		EmbeddedStructMember(
			kind="embedded_struct",
			name="ops",
			offset=16,
			type_name="struct device_ops",
			members=(
				FunctionPointerMember(
					kind="function_pointer",
					name="init",
					offset=0,
					signature=FunctionSignature(return_type="int", parameters=()),
				),
			),
		),
	)
	(inner_type,) = (
		member.type_name
		for member in program.layouts["struct embedded_holder"].members
		if isinstance(member, EmbeddedStructMember)
	)
	assert inner_type.startswith("struct <anonymous>@")
	assert inner_type in program.layouts
	assert program.layouts["struct embedded_holder"].members == (
		EmbeddedStructMember(
			kind="embedded_struct",
			name="inner",
			offset=0,
			type_name=inner_type,
			members=(
				FunctionPointerMember(
					kind="function_pointer",
					name="fn",
					offset=8,
					signature=FunctionSignature(return_type="int", parameters=()),
				),
			),
		),
	)
	assert program.layouts["struct bitpacked"].members == ()
	assert program.layouts["struct device"].extents == {
		"api": MemberExtent(offset=0, size=8, layout=None),
		"context": MemberExtent(offset=8, size=8, layout=None),
		"ops": MemberExtent(offset=16, size=8, layout="struct device_ops"),
	}
	assert program.layouts["struct embedded_holder"].extents == {
		"inner": MemberExtent(offset=0, size=16, layout=inner_type)
	}
	assert program.layouts["union un"].extents == {
		"a": MemberExtent(offset=0, size=4, layout=None),
		"b": MemberExtent(offset=0, size=4, layout=None),
	}
	assert program.layouts["struct bitpacked"].extents == {
		"a": MemberExtent(offset=0, size=None, layout=None),
		"b": MemberExtent(offset=0, size=None, layout=None),
	}


def test_load_declaration_types_attach_to_symtab_objects(fixture_elfs: dict[str, Path]) -> None:
	program = load(fixture_elfs["multi"])
	dev_x = next(
		data_object for data_object in program.objects.values() if data_object.name == "dev_x"
	)
	assert dev_x.type_name == "struct device"


def test_load_objects(fixture_elfs: dict[str, Path]) -> None:
	program = load(fixture_elfs["pie"])
	by_name = {data_object.name: data_object for data_object in program.objects.values()}
	assert by_name["dev_a"].type_name == "struct device"
	assert by_name["dev_a"].size == 24
	assert by_name["plain_cb"].type_name == "function pointer"
	assert by_name["plain_cb"].signature == FunctionSignature(
		return_type="void", parameters=("int",)
	)
	assert by_name["bss_holder"].size == 8
	assert program.pointer_size == 8
	assert program.byte_order == "little"
	assert program.machine == "EM_X86_64"
	assert program.sections


@pytest.mark.image
@pytest.mark.parametrize(
	("operations", "second_type"),
	[
		pytest.param(".byte 0x9f", None, id="stack_value"),
		pytest.param(".byte 0x94, 1, 0x31, 0x1e, 0x30, 0x22, 0x9f", None, id="deref_size"),
		pytest.param(".byte 0x23, 1, 0x94, 1, 0x31, 0x1e, 0x9f", None, id="plus_uconst_deref_size"),
		pytest.param(".byte 0x23; .uleb128 second - first", "int", id="plus_uconst"),
	],
)
def test_a_computed_location_hides_no_object_and_a_merged_variable_is_at_its_offset(
	tmp_path: Path, operations: str, second_type: str | None
) -> None:
	program = load(_object_location_image(tmp_path, f".byte 0x03; .4byte first; {operations}"))
	(first,) = (item for item in program.objects.values() if item.name == "first")
	(second,) = (item for item in program.objects.values() if item.name == "second")
	assert (first.type_name, first.size) == ("int", 4)
	assert (second.type_name, second.size, second.address - first.address) == (second_type, 4, 0x90)


@pytest.mark.image
def test_a_variable_of_a_merged_block_the_linker_dropped_is_no_object(tmp_path: Path) -> None:
	program = load(_object_location_image(tmp_path, ".byte 0x03; .4byte 0; .byte 0x23, 0x24"))
	assert (program.objects[Address(0)].name, Address(0x24) in program.objects) == (
		"vectors",
		False,
	)


@pytest.mark.image
def test_a_computed_location_at_a_symbols_own_address_gives_it_no_type(tmp_path: Path) -> None:
	program = load(_object_location_image(tmp_path, ".byte 0x03; .4byte second; .byte 0x9f"))
	(second,) = (item for item in program.objects.values() if item.name == "second")
	assert (second.type_name, second.size) == (None, 4)


@pytest.fixture(scope="module")
def shared_addresses(tmp_path_factory: pytest.TempPathFactory) -> Program:
	return load(
		build_cortex_m3(
			(FIXTURES / "reproducers" / "shared_addresses.c",),
			tmp_path_factory.mktemp("shared_addresses") / "image.elf",
			"-g",
			"-gstrict-dwarf",
			"-O2",
			"-ffunction-sections",
			"-fdata-sections",
			"-Wl,--gc-sections,--sort-section=name",
		)
	)


@pytest.mark.image
def test_a_variable_the_linker_dropped_does_not_hide_the_vector_table(
	shared_addresses: Program,
) -> None:
	table = shared_addresses.objects[Address(0)]
	assert (table.name, table.type_name) == ("vectors", "struct vector_table")
	assert "dropped" not in {item.name for item in shared_addresses.objects.values()}


@pytest.mark.image
def test_a_local_hides_nothing_and_a_static_in_a_function_is_an_object(
	tmp_path: Path,
) -> None:
	program = load(
		build_cortex_m3(
			(FIXTURES / "reproducers" / "shared_addresses.c",),
			tmp_path / "image.elf",
			"-g",
			"-gstrict-dwarf",
			"-O2",
		)
	)
	assert {
		item.name: _Described(item.type_name, item.size)
		for item in program.objects.values()
		if item.name
		in {
			"clock_device",
			"declared_driver",
			"unit.declared_driver",
			"local_open",
			"local_stop",
			"calls",
		}
	} == {
		"clock_device": _Described("struct device", 12),
		"unit.declared_driver": _Described("struct driver", 8),
		"calls": _Described("int", 4),
	}
	assert {
		render_path(assignment.path)
		for assignment in assignments(program)
		if assignment.path[0] != "vectors"
	} == {
		"clock_device.init",
		"clock_device.stop",
		"unit.declared_driver.open",
		"dropped.[0].init",
		"table.[0]",
		"table.[1]",
	}


@pytest.mark.image
def test_an_empty_variable_hides_no_symbol_without_a_variable(shared_addresses: Program) -> None:
	assert {
		item.name: _Described(item.type_name, item.size)
		for item in shared_addresses.objects.values()
		if item.name in {"empty", "table"}
	} == {"table": _Described("function pointer []", 8)}


@pytest.mark.image
def test_a_renamed_table_keeps_the_size_of_its_symbol(shared_addresses: Program) -> None:
	assert {
		item.name: _Described(item.type_name, item.size)
		for item in shared_addresses.objects.values()
		if item.name in {"labelled", "other_name"}
	} == {"labelled": _Described("struct handlers", 12)}


@pytest.mark.image
def test_an_untyped_symbol_gives_a_zeroed_static_its_size(tmp_path: Path) -> None:
	program = load(
		build_cortex_m3(
			(FIXTURES / "reproducers" / "shared_addresses.c",), tmp_path / "image.elf", "-g", "-O0"
		)
	)
	assert {item.name: item.size for item in program.objects.values()}["command_line"] == 128


class _Described(Struct):
	"""What the image says of an object."""

	type_name: str | None
	size: int
	has_signature: bool = False


@pytest.mark.image
@pytest.mark.parametrize(
	("close", "slots"),
	[
		pytest.param("closed", ("first.[0]", "first.[1]"), id="functions"),
		pytest.param("nullptr", (), id="mixed"),
	],
)
def test_an_object_of_two_types_has_none_and_one_of_two_signatures_or_lengths_keeps_its_type(
	tmp_path: Path, close: str, slots: tuple[str, ...]
) -> None:
	program = load(
		build_cortex_m3(
			tuple(FIXTURES / "reproducers" / name for name in ("two_types.c", "two_types_other.c")),
			tmp_path / "image.elf",
			"-g",
			"-O2",
			"-fcommon",
			f"-DCLOSE={close}",
		)
	)
	by_name = {item.name: item for item in program.objects.values()}
	assert {
		name: _Described(
			type_name=by_name[name].type_name,
			size=by_name[name].size,
			has_signature=by_name[name].signature is not None,
		)
		for name in ("first", "nameless", "number", "stored", "hook", "hooks")
	} == {
		"first": _Described(None, 8),
		"nameless": _Described(None, 8),
		"number": _Described(None, 4),
		"stored": _Described(None, 4),
		"hook": _Described("function pointer", 4),
		"hooks": _Described("function pointer []", 16, has_signature=True),
	}
	assert (
		tuple(
			render_path(assignment.path)
			for assignment in assignments(program)
			if assignment.path[0] != "vectors"
		)
		== slots
	)
	assert {
		render_path(item.path): item.reason for item in not_enumerated(program)
	} == dict.fromkeys(("first", "nameless", "stored"), SkipReason.HIDDEN_CODE)


@pytest.mark.image
@pytest.mark.parametrize("order", [1, -1], ids=["named_first", "labelled_first"])
@pytest.mark.parametrize(
	("named", "labelled", "objects", "slots"),
	[
		pytest.param(
			"small_view.c",
			"large_view.c",
			{"first": _Described("struct small", 8)},
			{"first.open": "opened"},
			id="larger",
		),
		pytest.param(
			"named_views.c",
			"labelled_views.c",
			{
				"hook": _Described("unsigned int", 4),
				"entry": _Described("struct tagged", 12),
			},
			{"hook": "opened", "entry.stop": "opened"},
			id="same_size",
		),
	],
)
def test_an_object_keeps_the_type_of_its_symbols_namesake_and_is_listed_for_the_code_of_another(
	tmp_path: Path,
	order: int,
	named: str,
	labelled: str,
	objects: dict[str, _Described],
	slots: dict[str, str],
) -> None:
	program = load(
		build_cortex_m3(
			tuple(FIXTURES / "reproducers" / source for source in (named, labelled)[::order]),
			tmp_path / "image.elf",
			"-g",
			"-O2",
			"-fcommon",
		)
	)
	by_name = {item.name: item for item in program.objects.values()}
	assert {
		name: _Described(by_name[name].type_name, by_name[name].size) for name in objects
	} == objects
	assert _candidate_names(program) == slots
	assert {render_path(item.path): item.reason for item in not_enumerated(program)} == (
		dict.fromkeys(objects, SkipReason.HIDDEN_CODE)
	)


@pytest.mark.image
def test_an_object_of_several_types_may_hide_code_where_one_of_them_may_hold_it(
	tmp_path: Path,
) -> None:
	program = load(
		build_cortex_m3(
			(
				build_cortex_m3_unit(
					FIXTURES / "reproducers" / "plain_words.c",
					tmp_path / "plain_words.o",
					"-g",
					"-fcommon",
				),
				build_cortex_m3_unit(
					FIXTURES / "reproducers" / "cxx_words.cpp",
					tmp_path / "cxx_words.o",
					"-gdwarf-4",
				),
			),
			tmp_path / "image.elf",
		)
	)
	assert {item.name for item in program.objects.values() if item.may_hide_code} == {
		"class_member",
		"private_handler",
		"base_member",
		"virtual_base",
		"member_function",
		"function_reference",
		"pointer_reference",
		"pointer_to_pointer",
		"flexible_array",
		"pointer_array",
		"unknown_size",
	}
	assert {
		item.name: item.type_name
		for item in program.objects.values()
		if item.name.startswith(("plain_", "private_"))
	} == {
		"plain_class": None,
		"plain_reference": None,
		"plain_pointer": None,
		"plain_array": None,
		"private_handler": "struct Private",
	}


@pytest.mark.image
def test_static_members_of_two_classes_keep_their_symbols_names_and_an_empty_array_hides_nothing(
	tmp_path: Path,
) -> None:
	unit = build_cortex_m3_unit(
		FIXTURES / "reproducers" / "static_members.cpp", tmp_path / "unit.o", "-g", "-O2"
	)
	program = load(
		build_cortex_m3((unit,), tmp_path / "image.elf", "-g", "-Wl,--sort-section=name")
	)
	assert {
		render_path(assignment.path)
		for assignment in assignments(program)
		if assignment.path[0] != "vectors"
	} == {"_ZN1A5tableE.open", "_ZN1B5tableE.open", "neighbour.open"}


@pytest.mark.image
def test_a_dropped_variable_does_not_claim_a_symbol_at_address_0(tmp_path: Path) -> None:
	unit = build_cortex_m3_unit(
		FIXTURES / "reproducers" / "dropped_at_zero.c",
		tmp_path / "unit.o",
		"-g",
		"-fdata-sections",
	)
	table = load(build_cortex_m3((unit,), tmp_path / "image.elf", "-Wl,--gc-sections")).objects[
		Address(0)
	]
	assert (table.name, table.type_name) == ("vectors", None)


@pytest.mark.image
def test_clangs_pointers_without_a_size_and_its_names_place_every_slot(tmp_path: Path) -> None:
	program = load(
		build_cortex_m3((FIXTURES / "reproducers" / "clang_variables.S",), tmp_path / "image.elf")
	)
	assert _candidate_names(program) == {
		"table.[0]": "opened",
		"table.[1]": "closed",
		"_ZN1A8handlersB2v2E.runs.[0]": "closed",
		"_ZN1A8handlersB2v2E.runs.[1]": "opened",
		"calls.runs.[0]": "opened",
		"calls.runs.[1]": "opened",
		"endless.[0]": "closed",
		"endless.[1]": "opened",
		"entries.[0].run": "opened",
		"entries.[0].stop": "opened",
		"pair.run": "opened",
	}


@pytest.mark.image
def test_a_type_with_a_function_pointer_at_a_computed_offset_may_hide_code(tmp_path: Path) -> None:
	program = load(
		build_cortex_m3((FIXTURES / "reproducers" / "clang_variables.S",), tmp_path / "image.elf")
	)
	assert {item.name for item in program.objects.values() if item.may_hide_code} == {
		"table",
		"entries",
		"pair",
	}


@pytest.mark.image
def test_a_size_comes_from_the_largest_symbol_or_the_images_pointers(tmp_path: Path) -> None:
	objects = load(
		build_cortex_m3((FIXTURES / "reproducers" / "clang_variables.S",), tmp_path / "image.elf")
	).objects.values()
	assert {item.name: item.size for item in objects if item.name in ("endless", "pair")} == {
		"endless": 8,
		"pair": 8,
	}


@pytest.mark.image
def test_an_untyped_symbol_around_an_object_does_not_come_before_it(tmp_path: Path) -> None:
	objects = load(
		build_cortex_m3(
			(FIXTURES / "reproducers" / "enclosing_symbol.c",), tmp_path / "image.elf", "-g", "-O2"
		)
	).objects
	table = next(address for address, item in objects.items() if item.name == "table")
	block = objects[Address(table - 4)]
	assert (block.name, block.size) == ("block", 12)
	assert covering_object(object_index_of(objects.values()), table) == objects[table]


def _candidate_names(program: Program) -> dict[str, str]:
	return {
		render_path(assignment.path): ", ".join(
			sorted(program.functions[target].name for target in assignment.candidates)
		)
		for assignment in assignments(program)
		if assignment.path[0] != "vectors"
	}


def _object_location_image(directory: Path, second_location: str) -> Path:
	return build_cortex_m3(
		(FIXTURES / "reproducers" / "object_location.S",),
		directory / "image.elf",
		f"-DSECOND_LOCATION={second_location}",
	)


def test_load_rejects_relocatable_objects(fixture_elfs: dict[str, Path]) -> None:
	with pytest.raises(ValueError, match="ET_REL"):
		load(fixture_elfs["object"])


def test_load_propagates_malformed_elf_errors(tmp_path: Path) -> None:
	path = tmp_path / "corrupt.elf"
	path.write_bytes(b"\x7fELF" + b"\0" * 64)
	with pytest.raises(ELFError):
		load(path)


def test_load_reads_an_emit_relocs_link_as_the_same_link_without_them(
	fixture_elfs: dict[str, Path],
) -> None:
	plain = load(fixture_elfs["nopie"])
	emitted = load(fixture_elfs["emit_relocs"])
	assert (
		emitted.functions,
		emitted.objects,
		emitted.layouts,
		emitted.relocations,
		emitted.sections,
		address_taken(emitted),
	) == (
		plain.functions,
		plain.objects,
		plain.layouts,
		plain.relocations,
		plain.sections,
		address_taken(plain),
	)


def test_load_keeps_an_emit_relocs_links_references_and_the_functions_they_take(
	fixture_elfs: dict[str, Path],
) -> None:
	plain = load(fixture_elfs["nopie"])
	emitted = load(fixture_elfs["emit_relocs"])
	assert (
		plain.link_references,
		frozenset(reference.kind for reference in emitted.link_references),
		sorted(emitted.functions[address].name for address in linked_address_taken(emitted)),
	) == (
		(),
		frozenset(ReferenceKind),
		["main", "plain_target", "undef_ptr_target"],
	)


def test_load_reads_the_spans_of_each_inlined_copy_of_a_function(tmp_path: Path) -> None:
	source = tmp_path / "inline.c"
	source.write_text(
		"[[gnu::always_inline]] static inline int twice(int const x) {\n"
		"\treturn x * 2;\n"
		"}\n\n"
		"int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {\n"
		"\treturn twice(argc);\n"
		"}\n"
	)
	subprocess.run(
		[*host_cc("-g", "-O2", "-no-pie"), str(source), "-o", str(tmp_path / "inline.elf")],
		check=True,
		capture_output=True,
	)
	program = load(tmp_path / "inline.elf")
	(main,) = (function for function in program.functions.values() if function.name == "main")
	assert (
		"twice" in {function.name for function in program.functions.values()},
		bool(program.inlined["twice"]),
		all(
			main.address <= inlined.start < inlined.end <= main.address + main.size
			for inlined in program.inlined["twice"]
		),
	) == (False, True, True)


@pytest.mark.image
def test_load_reads_the_ranges_of_zephyrs_inlined_static_thread_start(
	zephyr_fixtures: Path,
) -> None:
	assert load(zephyr_fixtures / "sensor-threads" / "zephyr" / "zephyr.elf").inlined[
		"z_init_static_threads"
	] == (span(0x1F32, 0x1F4E), span(0x1F68, 0x1FDC))


@pytest.mark.parametrize("literals", ["-mslow-flash-data", "-mpure-code"])
def test_a_cortex_m3_link_takes_the_functions_its_movw_movt_pairs_address(
	tmp_path: Path, literals: str
) -> None:
	program = load(
		build_cortex_m3(
			(FIXTURES / "reproducers" / "code_address_callback.c",),
			tmp_path / "image.elf",
			"-O2",
			literals,
			"-Wl,--emit-relocs",
		)
	)
	assert sorted(program.functions[address].name for address in linked_address_taken(program)) == [
		"deep",
		"fault",
		"reset",
		"small",
	]


def test_an_x86_64_link_leaves_the_functions_it_references_through_a_section_to_the_byte_scan(
	fixture_elfs: dict[str, Path],
) -> None:
	emitted = load(fixture_elfs["emit_relocs"])
	through_a_section = Counter(
		emitted.functions[function].name
		for reference in emitted.link_references
		if reference.kind is ReferenceKind.ADDRESS
		and not reference.symbol
		and (function := read_pointer(emitted, reference.slot, None)) is not None
		and function in emitted.functions
	)
	assert (
		through_a_section,
		{
			emitted.functions[address].name
			for address in address_taken(emitted) - linked_address_taken(emitted)
		}
		>= through_a_section.keys(),
	) == (
		Counter(
			{
				"dev_init": 3,
				"frame_dummy": 1,
				"__do_global_dtors_aux": 1,
				"driver_a_open": 1,
				"driver_a_close": 1,
				"driver_b_open": 1,
				"driver_b_close": 1,
				"node_fn": 1,
				"anon_fn": 1,
			}
		),
		True,
	)


@pytest.mark.parametrize(
	("relocations", "table"),
	[
		pytest.param(ArmRelocation, ENUM_RELOC_TYPE_ARM, id="arm"),
		pytest.param(X64Relocation, ENUM_RELOC_TYPE_x64, id="x86-64"),
		pytest.param(I386Relocation, ENUM_RELOC_TYPE_i386, id="i386"),
	],
)
def test_each_relocation_type_dctr_classifies_has_the_elf_abi_number(
	relocations: type[IntEnum], table: Mapping[str, int]
) -> None:
	assert [(member.name, member.value) for member in relocations] == [
		(member.name, table[member.name]) for member in relocations
	]


def test_load_rejects_unknown_machines(tmp_path: Path, fixture_elfs: dict[str, Path]) -> None:
	path = tmp_path / "aarch64.elf"
	data = bytearray(fixture_elfs["nopie"].read_bytes())
	data[18:20] = (183).to_bytes(2, "little")  # EM_AARCH64
	path.write_bytes(data)
	with pytest.raises(ValueError, match="EM_AARCH64"):
		load(path)


def test_load_rel_elf_reads_in_field_addends(tmp_path: Path) -> None:
	path = tmp_path / "rel.elf"
	path.write_bytes(_rel_elf())
	program = load(path)
	assert program.relocations == (
		Relocation(slot=Address(0x1000), target=Address(0x1044), addend=0x44, type_name="R_386_32"),
		Relocation(slot=Address(0x2000), target=Address(0), addend=0, type_name="R_386_RELATIVE"),
	)
	assert program.sections[Address(0x1000)].data == b"\x44\x10\x00\x00"


_GLOBAL_FUNCTION = 0x12
_SHF_ALLOC = 0x2
_GLOBAL_OBJECT = 0x11
_SHN_ABS = 0xFFF1


class _Symbol(Struct):
	name: str
	value: int
	size: int
	info: int = _GLOBAL_FUNCTION
	section_index: int = 1


def _rel_elf(symbols: tuple[_Symbol, ...] = (_Symbol(name="fn", value=0x1000, size=4),)) -> bytes:
	shstrtab = b"\0.text\0.rel.text\0.symtab\0.shstrtab\0.strtab\0.bss\0.extra\0.rel.extra\0"
	strtab = b"\0" + b"".join(symbol.name.encode() + b"\0" for symbol in symbols)
	sections_data = (
		b"\x44\0\0\0",
		struct.pack("<II", 0x1000, (1 << 8) | 1) + struct.pack("<II", 0x2000, 8),
		b"\0" * 16
		+ b"".join(
			struct.pack(
				"<IIIBBH", name, symbol.value, symbol.size, symbol.info, 0, symbol.section_index
			)
			for symbol, name in zip(
				symbols,
				accumulate((len(symbol.name) + 1 for symbol in symbols), initial=1),
				strict=False,
			)
		),
		shstrtab,
		strtab,
		b"\0\0\0\0",
		struct.pack("<II", 0x3000, (1 << 8) | 1),
	)
	offsets: list[int] = []
	offset = 52
	for data in sections_data:
		offsets.append(offset)
		offset += len(data)
	header = struct.pack(
		"<16sHHIIIIIHHHHHH",
		b"\x7fELF\x01\x01\x01\0" + b"\0" * 8,
		2,
		3,
		1,
		0x1000,
		0,
		offset,
		0,
		52,
		0,
		0,
		40,
		9,
		4,
	)
	sections = (
		(0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
		(1, 1, 0x6, 0x1000, offsets[0], 4, 0, 0, 4, 0),
		(7, 9, _SHF_ALLOC, 0, offsets[1], 16, 3, 1, 4, 8),
		(17, 2, 0, 0, offsets[2], 16 * (1 + len(symbols)), 5, 1, 4, 16),
		(25, 3, 0, 0, offsets[3], len(shstrtab), 0, 0, 1, 0),
		(34, 3, 0, 0, offsets[4], len(strtab), 0, 0, 1, 0),
		(41, 8, 0x3, 0x2000, 0, 4, 0, 0, 4, 0),
		(46, 1, 0, 0x3000, offsets[5], 4, 0, 0, 1, 0),
		(53, 9, _SHF_ALLOC, 0, offsets[6], 8, 3, 7, 4, 8),
	)
	shdrs = b"".join(struct.pack("<IIIIIIIIII", *section) for section in sections)
	return header + b"".join(sections_data) + shdrs


def test_load_skips_symtab_functions_at_address_zero_and_one(tmp_path: Path) -> None:
	path = tmp_path / "phantom.elf"
	path.write_bytes(_rel_elf((_Symbol(name="fn", value=1, size=4),)))
	program = load(path)
	assert Address(1) not in program.functions
	assert Address(0) not in program.functions


@pytest.mark.parametrize(
	"symbols",
	[
		(_Symbol(name="real", value=0x1000, size=4), _Symbol(name="alias", value=0x1000, size=0)),
		(_Symbol(name="alias", value=0x1000, size=0), _Symbol(name="real", value=0x1000, size=4)),
	],
	ids=["alias-last", "alias-first"],
)
def test_load_keeps_the_largest_same_address_function_symbol(
	tmp_path: Path, symbols: tuple[_Symbol, ...]
) -> None:
	path = tmp_path / "alias.elf"
	path.write_bytes(_rel_elf(symbols))
	assert load(path).functions[Address(0x1000)] == Function(
		name="real", address=Address(0x1000), size=4, signature=None
	)


def test_load_skips_absolute_object_symbols(tmp_path: Path) -> None:
	path = tmp_path / "absolute.elf"
	path.write_bytes(
		_rel_elf(
			(
				_Symbol(name="fn", value=0x1000, size=4),
				_Symbol(
					name="CONFIG_X",
					value=0x2000,
					size=0,
					info=_GLOBAL_OBJECT,
					section_index=_SHN_ABS,
				),
			)
		)
	)
	assert Address(0x2000) not in load(path).objects


@pytest.mark.image
@pytest.mark.parametrize("elf", ["hello/zephyr/zephyr.elf", "sensor-two-impl/zephyr/zephyr.elf"])
def test_load_arm_fixture_has_no_absolute_symbol_objects(zephyr_fixtures: Path, elf: str) -> None:
	program = load(zephyr_fixtures / elf)
	assert [
		data_object.name
		for data_object in program.objects.values()
		if data_object.name.startswith(("CONFIG_", "___"))
	] == []


@pytest.mark.image
def test_defined_function_names_include_locals_and_aliases(zephyr_fixtures: Path) -> None:
	names = defined_function_names(zephyr_fixtures / "sensor-two-impl" / "zephyr" / "zephyr.elf")
	assert {"ready_thread", "z_sched_ready_locked", "memcpy", "vfprintf"} <= names
	assert "__aeabi_uldivmod" not in names


def test_defined_function_names_of_a_stripped_image_are_empty(
	tmp_path: Path, fixture_elfs: dict[str, Path]
) -> None:
	stripped = tmp_path / "stripped.elf"
	subprocess.run(
		["strip", "--strip-all", "-o", str(stripped), str(fixture_elfs["nopie"])],
		check=True,
		capture_output=True,
	)
	assert defined_function_names(stripped) == frozenset()


@pytest.mark.image
@pytest.mark.parametrize(
	"elf",
	[
		"hello/zephyr/zephyr.elf",
		"sensor-two-impl/zephyr/zephyr.elf",
		"counter-su/zephyr/zephyr.exe",
	],
)
def test_committed_images_name_every_function_and_parameter(
	zephyr_fixtures: Path, elf: str
) -> None:
	functions = load(zephyr_fixtures / elf).functions.values()
	assert [function.address for function in functions if function.name == "<anonymous>"] == []
	assert [
		function.name
		for function in functions
		if function.signature is not None and "<unknown>" in function.signature.parameters
	] == []


@pytest.mark.image
@pytest.mark.parametrize("elf", ["hello/zephyr/zephyr.elf", "sensor-two-impl/zephyr/zephyr.elf"])
def test_committed_arm_images_hold_one_function_per_entry_point(
	zephyr_fixtures: Path, elf: str
) -> None:
	entry_points = Counter(
		aligned(function.address) for function in load(zephyr_fixtures / elf).functions.values()
	)
	assert [address for address, count in entry_points.items() if count > 1] == []


@pytest.mark.image
@pytest.mark.parametrize(
	("elf", "writable", "read_only"),
	[
		("hello/zephyr/zephyr.elf", "datas", ("text", "rodata", "device_area")),
		("counter-su/zephyr/zephyr.exe", ".data", (".text", ".rodata", "device_area")),
		pytest.param(
			"counter-su/zephyr/zephyr.exe",
			".got.plt",
			(".init_array", ".fini_array", ".dynamic", ".got"),
			id="relro-sections-are-read-only-and-got-plt-straddles-the-end",
		),
	],
)
def test_committed_images_mark_data_writable_and_code_read_only(
	zephyr_fixtures: Path, elf: str, writable: str, read_only: tuple[str, ...]
) -> None:
	path = zephyr_fixtures / elf
	with path.open("rb") as stream:
		starts = {
			section.name: Address(section.header.sh_addr)
			for section in ELFFile(stream).iter_sections()
		}
	sections = load(path).sections
	assert sections[starts[writable]].writable
	assert [name for name in read_only if sections[starts[name]].writable] == []


def test_load_marks_relro_sections_read_only(fixture_elfs: dict[str, Path]) -> None:
	with fixture_elfs["nopie"].open("rb") as stream:
		starts = {
			section.name: Address(section.header.sh_addr)
			for section in ELFFile(stream).iter_sections()
		}
	sections = load(fixture_elfs["nopie"]).sections
	assert not sections[starts[".data.rel.ro"]].writable
	assert sections[starts[".data"]].writable


@pytest.mark.image
@pytest.mark.parametrize(
	("elf", "first_code_data"),
	[
		("hello/zephyr/zephyr.elf", 0xFC),
		("counter-su/zephyr/zephyr.exe", None),
	],
)
def test_load_records_data_in_code_from_mapping_symbols(
	zephyr_fixtures: Path, elf: str, first_code_data: int | None
) -> None:
	spans = load(zephyr_fixtures / elf).data_in_code
	assert (
		first_code_data in {data.start for data in spans}
		if first_code_data is not None
		else spans == ()
	)
	assert spans == tuple(sorted(spans))


@pytest.mark.image
@pytest.mark.parametrize("elf", ["hello/zephyr/zephyr.elf", "counter-su/zephyr/zephyr.exe"])
def test_load_records_no_a32_code_outside_a32_images(zephyr_fixtures: Path, elf: str) -> None:
	assert load(zephyr_fixtures / elf).arm_code == ()


def test_load_records_a32_code_from_mapping_symbols(tmp_path: Path) -> None:
	program = load(
		build_cortex_a15(
			(Path(__file__).parent / "fixtures" / "reproducers" / "top_argument.c",),
			tmp_path / "image.elf",
			"-O2",
		)
	)
	assert program.arm_code == tuple(sorted(program.arm_code))
	assert {
		instruction_set_at(program, function.address) for function in program.functions.values()
	} == {InstructionSet.A32}


def test_a_layout_sizes_an_array_member_by_its_counts(fixture_elfs: dict[str, Path]) -> None:
	layouts = load(fixture_elfs["arrays"]).layouts
	assert {
		name: {member: extent.size for member, extent in layouts[name].extents.items()}
		for name in ("struct bus", "struct tailed", "struct indirection")
	} == {
		"struct bus": {"id": 4, "filters": 32, "hooks": 16, "grid": 32, "levels": 8},
		"struct tailed": {"count": 4, "tail": None},
		"struct indirection": {
			"handlers": 8,
			"filter_refs": 8,
			"filter_rows": 8,
			"names": 8,
			"levels": 8,
			"pairs": 32,
		},
	}


def test_load_records_pointer_valued_array_members(fixture_elfs: dict[str, Path]) -> None:
	layouts = load(fixture_elfs["arrays"]).layouts
	callback = FunctionPointerMember(
		kind="function_pointer",
		name=None,
		offset=0,
		signature=FunctionSignature(return_type="void", parameters=()),
	)
	assert layouts["struct bus"].members == (
		ArrayMember(
			kind="array",
			name="filters",
			offset=8,
			count=2,
			stride=16,
			element=EmbeddedStructMember(
				kind="embedded_struct",
				name=None,
				offset=0,
				type_name="struct filter",
				members=(
					FunctionPointerMember(
						kind="function_pointer",
						name="rx_cb",
						offset=0,
						signature=FunctionSignature(return_type="void", parameters=()),
					),
					StructPointerMember(
						kind="struct_pointer", name="cb_arg", offset=8, pointee=None
					),
				),
			),
		),
		ArrayMember(kind="array", name="hooks", offset=40, count=2, stride=8, element=callback),
		ArrayMember(
			kind="array",
			name="grid",
			offset=56,
			count=2,
			stride=16,
			element=ArrayMember(
				kind="array", name=None, offset=0, count=2, stride=8, element=callback
			),
		),
	)
	assert layouts["struct tailed"].members == (
		SkippedMember(kind="skipped", name="tail", offset=8, reason=SkipReason.UNSIZED_ARRAY),
	)


def test_load_names_anonymous_types_by_typedef_or_by_their_die(
	fixture_elfs: dict[str, Path],
) -> None:
	program = load(fixture_elfs["anonymous"])
	objects = {data_object.name: data_object for data_object in program.objects.values()}
	assert {key for key in program.layouts if "<anonymous>@" not in key} == {
		"anon_ops_t",
		"struct anon_ops_holder",
		"struct visitor",
	}
	assert objects["anon_ops"].type_name == "anon_ops_t"
	assert objects["bare_anon"].type_name != objects["anonymous_state"].type_name
	assert {objects["bare_anon"].type_name, objects["anonymous_state"].type_name} <= set(
		program.layouts
	)
	assert [
		member.signature.parameters
		for member in program.layouts["struct visitor"].members
		if isinstance(member, FunctionPointerMember) and member.signature is not None
	] == [("struct <anonymous> *",), ("anon_ops_t *",)]


@pytest.mark.image
def test_the_build_attributes_name_the_arm_core_and_other_machines_have_none(
	zephyr_fixtures: Path, fixture_elfs: dict[str, Path]
) -> None:
	assert (
		load(zephyr_fixtures / "sensor-threads" / "zephyr" / "zephyr.elf").arm_core,
		load(fixture_elfs["nopie"]).arm_core,
	) == (ArmCore(profile=ArmProfile.MICROCONTROLLER, floating_point=False), None)
