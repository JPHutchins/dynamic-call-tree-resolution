# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Every function pointer that an image's debug information places is a slot, or listed."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import pytest

from dynamic_call_tree_resolution import SkipReason, load, not_enumerated
from dynamic_call_tree_resolution.model import render_path
from tests.generated_pairs import Sharing, Units, units_sharing
from tests.placed_code import unlisted_function_pointers
from tests.toolchains import FIXTURES, build_cortex_m3, build_cortex_m3_unit

if TYPE_CHECKING:
	from pathlib import Path

_REPRODUCERS: Final = FIXTURES / "reproducers"
_LINKED_TOGETHER: Final = (
	("small_view.c", "large_view.c"),
	("named_views.c", "labelled_views.c"),
	("two_types.c", "two_types_other.c"),
	("written_view.c", "words_view.c"),
	("run_handler.c", "stop_handler.c"),
	("small_handler.c", "table_handler.c"),
	("record_view.c", "thread_through_local.c"),
	("empty_neighbour.c", "thread_through_local.c"),
	("plain_words.c", "cxx_words.cpp"),
)
_LINKED_ALONE: Final = tuple(
	(source.name,)
	for source in sorted(_REPRODUCERS.iterdir())
	if source.suffix in (".c", ".cpp", ".S")
	and "main" in source.read_text()
	and source.name
	not in {
		"small_view.c",
		"large_view.c",
		"two_types.c",
		"written_view.c",
		"run_handler.c",
		"small_handler.c",
		"object_location.S",
		"x86_64_subregister.c",
	}
)


@pytest.mark.image
@pytest.mark.parametrize(
	"sources",
	[*_LINKED_ALONE, *_LINKED_TOGETHER, *((second, first) for first, second in _LINKED_TOGETHER)],
	ids="-".join,
)
def test_no_function_pointer_of_a_reproducer_is_left_out(
	tmp_path: Path, sources: tuple[str, ...]
) -> None:
	assert unlisted_function_pointers(_image(tmp_path, *sources)) == ()


@pytest.mark.image
@pytest.mark.parametrize("order", [1, -1], ids=["first_unit_first", "second_unit_first"])
@pytest.mark.parametrize("sharing", Sharing)
def test_no_function_pointer_of_an_object_that_two_units_describe_is_left_out(
	tmp_path: Path, sharing: Sharing, order: int
) -> None:
	assert (
		unlisted_function_pointers(_image_of_units(tmp_path, units_sharing(sharing), order)) == ()
	)


@pytest.mark.image
@pytest.mark.parametrize("order", [1, -1], ids=["first_unit_first", "second_unit_first"])
@pytest.mark.parametrize(
	("units", "listed"),
	[
		pytest.param(
			Units(
				first="struct handler { int (*run)(int); };\n"
				"static int opened(int const value) { return value; }\n"
				"struct handler hook = {opened};\n"
				"int main(void) { return 0; }\n",
				second="struct handler { int (**table)(int); int (*stop)(int); };\n"
				"struct handler other;\n",
			),
			{"hook"},
			id="pointer_to_a_pointer",
		),
		pytest.param(
			Units(
				first="struct h { int n; int (*e[])(int); };\n"
				"static int f(int const value) { return value; }\n"
				"struct h hooks = {3, {f, f, f}};\n"
				"int main(void) { return 0; }\n",
				second="struct h { int n; int (*e)(int); };\nstruct h hooks;\n",
			),
			{"hooks"},
			id="array_of_unknown_length",
		),
		pytest.param(
			Units(
				first="struct tabled { int (**table)(int); int n; };\n"
				"struct tabled hooks;\n"
				"int main(void) { return 0; }\n",
				second="struct direct { int (*run)(int); int n; };\n"
				"static int opened(int const value) { return value; }\n"
				'struct direct view __asm__("hooks") = {opened, 1};\n',
			),
			{"hooks"},
			id="label",
		),
		pytest.param(
			Units(
				first="struct handler { int (**table)(int); };\n"
				"struct handler hook;\n"
				"int main(void) { return 0; }\n",
				second="struct handler { int (*run)(int); int (*stop)(int); };\n"
				"struct handler other;\n",
			),
			{"hook"},
			id="only_a_pointer_to_a_pointer",
		),
		pytest.param(
			Units(
				first="struct tabled { int n; int (**tables[])(int); };\n"
				"static int opened(int const value) { return value; }\n"
				"static int (*table[])(int) = {opened};\n"
				"struct tabled hooks = {1, {table}};\n"
				"int main(void) { return 0; }\n",
				second="struct direct { int n; int (*runs[])(int); };\n"
				'struct direct view __asm__("hooks");\n',
			),
			{"hooks"},
			id="array_of_another_type",
		),
		pytest.param(
			Units(
				first="struct tabled { int (**table)(int); int n; };\n"
				"struct tabled hooks[1];\n"
				"int main(void) { return 0; }\n",
				second="struct larger { int (**table)(int); int n; int (**last)(int); };\n"
				'struct larger view __asm__("hooks");\n',
			),
			{"hooks"},
			id="pointer_to_a_pointer_in_a_partial_element",
		),
		pytest.param(
			Units(
				first="struct row { int n; int (*runs[])(int); };\n"
				"static int opened(int const value) { return value; }\n"
				"extern struct row block;\n"
				'__asm__(".pushsection .data.block\\n.type block, %object\\n.size block, 16\\n"\n'
				'"block: .4byte 1, 2\\n.popsection");\n'
				"[[gnu::noinline]] int call(int const value) {\n"
				'\t[[gnu::section(".data.block")]] static struct row inner __asm__(".Linner")'
				" = {1, {opened}};\n"
				"\tinner.n += value;\n"
				"\treturn inner.runs[0](value) + block.n;\n"
				"}\n"
				"int main(void) { return call(1); }\n",
				second="int other;\n",
			),
			{"block"},
			id="array_of_the_same_type_inside",
		),
	],
)
def test_an_object_that_two_units_describe_differently_is_listed(
	tmp_path: Path, units: Units, listed: set[str], order: int
) -> None:
	image = _image_of_units(tmp_path, units, order)
	assert unlisted_function_pointers(image) == ()
	assert listed <= {
		item.path[0]
		for item in not_enumerated(load(image))
		if item.reason == SkipReason.HIDDEN_CODE
	}


@pytest.mark.image
@pytest.mark.parametrize(("order", "listed"), [(1, {"other"}), (-1, {"hook"})])
def test_an_object_with_a_structure_inside_that_two_units_describe_differently_is_listed(
	tmp_path: Path, order: int, listed: set[str]
) -> None:
	outer = "struct handler { int n; struct table inside; };"
	units = Units(
		first=f"struct table {{ int size; int (**entries)(int); }};\n{outer}\n"
		"struct handler hook;\n"
		"int main(void) { return 0; }\n",
		second=f"struct table {{ int (**entries)(int); int size; }};\n{outer}\n"
		"struct handler other;\n",
	)
	assert {
		item.path[0]
		for item in not_enumerated(load(_image_of_units(tmp_path, units, order)))
		if item.reason == SkipReason.HIDDEN_CODE
	} == listed


@pytest.mark.image
@pytest.mark.parametrize(
	("sources", "listed"),
	[
		pytest.param(("labelled_static.c",), {"the_hook"}, id="static_with_a_label"),
		pytest.param(("written_view.c", "words_view.c"), {"first"}, id="written_at_run_time"),
		pytest.param(("enclosed_static.c",), {"block"}, id="static_in_another_object"),
		pytest.param(("larger_symbol.c",), {"first", "second"}, id="larger_symbol"),
		pytest.param(("run_handler.c", "stop_handler.c"), {"hook"}, id="types_of_one_name"),
		pytest.param(("small_handler.c", "table_handler.c"), {"hooks"}, id="partial_element"),
		pytest.param(
			("lone_classes.cpp",),
			{"methods", "hook", "hooks", "derived", "holder"},
			id="cxx_classes",
		),
	],
)
def test_an_object_that_may_hold_code_without_a_slot_is_listed(
	tmp_path: Path, sources: tuple[str, ...], listed: set[str]
) -> None:
	assert {
		item.path[0]
		for item in not_enumerated(load(_image(tmp_path, *sources)))
		if item.reason == SkipReason.HIDDEN_CODE
	} == listed


@pytest.mark.image
def test_an_object_is_listed_beside_its_members(tmp_path: Path) -> None:
	program = load(_image(tmp_path, "run_handler.c", "stop_handler.c"))
	assert {render_path(item.path) for item in not_enumerated(program)} == {"hook", "hook.table"}


def _image_of_units(directory: Path, units: Units, order: int) -> Path:
	first = directory / "first.c"
	second = directory / "second.c"
	first.write_text(units.first)
	second.write_text(units.second)
	return build_cortex_m3(
		(first, second)[::order],
		directory / "image.elf",
		"-g",
		"-O2",
		"-fcommon",
		"-Wno-missing-braces",
	)


def _image(directory: Path, *sources: str) -> Path:
	return build_cortex_m3(
		tuple(
			build_cortex_m3_unit(_REPRODUCERS / source, directory / f"{source}.o", "-g", "-O2")
			if source.endswith(".cpp")
			else _REPRODUCERS / source
			for source in sources
		),
		directory / "image.elf",
		"-g",
		"-O2",
		"-fcommon",
		"-DCLOSE=closed",
	)
