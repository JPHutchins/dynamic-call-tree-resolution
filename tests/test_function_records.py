# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Bounds of programs whose ``.su`` and ``.ci`` names don't tell which function has the record (#377).

Each program fills the stack with a pattern, makes its calls, and prints how deep they went, so the
expected bound is what QEMU measured.
"""

from __future__ import annotations

import subprocess
from enum import StrEnum
from itertools import chain, product
from typing import TYPE_CHECKING, Final, assert_never

import msgspec
import pytest
from salix import Struct, replace

from dynamic_call_tree_resolution import BoundedStack, StackEntryReport, UnboundedStack, load
from dynamic_call_tree_resolution.callgraph import callgraph_files
from dynamic_call_tree_resolution.cli import stack
from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.identity import joined_to_image, stack_names
from dynamic_call_tree_resolution.linker import GC_LISTING, MAP
from dynamic_call_tree_resolution.stack_usage import stack_usage_files
from tests.toolchains import (
	ARM_HARNESS,
	CORTEX_M3_HARNESS,
	FIXTURES,
	run_cortex_m3,
)

if TYPE_CHECKING:
	from collections.abc import Iterator, Mapping
	from pathlib import Path

	from _pytest.mark.structures import ParameterSet

_RECORDS = ("-fstack-usage", "-fcallgraph-info=su,da")


class Unit(Struct):
	"""One compilation of a program."""

	source: str
	text: str
	flags: tuple[str, ...] = ()
	recorded: bool = True
	object: str | None = None
	"""Where its records go, for a source that a program compiles more than once."""


class Program(Struct):
	"""A program that calls what it names, and what its row must then say."""

	name: str
	units: tuple[Unit, ...]
	exact: bool = True
	exact_when_collected: bool = True
	"""Whether the bound is still exact when the linker drops what nothing calls."""


class Naming(StrEnum):
	"""How a build names its sources and its records."""

	ONE_COMMAND = "one command"
	RELATIVE = "relative sources"
	ABSOLUTE = "absolute sources"


def _function(name: str, body: str, declaration: str = "static void") -> str:
	return (
		f"[[gnu::noinline, gnu::used]] {declaration} {name}(void) {{\n"
		f'\t{body}\n\tobserve("{name}");\n}}\n'
	)


def _frame(name: str, size: int, declaration: str = "void") -> str:
	return _function(
		name, f"char volatile space[{size}];\n\tspace[0] = 1;\n\t(void) space[0];", declaration
	)


def _alias(name: str, function: str, attribute: str = "") -> str:
	return f'[[{attribute}gnu::alias("{function}")]] void {name}(void);\n'


def _declared(*names: str) -> str:
	return "".join(f"void {name}(void);\n" for name in names)


def _main(*calls: str) -> str:
	return "".join(
		(
			"int main(\n\t[[maybe_unused]] int argc,\n",
			"\t[[maybe_unused]] char * argv[argc + 1]\n) {\n\tpaint_stack();\n",
			*(f"\t{call}();\n" for call in calls),
			"\tobserve_stack_depth();\n\treturn 0;\n}\n",
		)
	)


_INCLUDE = '#include "stack_depth.h"\n'


def _source(*parts: str) -> str:
	return "".join((_INCLUDE, *parts))


_HIDDEN = (_frame("deep", 256), _function("hidden", "deep();"))


def _one_alias(alias: str, attribute: str, called: str) -> Program:
	return Program(
		name=f"{attribute or 'strong '}{alias} called as {called}".replace("gnu::weak, ", "weak "),
		units=(
			Unit(
				source="t.c",
				text=_source(*_HIDDEN, _alias(alias, "hidden", attribute), _main(called)),
			),
		),
	)


def _calls_elsewhere(name: str, units: tuple[Unit, ...], *calls: str) -> Program:
	return Program(
		name=f"{name}, {' and '.join(calls)} called",
		units=(*units, Unit(source="m.c", text=_source(_declared(*calls), _main(*calls)))),
	)


def _either_called(name: str, *units: Unit) -> tuple[Program, ...]:
	return tuple(_calls_elsewhere(name, units, called) for called in ("public_a", "public_b"))


def _aliased(source: str, suffix: str, size: int, *, recorded: bool = True) -> Unit:
	return Unit(
		source=source,
		text=_source(
			_frame(f"deep_{suffix}", size),
			_function("hidden", f"deep_{suffix}();"),
			_alias(f"public_{suffix}", "hidden"),
		),
		recorded=recorded,
	)


_FROM_ONE_LINE = Unit(
	source="t.c",
	text=_source(
		_frame("deep_a", 64),
		_frame("deep_b", 256),
		"#define MAKE(suffix) \\\n"
		"\t[[gnu::noinline, gnu::used]] static void hidden_##suffix(void) { \\\n"
		'\t\tdeep_##suffix(); observe("hidden"); \\\n\t} \\\n'
		'\t[[gnu::alias("hidden_" #suffix)]] void public_##suffix(void);\n'
		"#define MAKE_BOTH MAKE(a) MAKE(b)\n"
		"MAKE_BOTH\n",
	),
)

_FOLDED = Unit(
	source="t.c",
	text=_source(
		_frame("deep", 256),
		*(
			f'[[gnu::used]] static void {name}(void) {{\n\tdeep();\n\t__asm__ volatile ("nop");\n}}\n'
			for name in ("kept", "folded")
		),
		_alias("a_public", "folded"),
		"void (* volatile const table[])(void) = {kept, folded, a_public};\n",
	),
)

_FRAMES = Unit(source="d.c", text=_source(_frame("deep_a", 64), _frame("deep_b", 256)))


def _compiled_twice(*, recorded: tuple[bool, bool]) -> tuple[Unit, ...]:
	return (
		_FRAMES,
		*(
			Unit(
				source="t.c",
				text=_source(
					"void DEEP(void);\n",
					_function("hidden", "DEEP();"),
					'[[gnu::alias("hidden")]] void PUBLIC(void);\n',
				),
				flags=(f"-DDEEP=deep_{suffix}", f"-DPUBLIC=public_{suffix}"),
				object=f"{suffix}/t",
				recorded=has_records,
			)
			for suffix, has_records in zip(("a", "b"), recorded, strict=True)
		),
	)


def _weak_hook(body: str = "") -> str:
	return _function("hook", body, "[[gnu::weak]] void")


_PROGRAMS = (
	*(
		_one_alias(alias, attribute, alias)
		for alias, attribute in product(("a_public", "z_public"), ("", "gnu::weak, "))
	),
	*(
		_one_alias(alias, attribute, "hidden")
		for alias, attribute in product(("a_public", "z_public"), ("", "gnu::weak, "))
	),
	_calls_elsewhere(
		"an alias of another file",
		(Unit(source="t.c", text=_source(*_HIDDEN, _alias("a_public", "hidden"))),),
		"a_public",
	),
	*_either_called(
		"aliased statics of one name", _aliased("a.c", "a", 64), _aliased("b.c", "b", 256)
	),
	*_either_called(
		"aliased statics of one name in files of one name",
		_aliased("a/t.c", "a", 64),
		_aliased("b/t.c", "b", 256),
	),
	*_either_called(
		"aliased statics of one name, one without records",
		_aliased("a.c", "a", 64),
		_aliased("b.c", "b", 256, recorded=False),
	),
	*_either_called("aliased statics of one line", _FROM_ONE_LINE),
	*_either_called(
		"a source compiled twice, once without records", *_compiled_twice(recorded=(True, False))
	),
	_calls_elsewhere("an alias of a static GCC folded", (_FOLDED,), "a_public"),
	*(
		Program(
			name=f"a source compiled twice, public_{suffix} called",
			units=(
				*_compiled_twice(recorded=(True, True)),
				Unit(
					source="m.c",
					text=_source(_declared(f"public_{suffix}"), _main(f"public_{suffix}")),
				),
			),
			exact=False,
			exact_when_collected=False,
		)
		for suffix in ("a", "b")
	),
	_calls_elsewhere(
		"a global function of a name another file has as a static",
		(
			Unit(
				source="a.c",
				text=_source(
					_frame("deep_a", 64),
					_function("start", "deep_a();"),
					_function("public_a", "start();", "void"),
				),
			),
			Unit(
				source="b.c",
				text=_source(_frame("deep_b", 256), _function("start", "deep_b();", "void")),
			),
		),
		"public_a",
		"start",
	),
	Program(
		name="a weak default replaced, called in its own file",
		units=(
			Unit(source="t.c", text=_source(_weak_hook(), _main("hook"))),
			Unit(
				source="s.c",
				text=_source(_frame("deep", 256), _function("hook", "deep();", "void")),
			),
		),
		exact_when_collected=False,
	),
	Program(
		name="a weak default replaced by a weak function, called in its own file",
		units=(
			Unit(source="s.c", text=_source(_frame("deep", 256), _weak_hook("deep();"))),
			Unit(source="t.c", text=_source(_weak_hook(), _main("hook"))),
		),
		exact_when_collected=False,
	),
)


def _namings(program: Program) -> tuple[Naming, ...]:
	return tuple(
		naming
		for naming in Naming
		if naming is not Naming.ONE_COMMAND
		or all(
			unit.recorded and unit.object is None and "/" not in unit.source
			for unit in program.units
		)
	)


def _collections(naming: Naming) -> tuple[bool, ...]:
	return (False, True) if naming is Naming.RELATIVE else (False,)


def _cells(program: Program) -> Iterator[ParameterSet]:
	return chain.from_iterable(
		(
			pytest.param(
				program,
				naming,
				collected,
				id=f"{program.name}, {naming}{', collected' if collected else ''}",
			)
			for collected in _collections(naming)
		)
		for naming in _namings(program)
	)


def _build(directory: Path, units: tuple[Unit, ...], naming: Naming, *flags: str) -> Path:
	for unit in units:
		(directory / unit.source).parent.mkdir(parents=True, exist_ok=True)
		(directory / unit.source).write_text(unit.text)
	match naming:
		case Naming.ONE_COMMAND:
			inputs = (*_RECORDS, str(ARM_HARNESS), *(unit.source for unit in units))
		case Naming.RELATIVE | Naming.ABSOLUTE:
			inputs = (
				_compiled(directory, str(ARM_HARNESS), "harness", *_RECORDS, *flags),
				*(
					_compiled(
						directory,
						str(directory / unit.source) if naming is Naming.ABSOLUTE else unit.source,
						unit.object or unit.source.removesuffix(".c"),
						*(_RECORDS if unit.recorded else ()),
						*flags,
						*unit.flags,
					)
					for unit in units
				),
			)
		case _ as unreachable:
			assert_never(unreachable)
	return _linked(directory, *flags, *inputs)


def _linked(directory: Path, *arguments: str) -> Path:
	_gcc(
		directory,
		"-nostdlib",
		f"-T{CORTEX_M3_HARNESS / 'cortex_m3.ld'}",
		*arguments,
		"-o",
		"image.elf",
	)
	return directory / "image.elf"


def _compiled(directory: Path, source: str, stem: str, *flags: str) -> str:
	(directory / stem).parent.mkdir(parents=True, exist_ok=True)
	_gcc(directory, "-c", *flags, source, "-o", f"{stem}.o")
	return f"{stem}.o"


def _gcc(directory: Path, *arguments: str) -> bytes:
	return subprocess.run(
		[
			"arm-none-eabi-gcc",
			"-mcpu=cortex-m3",
			"-mthumb",
			"-std=gnu2x",
			"-ffreestanding",
			"-g",
			"-O2",
			f"-I{FIXTURES}",
			*arguments,
		],
		cwd=directory,
		check=True,
		capture_output=True,
	).stderr


def _gxx(directory: Path, *arguments: str) -> None:
	subprocess.run(
		[
			"arm-none-eabi-g++",
			"-mcpu=cortex-m3",
			"-mthumb",
			"-ffreestanding",
			"-fno-exceptions",
			"-fno-rtti",
			"-c",
			*arguments,
		],
		cwd=directory,
		check=True,
		capture_output=True,
	)


_COLLECTED = ("-ffunction-sections", "-Wl,--gc-sections")


def _measured_depth(elf: Path) -> int:
	return int(run_cortex_m3(elf).stdout.splitlines()[-1])


def _bounds(
	capsys: pytest.CaptureFixture[str], build_directory: Path, elf: Path | None
) -> Mapping[str, BoundedStack | UnboundedStack]:
	stack(build_directory, elf=elf, json=True)
	return {
		row.entry: row.bound
		for row in msgspec.json.decode(capsys.readouterr().out, type=tuple[StackEntryReport, ...])
	}


@pytest.mark.parametrize(("program", "naming", "collected"), tuple(flatmap(_cells, _PROGRAMS)))
def test_a_bound_is_the_depth_the_program_reaches_or_none(
	tmp_path: Path,
	capsys: pytest.CaptureFixture[str],
	program: Program,
	naming: Naming,
	collected: bool,
) -> None:
	elf = _build(tmp_path, program.units, naming, *(_COLLECTED if collected else ()))
	match _bounds(capsys, tmp_path, elf)["reset"]:
		case BoundedStack(bytes=bound):
			assert (True, _measured_depth(elf)) == (
				program.exact_when_collected if collected else program.exact,
				bound,
			)
		case UnboundedStack():
			assert not (program.exact_when_collected if collected else program.exact)
		case _ as unreachable:
			assert_never(unreachable)


@pytest.mark.parametrize("naming", [Naming.RELATIVE, Naming.ABSOLUTE])
def test_a_static_is_unbounded_without_debug_information(
	tmp_path: Path, capsys: pytest.CaptureFixture[str], naming: Naming
) -> None:
	bounds = _bounds(
		capsys,
		tmp_path,
		_build(
			tmp_path,
			(
				Unit(
					source="t.c",
					text=_source(*_HIDDEN, _alias("a_public", "hidden"), _main("a_public")),
				),
			),
			naming,
			"-g0",
		),
	)
	assert isinstance(bounds["reset"], UnboundedStack)


@pytest.mark.parametrize(
	("source", "naming", "exact"),
	[
		pytest.param("t.c", Naming.ONE_COMMAND, True, id="one command"),
		pytest.param("t.c", Naming.RELATIVE, True, id="relative source"),
		pytest.param("src/t.c", Naming.ABSOLUTE, True, id="absolute source"),
		pytest.param("t.c", Naming.ABSOLUTE, False, id="absolute source in the build directory"),
	],
)
def test_a_record_of_a_unit_whose_path_was_mapped_needs_more_than_a_file_name(
	tmp_path: Path, capsys: pytest.CaptureFixture[str], source: str, naming: Naming, exact: bool
) -> None:
	elf = _build(
		tmp_path,
		(
			Unit(
				source=source,
				text=_source(*_HIDDEN, _alias("a_public", "hidden"), _main("a_public")),
			),
		),
		naming,
		f"-ffile-prefix-map={tmp_path}=/mapped",
	)
	match _bounds(capsys, tmp_path, elf)["reset"]:
		case BoundedStack(bytes=bound):
			assert (exact, bound) == (True, _measured_depth(elf))
		case UnboundedStack():
			assert not exact
		case _ as unreachable:
			assert_never(unreachable)


def test_frames_without_any_calls_recorded_bound_nothing(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	elf = _build(
		tmp_path,
		(Unit(source="t.c", text=_source(*_HIDDEN, _main("hidden"))),),
		Naming.RELATIVE,
	)
	for callgraph in tmp_path.glob("**/*.ci"):
		callgraph.unlink()
	assert isinstance(_bounds(capsys, tmp_path, elf)["reset"], UnboundedStack)


@pytest.mark.parametrize("naming", list(Naming))
def test_a_static_keeps_its_calls_without_the_image(
	tmp_path: Path, capsys: pytest.CaptureFixture[str], naming: Naming
) -> None:
	depth = _measured_depth(
		_build(
			tmp_path,
			(Unit(source="t.c", text=_source(*_HIDDEN, _main("hidden"))),),
			naming,
		)
	)
	assert _depth(_reset(capsys, tmp_path, None)) == depth


@pytest.mark.image
def test_a_syscall_that_aliases_the_handler_of_missing_ones_has_its_calls(
	zephyr_fixtures: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	build_directory = zephyr_fixtures / "userspace"
	bounds = _bounds(capsys, build_directory, build_directory / "zephyr" / "zephyr.elf")
	assert all(
		isinstance(bounds[entry], UnboundedStack)
		for entry in (
			"supervisor_tid",
			"user_tid",
			"z_idle_threads",
			"z_mrsh_k_object_access_check",
			"z_mrsh_k_poll_signal_init",
			"z_mrsh_k_thread_stack_space_get",
		)
	)


_DEEPER = _source(
	_frame("deep", 256),
	_function("hidden", "deep();"),
	_alias("a_public", "hidden"),
	_main("a_public"),
)


def _reset(
	capsys: pytest.CaptureFixture[str], build_directory: Path, elf: Path | None
) -> BoundedStack | UnboundedStack:
	return _bounds(capsys, build_directory, elf)["reset"]


def _depth(bound: BoundedStack | UnboundedStack) -> int | None:
	match bound:
		case BoundedStack(bytes=depth):
			return depth
		case UnboundedStack():
			return None
		case _ as unreachable:
			assert_never(unreachable)


def test_a_global_of_a_statics_name_proves_nothing_of_it(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	unlinked = Unit(source="a/t.c", text=_source(_function("work", "")), flags=("-g0",))
	elf = _build(
		tmp_path,
		(
			Unit(
				source="b/t.c",
				text=_source(_frame("work", 512, "static void"), _alias("b_public", "work")),
				flags=("-g0",),
				recorded=False,
			),
			Unit(source="c.c", text=_source(_function("work", "", "void")), flags=("-g0",)),
			Unit(
				source="m.c",
				text=_source(_declared("work", "b_public"), _main("b_public", "work")),
				flags=("-g0",),
			),
		),
		Naming.RELATIVE,
		"-g0",
	)
	(tmp_path / "a").mkdir()
	(tmp_path / unlinked.source).write_text(unlinked.text)
	_compiled(tmp_path, unlinked.source, "a/t", *_RECORDS, "-g0")
	assert _depth(_reset(capsys, tmp_path, elf)) is None


@pytest.mark.parametrize(
	("sources", "builds"),
	[
		(("t.c", "t.c"), ("one", "two")),
		(("app1/src/main.c", "app2/src/main.c"), ("app1/build", "app2/build")),
	],
)
def test_a_frame_without_calls_rivals_a_proven_record(
	tmp_path: Path,
	capsys: pytest.CaptureFixture[str],
	sources: tuple[str, str],
	builds: tuple[str, str],
) -> None:
	for source in sources:
		(tmp_path / source).parent.mkdir(parents=True, exist_ok=True)
		(tmp_path / source).write_text(
			_source(
				"[[gnu::noinline]] static void work(void) {\n",
				"\tchar volatile space[SIZE];\n\tspace[0] = 1;\n\t(void) space[0];\n",
				'\tobserve("work");\n}\n',
				_main("work"),
			)
		)
	for build in builds:
		(tmp_path / build).mkdir()
	recorded, linked = (str(tmp_path / source) for source in sources)
	recorded_build, linked_build = builds
	_compiled(tmp_path / recorded_build, recorded, "t", *_RECORDS, "-DSIZE=64")
	_compiled(tmp_path / linked_build, linked, "t", "-fstack-usage", "-DSIZE=512")
	_compiled(tmp_path, str(ARM_HARNESS), "harness", *_RECORDS)
	elf = _linked(tmp_path, "harness.o", f"{linked_build}/t.o")
	assert _depth(_reset(capsys, tmp_path, elf)) is None


def test_no_frame_can_be_stated_for_a_function_whose_calls_are_unproven(tmp_path: Path) -> None:
	elf = _build(
		tmp_path,
		(Unit(source="t.c", text=_source(*_HIDDEN, _main("hidden"))),),
		Naming.RELATIVE,
		"-g0",
	)
	with pytest.raises(ValueError, match="nothing proves which calls are those of hidden"):
		stack(tmp_path, elf=elf, assume_frame=("hidden=8",))


@pytest.mark.parametrize("name", ["plain", "lib\udce9"])
def test_a_directory_need_not_be_utf_8(
	tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
	(tmp_path / name).mkdir()
	(tmp_path / name / "t.c").write_text(_source(_frame("deep", 256)))
	_gcc(tmp_path / name, "-c", "t.c", "-o", str(tmp_path / "deep.o"))
	_compiled(tmp_path, str(ARM_HARNESS), "harness", *_RECORDS)
	(tmp_path / "m.c").write_text(_source(_declared("deep"), _main("deep")))
	elf = _linked(tmp_path, "harness.o", _compiled(tmp_path, "m.c", "m", *_RECORDS), "deep.o")
	assert _depth(_reset(capsys, tmp_path, elf)) == _measured_depth(elf)


def test_a_path_may_start_with_two_slashes(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	(tmp_path / "t.c").write_text(_DEEPER)
	(tmp_path / "unlinked.c").write_text(_source(_frame("deep", 64)))
	_compiled(tmp_path, str(tmp_path / "unlinked.c"), "unlinked", *_RECORDS)
	elf = _linked(
		tmp_path,
		_compiled(tmp_path, str(ARM_HARNESS), "harness"),
		_compiled(tmp_path, f"/{tmp_path}/t.c", "t"),
	)
	assert _depth(_reset(capsys, tmp_path, elf)) == _measured_depth(elf)


def test_the_directory_dctr_runs_in_decides_nothing(
	tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
	elf = _build(
		tmp_path,
		(
			Unit(source="a/t.c", text=_source(*_HIDDEN, _alias("a_public", "hidden"))),
			Unit(source="b/m.c", text=_source(_declared("a_public"), _main("a_public"))),
		),
		Naming.RELATIVE,
		f"-fdebug-prefix-map={tmp_path}=.",
	)
	monkeypatch.chdir(tmp_path / "b")
	assert _depth(_reset(capsys, tmp_path, elf)) == _measured_depth(elf)


def test_the_records_of_another_application_leave_the_shared_names_unbounded(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	for application, size in (("app1", 64), ("app2", 256)):
		(tmp_path / application / "src").mkdir(parents=True)
		(tmp_path / application / "build").mkdir()
		(tmp_path / application / "src" / "main.c").write_text(
			_source(_frame("start", size, "static void"), _main("start"))
		)
	elves = tuple(
		_linked(
			tmp_path / application / "build",
			_compiled(
				tmp_path / application / "build",
				str(tmp_path / application / "src" / "main.c"),
				"main",
				*_RECORDS,
			),
			_compiled(tmp_path / application / "build", str(ARM_HARNESS), "harness", *_RECORDS),
		)
		for application in ("app1", "app2")
	)
	assert [_depth(_reset(capsys, elf.parent, elf)) for elf in elves] == [
		_measured_depth(elf) for elf in elves
	]
	assert [_depth(_reset(capsys, tmp_path, elf)) for elf in elves] == [None, None]


def test_an_unproven_clone_has_one_row_and_its_call_through_a_pointer_counts(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	elf = _build(
		tmp_path,
		(
			Unit(
				source="t.c",
				text=_source(
					"void ( * volatile hook)(void);\n",
					"[[gnu::noinline]] static void helper(int const value) {\n",
					'\thook();\n\tobserve(value > 3 ? "a" : "b");\n}\n',
					"[[gnu::used]] static void run(void) {\n\thelper(1);\n\thelper(1);\n}\n",
					_main(),
				),
			),
		),
		Naming.RELATIVE,
		"-g0",
	)
	stack(tmp_path, elf=elf)
	header, *rows = capsys.readouterr().out.splitlines()
	assert ("indirect call sites: 1" in header, sum(row.startswith("helper") for row in rows)) == (
		True,
		1,
	)


@pytest.mark.parametrize("flag", ["-gcolumn-info", "-gno-column-info"])
def test_a_place_without_a_column_is_its_line(
	tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
	elf = _build(tmp_path, (Unit(source="t.c", text=_DEEPER),), Naming.RELATIVE, flag)
	bound = _reset(capsys, tmp_path, elf)
	assert (_depth(bound), bound.measured) == (_measured_depth(elf), ())


_INLINE: Final = """
inline int shared(int value) {
	char volatile space[64];
	space[0] = value;
	return space[0];
}
"""


def test_a_line_tells_whose_a_lambda_is_and_not_whose_a_dropped_copy_was(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	(tmp_path / "a.cc").write_text(
		f"""extern "C" void observe(char const *);
int first_value();
int first = first_value();
{_INLINE}
extern "C" void run() {{
	auto step = [](int value) __attribute__((noinline)) {{ observe(value > 2 ? "a" : "b"); }};
	step(1);
	step(5);
	shared(2);
}}
"""
	)
	(tmp_path / "library.cc").write_text(f"{_INLINE}\nint first_value() {{ return shared(3); }}\n")
	(tmp_path / "m.c").write_text(_source(_declared("run"), _main("run")))
	_gxx(tmp_path, "-g", "-O2", *_RECORDS, "a.cc", "-o", "a.o")
	_gxx(tmp_path, "-O0", "library.cc", "-o", "library.o")
	elf = _linked(
		tmp_path,
		_compiled(tmp_path, str(ARM_HARNESS), "harness", *_RECORDS),
		_compiled(tmp_path, "m.c", "m", *_RECORDS),
		"library.o",
		"a.o",
	)
	bounds = _bounds(capsys, tmp_path, elf)
	assert (_depth(bounds["reset"]), _depth(bounds["_GLOBAL__sub_I_first"])) == (
		_measured_depth(elf),
		8 + 8 + 80,
	)


def _with_helper(name: str, size: int) -> str:
	return (
		f"[[gnu::noinline]] static void {name}(void) {{\n"
		"\t[[gnu::noinline]] void helper(void) {\n"
		f"\t\tchar volatile space[{size}];\n\t\tspace[0] = 1;\n\t\t(void) space[0];\n"
		'\t\tobserve("helper");\n\t}\n'
		f'\thelper();\n\tobserve("{name}");\n}}\n'
	)


def test_each_function_of_one_printed_name_has_its_own_frame(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	elf = _build(
		tmp_path,
		(
			Unit(
				source="t.c",
				text=_source(
					_with_helper("one", 256), _with_helper("two", 64), _main("one", "two")
				),
			),
		),
		Naming.RELATIVE,
	)
	depth = _measured_depth(elf)
	assert [_depth(_reset(capsys, tmp_path, image)) for image in (None, elf)] == [depth, depth]


def _padded(name: str) -> str:
	return (
		f"[[gnu::used]] static void {name}(int value) {{\n"
		'\tbody();\n\t(void) value;\n\t__asm__ volatile ("nop");\n}\n'
	)


def test_a_folded_function_right_after_a_call_that_never_returns_keeps_its_record(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	elf = _build(
		tmp_path,
		(
			Unit(
				source="t.c",
				text=_source(
					'[[gnu::noinline]] void body(void) {\n\tobserve("body");\n}\n',
					_padded("kept"),
					"[[gnu::noinline, gnu::used]] void die(void) {\n",
					"\tbody();\n\t__builtin_unreachable();\n}\n",
					_padded("folded"),
					_main(),
				),
			),
		),
		Naming.RELATIVE,
		"-Os",
	)
	stack(tmp_path, elf=elf)
	assert "folded: 8 bytes" in capsys.readouterr().out.splitlines()


def _with_shared(caller: str, *arguments: str) -> str:
	return _source(
		'#include "shared.h"\n',
		_function(caller, "".join(f"shared({argument});" for argument in arguments), "void"),
	)


def test_a_unit_whose_functions_the_linker_dropped_still_records_calls(tmp_path: Path) -> None:
	(tmp_path / "shared.h").write_text(
		_source(
			"[[gnu::noinline]] static inline void shared(int const value) {\n",
			'\tobserve(value > 2 ? "a" : "b");\n}\n',
		)
	)
	elf = _build(
		tmp_path,
		(
			Unit(source="a.c", text=_with_shared("run", "1", "5")),
			Unit(source="b.c", text=_with_shared("dropped", "2", "6")),
			Unit(source="m.c", text=_source(_declared("run"), _main("run"))),
		),
		Naming.RELATIVE,
		*_COLLECTED,
	)
	program = load(elf)
	joined = joined_to_image(
		program,
		stack_names(program),
		tuple(
			replace(file, nodes=(), edges=()) if file.path.stem == "b" else file
			for file in callgraph_files(tmp_path)
		),
		stack_usage_files(tmp_path),
	)
	assert ("shared" in {frame.function for frame in joined.frames}, joined.unproven) == (
		True,
		frozenset(),
	)


def test_a_call_through_a_pointer_counts_once_for_every_build_of_its_function(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	(tmp_path / "t.c").write_text(
		_source(
			"void ( * volatile hook)(void);\n",
			"[[gnu::noinline]] static void helper(void) {\n",
			"\tchar volatile space[SIZE];\n\tspace[0] = 1;\n\t(void) space[0];\n",
			'\thook();\n\tobserve("helper");\n}\n',
			_main("helper"),
		)
	)
	for build, size in (("one", 64), ("two", 512)):
		_compiled(tmp_path, str(tmp_path / "t.c"), f"{build}/t", *_RECORDS, f"-DSIZE={size}")
	_compiled(tmp_path, str(ARM_HARNESS), "harness", *_RECORDS)
	stack(tmp_path, elf=_linked(tmp_path, "harness.o", "two/t.o"))
	assert "indirect call sites: 1 " in capsys.readouterr().out


def test_a_call_through_a_pointer_of_a_unit_with_a_mapped_path_counts(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	(tmp_path / "t.c").write_text(
		_source(
			"void ( * volatile hook)(void);\n",
			_function("helper", "hook();", "[[gnu::weak]] void"),
			_main("helper"),
		)
	)
	elf = _linked(
		tmp_path,
		_compiled(tmp_path, str(ARM_HARNESS), "harness", *_RECORDS),
		_compiled(
			tmp_path, str(tmp_path / "t.c"), "t", *_RECORDS, f"-ffile-prefix-map={tmp_path}=/mapped"
		),
	)
	stack(tmp_path, elf=elf)
	assert "indirect call sites: 1 " in capsys.readouterr().out


def test_two_directories_may_have_a_source_of_one_relative_path(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	for library, text in (("a", _DEFAULT + _small("used")), ("b", _small("unrelated"))):
		(tmp_path / library / "src").mkdir(parents=True)
		(tmp_path / library / "src" / "util.c").write_text(_source(text))
		_compiled(tmp_path / library, "src/util.c", "util", *_RECORDS, "-ffunction-sections")
	elf = _linked(
		tmp_path,
		"-Wl,--gc-sections",
		_compiled(tmp_path, str(ARM_HARNESS), "harness", *_RECORDS),
		"a/util.o",
		"b/util.o",
		_object(tmp_path, _REPLACEMENT),
		_object(tmp_path, _calls("hook", "used", "unrelated")),
	)
	assert _depth(_reset(capsys, tmp_path, elf)) == _measured_depth(elf)


def test_an_unproven_function_that_only_a_pointer_reaches_keeps_a_row(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	elf = _build(
		tmp_path,
		(
			Unit(
				source="t.c",
				text=_source(
					_function("handler", ""),
					"void ( * volatile hook)(void) = handler;\n",
					'[[gnu::noinline]] void run(void) {\n\thook();\n\tobserve("run");\n}\n',
					_declared("run"),
					_main("run"),
				),
			),
		),
		Naming.RELATIVE,
		"-g0",
	)
	assert _depth(_bounds(capsys, tmp_path, elf)["handler"]) is None


class Object(Struct):
	"""One compilation of a program, and what the build then does to its object file."""

	source: str
	text: str
	flags: tuple[str, ...] = _RECORDS
	stem: str | None = None
	"""Where its records go, for a source that a program compiles more than once."""
	objcopy: tuple[str, ...] = ()
	linked: bool = True


class LinkedProgram(Struct):
	"""A program, the depth it reaches, and whether its bound is that or none."""

	name: str
	objects: tuple[Object, ...]
	depth: int
	exact: bool
	flags: tuple[str, ...] = ()
	local: tuple[str, ...] = ()
	"""The names that a library of every ``lib_`` file keeps to itself."""
	harness_flags: tuple[str, ...] = ()


def _calls(*names: str, flags: tuple[str, ...] = ()) -> Object:
	return Object(
		source="m.c", text=_source(_declared(*names), _main(*names)), flags=(*_RECORDS, *flags)
	)


def _small(name: str) -> str:
	return _function(name, "", "void")


_OBSERVE = 'extern "C" void observe(char const *);\n'
_SHARED = (
	f"{_OBSERVE}[[gnu::noinline]] inline void shared() {{\n"
	"\tchar volatile space[SIZE];\n\tspace[0] = 1;\n\t(void) space[0];\n"
	'\tobserve("shared");\n}\n'
)
_TAKEN = 'extern "C" { void (* volatile taken)() = shared; }\n'
_RUN = 'extern "C" void run() { shared(); observe("run"); }\n'


def _two_copies(
	name: str,
	kept: Object,
	*,
	dropped: str = "b.cc",
	size: int = 16,
	depth: int = 544,
	exact: bool = False,
	flags: tuple[str, ...] = (),
	link_flags: tuple[str, ...] = (),
) -> LinkedProgram:
	"""An inline with the same code size in two units, of which the linker keeps the first."""
	return LinkedProgram(
		name=name,
		objects=(
			kept,
			Object(
				source=dropped, text=_SHARED + _RUN, flags=(*_RECORDS, f"-DSIZE={size}", *flags)
			),
			_calls("run", flags=flags),
		),
		depth=depth,
		exact=exact,
		flags=link_flags,
		harness_flags=flags,
	)


def _library(
	work: str,
	flags: tuple[str, ...] = _RECORDS,
	objcopy: tuple[str, ...] = (),
	*,
	others: tuple[Object, ...] = (),
	last: bool = False,
) -> tuple[Object, ...]:
	"""A library with its own work, and an application with another."""
	defining = Object(source="lib_a.c", text=_source(work), flags=flags, objcopy=objcopy)
	calling = Object(
		source="lib_run.c",
		text=_source(_declared("work"), _function("run", "work();", "void")),
		objcopy=objcopy,
	)
	return (
		*((calling, defining) if last else (defining, calling)),
		*others,
		Object(source="b.c", text=_source(_small("work"))),
		_calls("run", "work"),
	)


_RENAMED = ("--redefine-sym", "work=lib_work")
_RENAMED_CXX = ("--redefine-sym", "_Z4workv=lib_work")
_CXX_WORK = _SHARED.removeprefix(_OBSERVE).replace("inline void shared", "void work")
_CXX_CALL = 'extern "C" void {0}() {{ work(); observe("{0}"); }}\n'
_WEAK_WORK = _source("[[gnu::weak]] void work(void);\n", _frame("work", 512))
_NO_POOL = ("-mslow-flash-data",)
_WEAK_IN_ONE_BUILD = _source(
	"#ifdef FIRST\n#define WEAK [[gnu::weak]]\n#else\n#define WEAK\n#endif\n",
	"[[gnu::noinline]] WEAK void work(void) {\n\tchar volatile space[SIZE];\n\tspace[0] = 1;\n"
	'\t(void) space[0];\n\tobserve("work");\n}\n',
)
_WEAK_PAIR = (
	"#define HOOK(n) [[gnu::weak, gnu::noinline]] void n(void) { observe(#n); }\n"
	"#define HOOKS HOOK(hook) HOOK(other_hook)\nHOOKS\n"
)
_WEAK_AT_ONE_PLACE = "[[gnu::weak, gnu::noinline]] void hook(void) "
_TWO_CALLS = (
	f'{_OBSERVE}extern "C" void small();\nextern "C" void big();\n'
	'[[gnu::noinline]] inline void shared() { CALL(); observe("shared"); }\n'
)
_WEAK_IN_ONE_PRODUCT = _source(
	"#ifdef PRODUCT\n#define WEAK\n#else\n#define WEAK [[gnu::weak]]\n#endif\n",
	'[[gnu::noinline]] WEAK void hook(void) {\n\tobserve("hook");\n}\n',
	_main("hook"),
)
_DEFAULT = '[[gnu::noinline, gnu::weak]] void hook(void) {\n\tobserve("hook");\n}\n'
_REPLACEMENT = Object(source="z.c", text=_source(_frame("hook", 512)))

_LINKED_PROGRAMS = (
	LinkedProgram(
		name="a dropped weak default, and a file of its name that is not linked",
		objects=(
			Object(
				source="x/a.c",
				text=_source(_DEFAULT, _main("hook")),
				flags=(*_RECORDS, "-ffunction-sections"),
			),
			Object(source="y/a.c", text=_source(_small("hook")), linked=False),
			_REPLACEMENT,
		),
		flags=_COLLECTED,
		depth=552,
		exact=False,
	),
	LinkedProgram(
		name="a dropped weak default, and its file compiled for another product",
		objects=(
			Object(
				source="a.c",
				text=_WEAK_IN_ONE_PRODUCT,
				flags=(*_RECORDS, "-ffunction-sections"),
				stem="one/a",
			),
			Object(
				source="a.c",
				text=_WEAK_IN_ONE_PRODUCT,
				flags=(*_RECORDS, "-DPRODUCT"),
				stem="two/a",
				linked=False,
			),
			_REPLACEMENT,
		),
		flags=_COLLECTED,
		depth=552,
		exact=False,
	),
	_two_copies(
		"an inline with another frame in each unit",
		Object(source="a.cc", text=_SHARED + _TAKEN, flags=(*_RECORDS, "-DSIZE=496")),
	),
	LinkedProgram(
		name="an inline with other calls in each unit",
		objects=(
			Object(source="a.cc", text=_TWO_CALLS + _TAKEN, flags=(*_RECORDS, "-DCALL=big")),
			Object(source="b.cc", text=_TWO_CALLS + _RUN, flags=(*_RECORDS, "-DCALL=small")),
			Object(source="f.c", text=_source(_small("small"), _frame("big", 512))),
			_calls("run"),
		),
		depth=568,
		exact=False,
	),
	_two_copies(
		"an inline kept from a unit without records",
		Object(source="a.cc", text=_SHARED + _TAKEN, flags=("-DSIZE=496",)),
	),
	_two_copies(
		"an inline kept from a unit without debug information",
		Object(source="a.cc", text=_SHARED + _TAKEN, flags=(*_RECORDS, "-g0", "-DSIZE=496")),
	),
	_two_copies(
		"an inline kept from a unit without records or debug information",
		Object(source="a.cc", text=_SHARED + _TAKEN, flags=("-g0", "-DSIZE=496")),
	),
	_two_copies(
		"an inline kept from a unit without debug information, of the same file name",
		Object(source="x/t.cc", text=_SHARED + _TAKEN, flags=(*_RECORDS, "-g0", "-DSIZE=496")),
		dropped="y/t.cc",
	),
	_two_copies(
		"an inline with one frame in both units",
		Object(source="a.cc", text=_SHARED + _TAKEN, flags=(*_RECORDS, "-DSIZE=496")),
		size=496,
		exact=True,
	),
	*(
		_two_copies(
			f"an inline kept from a unit without debug information{records}, discarded symbols",
			Object(
				source="a.cc", text=_SHARED + _TAKEN, flags=(*flags, "-g0", "-DSIZE=496", *_NO_POOL)
			),
			flags=_NO_POOL,
			link_flags=("-Wl,-x",),
			depth=536,
		)
		for records, flags in (("", _RECORDS), (" or records", ()))
	),
	_two_copies(
		"an inline kept from a unit without records or debug information, of the same file name",
		Object(source="x/t.cc", text=_SHARED + _TAKEN, flags=("-g0", "-DSIZE=496")),
		dropped="y/t.cc",
	),
	LinkedProgram(
		name="a library function renamed",
		objects=_library(_frame("work", 512), objcopy=_RENAMED),
		depth=560,
		exact=True,
	),
	LinkedProgram(
		name="a weak library function renamed",
		objects=_library(_WEAK_WORK, objcopy=_RENAMED),
		depth=560,
		exact=True,
	),
	LinkedProgram(
		name="a library function made local",
		objects=_library(_frame("work", 512)),
		local=("work",),
		depth=560,
		exact=True,
	),
	LinkedProgram(
		name="a library function made local, without debug information",
		objects=_library(_frame("work", 512), (*_RECORDS, "-g0")),
		local=("work",),
		depth=560,
		exact=False,
	),
	*(
		LinkedProgram(
			name=f"a weak library function without debug information, {change}",
			objects=_library(_WEAK_WORK, (*_RECORDS, "-g0"), objcopy, last=last),
			local=local,
			depth=560,
			exact=False,
		)
		for change, objcopy, local, last in (
			("renamed", _RENAMED, (), False),
			("made local", (), ("work",), False),
			("made local in the last file", (), ("work",), True),
		)
	),
	LinkedProgram(
		name="a library function made local without debug information, before a static of its name",
		objects=_library(
			_frame("work", 512),
			(*_RECORDS, "-g0"),
			others=(
				Object(
					source="lib_s.c",
					text=_source(_function("work", ""), _function("other", "work();", "void")),
				),
			),
		),
		local=("work",),
		depth=560,
		exact=False,
	),
	LinkedProgram(
		name="a library function with a frame alone, renamed",
		objects=_library(_frame("work", 512), ("-fstack-usage", "-g0"), _RENAMED),
		depth=560,
		exact=False,
	),
	LinkedProgram(
		name="a C++ library function with a frame alone, renamed",
		objects=(
			*(
				Object(
					source=source,
					text=f"{_OBSERVE}void work();\n{text}",
					flags=flags,
					objcopy=objcopy,
				)
				for source, text, flags, objcopy in (
					("a.cc", _CXX_WORK, ("-fstack-usage", "-g0", "-DSIZE=512"), _RENAMED_CXX),
					("run.cc", _CXX_CALL.format("run"), _RECORDS, _RENAMED_CXX),
					("b.cc", _CXX_WORK + _CXX_CALL.format("other"), (*_RECORDS, "-DSIZE=16"), ()),
				)
			),
			_calls("run", "other"),
		),
		depth=560,
		exact=False,
	),
	LinkedProgram(
		name="a library function without debug information, renamed, beside link time optimization",
		objects=(
			Object(
				source="lib_a.c",
				text=_source(_frame("work", 512)),
				flags=(*_RECORDS, "-g0"),
				objcopy=_RENAMED,
			),
			Object(
				source="lib_run.c",
				text=_source(_declared("work"), _function("run", "work();", "void")),
				objcopy=_RENAMED,
			),
			Object(source="b.c", text=_source(_small("work")), flags=("-flto",)),
			_calls("run", "work"),
		),
		flags=("-flto", *_RECORDS),
		depth=560,
		exact=False,
	),
	LinkedProgram(
		name="a library function whose weak build is dropped, renamed",
		objects=(
			Object(
				source="t.c",
				text=_WEAK_IN_ONE_BUILD,
				flags=(*_RECORDS, "-g0", "-DSIZE=512"),
				stem="two/t",
				objcopy=_RENAMED,
			),
			Object(
				source="t.c",
				text=_WEAK_IN_ONE_BUILD,
				flags=(*_RECORDS, "-ffunction-sections", "-DFIRST", "-DSIZE=16"),
				stem="one/t",
			),
			*_library("", objcopy=_RENAMED),
		),
		flags=("-Wl,--gc-sections",),
		depth=560,
		exact=False,
	),
	*(
		LinkedProgram(
			name=f"a {declaration} function renamed, called in its own file",
			objects=(
				Object(
					source="lib.c",
					text=_source(
						_frame("work", 512, declaration), _function("run", "work();", "void")
					),
					objcopy=_RENAMED,
				),
				_calls("run"),
			),
			depth=560,
			exact=True,
		)
		for declaration in ("void", "static void")
	),
	LinkedProgram(
		name="one of two weak defaults of one place renamed, called in its own file",
		objects=(
			Object(
				source="a.c",
				text=_source(_WEAK_PAIR, _function("run", "hook(); other_hook();", "void")),
				objcopy=("--redefine-sym", "hook=lib_hook"),
			),
			_REPLACEMENT,
			_calls("run", "hook"),
		),
		depth=552,
		exact=True,
	),
	LinkedProgram(
		name="one of two weak defaults of one place dropped, called in its own file",
		objects=(
			Object(
				source="a.c",
				text=_source(_WEAK_PAIR, _main("hook", "other_hook")),
				flags=(*_RECORDS, "-ffunction-sections"),
			),
			_REPLACEMENT,
		),
		flags=_COLLECTED,
		depth=552,
		exact=False,
	),
	*(
		LinkedProgram(
			name=f"a dropped weak default in a file {rest}",
			objects=(
				Object(
					source="a.c",
					text=_source(_DEFAULT, _small("used")),
					flags=(*_RECORDS, "-ffunction-sections"),
				),
				_REPLACEMENT,
				_calls(*calls),
			),
			flags=("-Wl,--gc-sections",),
			depth=552,
			exact=exact,
		)
		for rest, calls, exact in (
			("with a function that is linked", ("hook", "used"), True),
			("of which nothing is linked", ("hook",), False),
		)
	),
	LinkedProgram(
		name="two weak definitions at one place of two files of one name",
		objects=(
			Object(
				source="y/a.c",
				text=_source(
					f"{_WEAK_AT_ONE_PLACE}{{\n\tchar volatile space[512];\n\tspace[0] = 1;\n"
					'\t(void) space[0];\n\tobserve("y");\n}\n'
				),
			),
			Object(
				source="x/a.c",
				text=_source(f'{_WEAK_AT_ONE_PLACE}{{ observe("x"); }}\n', _main("hook")),
			),
		),
		depth=552,
		exact=True,
	),
	LinkedProgram(
		name="a global and another file's static of one name, without debug information",
		objects=(
			Object(
				source="a.c",
				text=_source(_function("work", ""), _function("run", "work();", "void")),
				flags=(*_RECORDS, "-g0"),
			),
			Object(source="b.c", text=_source(_frame("work", 512)), flags=(*_RECORDS, "-g0")),
			Object(
				source="m.c",
				text=_source(_declared("work"), _main("work")),
				flags=(*_RECORDS, "-g0"),
			),
		),
		harness_flags=("-g0",),
		depth=552,
		exact=False,
	),
	LinkedProgram(
		name="the second of two definitions, called in its own file",
		objects=(
			_REPLACEMENT,
			Object(source="a.c", text=_source(_small("hook"), _main("hook"))),
		),
		flags=("-Wl,--allow-multiple-definition",),
		depth=552,
		exact=True,
	),
	LinkedProgram(
		name="a symbol moved to another function, called in its old file",
		objects=(
			Object(source="z.c", text=_source(_frame("deeper", 512))),
			Object(source="a.c", text=_source(_small("moved"), _main("moved"))),
		),
		flags=("-Wl,--defsym=moved=deeper",),
		depth=552,
		exact=True,
	),
	LinkedProgram(
		name="a weak alias called from another file",
		objects=(
			Object(
				source="a.c",
				text=_source(
					_frame("deep", 256),
					_function("hidden", "deep();"),
					_alias("a_public", "hidden", "gnu::weak, "),
				),
			),
			_calls("a_public"),
		),
		depth=304,
		exact=True,
	),
	LinkedProgram(
		name="a weak alias replaced, called from another file",
		objects=(
			Object(
				source="a.c",
				text=_source(_function("hidden", ""), _alias("hook", "hidden", "gnu::weak, ")),
			),
			_REPLACEMENT,
			_calls("hook"),
		),
		depth=552,
		exact=True,
	),
	LinkedProgram(
		name="a source compiled twice to the same records, both linked",
		objects=(
			*(
				Object(
					source="t.c",
					text=_source(
						_frame("work", 512, "static void"), _function("PUBLIC", "work();", "void")
					),
					flags=(*_RECORDS, f"-DPUBLIC=public_{build}"),
					stem=f"{build}/t",
				)
				for build in ("one", "two")
			),
			_calls("public_one", "public_two"),
		),
		depth=560,
		exact=True,
	),
)


def _object(directory: Path, part: Object) -> str:
	path = directory / part.source
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(part.text)
	stem = part.stem or str(path.relative_to(directory).with_suffix(""))
	if path.suffix == ".cc":
		_gxx(directory, "-g", "-O2", *part.flags, part.source, "-o", f"{stem}.o")
	else:
		_compiled(directory, part.source, stem, *part.flags)
	if part.objcopy:
		_objcopy(directory, *part.objcopy, f"{stem}.o")
	return f"{stem}.o"


def _objcopy(directory: Path, *arguments: str) -> None:
	subprocess.run(["arm-none-eabi-objcopy", *arguments], cwd=directory, check=True)


def _library_of(directory: Path, objects: tuple[str, ...], local: tuple[str, ...]) -> str:
	subprocess.run(
		["arm-none-eabi-ld", "-r", *objects, "-o", "library.o"], cwd=directory, check=True
	)
	_objcopy(directory, *(f"--localize-symbol={name}" for name in local), "library.o")
	return "library.o"


def _built(directory: Path, program: LinkedProgram) -> Path:
	files = {part: _object(directory, part) for part in program.objects}
	linked = tuple(file for part, file in files.items() if part.linked)
	library = tuple(file for file in linked if program.local and file.startswith("lib_"))
	return _linked(
		directory,
		*program.flags,
		_compiled(
			directory,
			str(ARM_HARNESS),
			"harness",
			*_RECORDS,
			*program.harness_flags,
		),
		*((_library_of(directory, library, program.local),) if library else ()),
		*(file for file in linked if file not in library),
	)


@pytest.mark.parametrize(
	"program", [pytest.param(program, id=program.name) for program in _LINKED_PROGRAMS]
)
def test_a_record_bounds_no_function_of_another_compilation(
	tmp_path: Path, capsys: pytest.CaptureFixture[str], program: LinkedProgram
) -> None:
	elf = _built(tmp_path, program)
	assert (_measured_depth(elf), _depth(_reset(capsys, tmp_path, elf))) == (
		program.depth,
		program.depth if program.exact else None,
	)


def test_a_record_of_a_function_that_is_not_linked_bounds_no_call_of_its_name(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	_object(tmp_path, Object(source="c.c", text=_source(_small("in_rom"))))
	objects = (
		_compiled(tmp_path, str(ARM_HARNESS), "harness", *_RECORDS),
		_object(tmp_path, _calls("in_rom")),
		_object(tmp_path, Object(source="z.c", text=_source(_frame("deeper", 512)))),
	)
	(deeper,) = load(_linked(tmp_path, "-Wl,--defsym=in_rom=1", *objects)).symbol_addresses[
		"deeper"
	]
	elf = _linked(tmp_path, f"-Wl,--defsym=in_rom={deeper | 1:#x}", *objects)
	assert (_measured_depth(elf), _depth(_reset(capsys, tmp_path, elf))) == (552, None)


def test_a_call_of_a_default_the_linker_says_it_dropped_reaches_the_replacement(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	(tmp_path / "a.c").write_text(_source(_DEFAULT, _main("hook")))
	(tmp_path / "CMakeFiles" / "app.dir").mkdir(parents=True)
	_gcc(
		tmp_path,
		"-c",
		*_RECORDS,
		"-ffunction-sections",
		"a.c",
		"-o",
		"CMakeFiles/app.dir/a.c.obj",
	)
	(tmp_path / "z.c").write_text(_REPLACEMENT.text)
	(tmp_path / GC_LISTING).write_bytes(
		_gcc(
			tmp_path,
			"-nostdlib",
			f"-T{CORTEX_M3_HARNESS / 'cortex_m3.ld'}",
			*_COLLECTED,
			f"-Wl,-Map={MAP}",
			"-Wl,--print-gc-sections",
			_compiled(tmp_path, str(ARM_HARNESS), "harness", *_RECORDS),
			"CMakeFiles/app.dir/a.c.obj",
			_compiled(tmp_path, "z.c", "z", *_RECORDS),
			"-o",
			"image.elf",
		)
	)
	assert _depth(_reset(capsys, tmp_path, tmp_path / "image.elf")) == _measured_depth(
		tmp_path / "image.elf"
	)


_ON_THE_HOST = (
	"cc",
	"-O2",
	"-ffreestanding",
	"-fno-stack-protector",
	"-fcf-protection=none",
	*_RECORDS,
	"-c",
)
_WITHOUT_RUNTIME = (
	"void run(void);\n"
	"void observe(char const * text) {\n\t(void) text;\n}\n"
	'void _start(void) {\n\t__asm__("and $-16, %rsp");\n\trun();\n\t__builtin_trap();\n}\n'
)


def _reserved_on_x86(elf: Path, size: int) -> bool:
	"""Whether a function of the image has an array of that size, all but the red zone's part."""
	return any(
		b"\x48\x81\xec" + (size - 120).to_bytes(4, "little") in section.data
		for section in load(elf).sections.values()
		if section.executable
	)


@pytest.mark.parametrize(
	("shared", "own_code"),
	[
		pytest.param(_SHARED, False, id="inline"),
		pytest.param(_SHARED.replace("inline", "static"), True, id="static"),
	],
)
def test_nothing_in_an_x86_image_tells_which_copy_of_an_inline_was_kept(
	tmp_path: Path, capsys: pytest.CaptureFixture[str], shared: str, *, own_code: bool
) -> None:
	(tmp_path / "a.cc").write_text(shared + _TAKEN)
	(tmp_path / "b.cc").write_text(shared + _RUN)
	(tmp_path / "m.c").write_text(_WITHOUT_RUNTIME)
	for arguments in (
		(*_ON_THE_HOST, "-g0", "-DSIZE=4096", "a.cc"),
		(*_ON_THE_HOST, "-g", "-DSIZE=400", "b.cc"),
		(*_ON_THE_HOST, "-g", "m.c"),
		("cc", "-nostdlib", "-static", "-no-pie", "a.o", "b.o", "m.o", "-o", "image.elf"),
	):
		subprocess.run(arguments, cwd=tmp_path, check=True, capture_output=True)
	elf = tmp_path / "image.elf"
	assert (
		_reserved_on_x86(elf, 4096),
		_reserved_on_x86(elf, 400),
		_depth(_bounds(capsys, tmp_path, elf)["_start"]) is not None,
	) == (True, own_code, own_code)
