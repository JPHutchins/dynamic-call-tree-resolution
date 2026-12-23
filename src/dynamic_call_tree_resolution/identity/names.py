# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""What the stack graph calls each function of the image."""

from __future__ import annotations

import posixpath
from itertools import groupby
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from salix import Struct

from dynamic_call_tree_resolution.composition import merged
from dynamic_call_tree_resolution.stack_analysis import frame_key
from dynamic_call_tree_resolution.vsa.abi import normalized

if TYPE_CHECKING:
	from collections.abc import Mapping

	from dynamic_call_tree_resolution.loader.definitions import Declaration
	from dynamic_call_tree_resolution.model import Address, Program


class _KeyedStart(Struct, order=True):
	"""A function's start and symbol name under its frame key."""

	key: str
	start: Address
	name: str


def stack_name(program: Program, names: Mapping[Address, str] | None, address: Address) -> str:
	return (
		names.get(normalized(address, program.machine), program.functions[address].name)
		if names is not None
		else program.functions[address].name
	)


def stack_names(program: Program) -> Mapping[Address, str]:
	keyed_starts = sorted(
		_KeyedStart(
			key=frame_key(function.name),
			start=normalized(address, program.machine),
			name=function.name,
		)
		for address, function in program.functions.items()
	)
	return merged(
		_distinct_names(tuple(group), program.declarations)
		for _, group in groupby(keyed_starts, key=_key)
	)


def _distinct_names(
	group: tuple[_KeyedStart, ...], declarations: Mapping[Address, tuple[Declaration, ...]]
) -> Mapping[Address, str]:
	match group:
		case (only,):
			return {only.start: only.name}
		case _:
			return _qualified(group, declarations)


def _qualified(
	group: tuple[_KeyedStart, ...], declarations: Mapping[Address, tuple[Declaration, ...]]
) -> Mapping[Address, str]:
	paths = {
		keyed.start: PurePosixPath(
			posixpath.normpath(declarations[keyed.start][0].unit.source)
		).parts
		if keyed.start in declarations
		else ()
		for keyed in group
	}
	depth = next(
		(
			depth
			for depth in range(1, max(map(len, paths.values()), default=0) + 1)
			if all(paths.values())
			and len({parts[-depth:] for parts in paths.values()}) == len(group)
		),
		None,
	)
	return {
		keyed.start: f"{keyed.key}@{_printable('/'.join(paths[keyed.start][-depth:]))}"
		if depth is not None
		else f"{keyed.key}@{keyed.start:#x}"
		for keyed in group
	}


def _printable(path: str) -> str:
	r"""A path as UTF-8 can write it.

	>>> _printable("lib\udce9/t.c")
	'lib\\udce9/t.c'
	"""
	return path.encode(errors="backslashreplace").decode()


def _key(keyed: _KeyedStart) -> str:
	return keyed.key
