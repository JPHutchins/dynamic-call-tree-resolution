# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""An inline asm statement of a dump: its operands, and whether its template may store."""

from __future__ import annotations

import re
from typing import Final

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.gcc_dumps.dump import top_level_parts

ASSEMBLY_STATEMENT: Final = re.compile(r"^__asm__(?: __volatile__)?\(\"((?:[^\"\\]|\\.)*)\"(.*)\)$")
_OPERAND: Final = re.compile(r"^\"([^\"]*)\" (.+)$")
OPERAND_LISTS: Final = re.compile(r"\s*:\s*")
_NON_STORING: Final = frozenset(
	{"", "bkpt", "cpsid", "cpsie", "dmb", "dsb", "isb", "mov", "movs", "mrs", "msr", "nop", "sev"}
	| {"svc", "wfe", "wfi"}
)
"""The instructions an asm template may hold without storing: barriers, special registers, moves,
hints and the supervisor call, whose handler is code without a dump."""


def may_store(template: str) -> bool:
	r"""Whether an asm template holds an instruction other than those that store nothing.

	>>> may_store(""), may_store("MSR basepri, %0"), may_store("mov r0, %0\n\tsvc 3")
	(False, False, False)
	>>> may_store("str %1, [%0]")
	True
	"""
	lines = template.replace("\\n", "\n").replace(";", "\n").splitlines()
	return any(
		mnemonic.lower() not in _NON_STORING
		for mnemonic in flatmap(lambda line: line.split()[:1], lines)
		if not mnemonic.startswith(".")
	)


def assembly_operands(body: str) -> tuple[str, ...] | None:
	"""The expressions of an inline asm statement's outputs and inputs; none when unreadable."""
	assembly = ASSEMBLY_STATEMENT.match(body)
	if assembly is None:
		return None
	operands = tuple(flatmap(operand_matches, OPERAND_LISTS.split(assembly.group(2))[1:3]))
	return (
		None
		if None in operands
		else tuple(operand.group(2) for operand in operands if operand is not None)
	)


def operand_matches(text: str) -> tuple[re.Match[str] | None, ...]:
	return tuple(_OPERAND.match(operand) for operand in top_level_parts(text) if operand)
