# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""The descriptors plugin's records, rebuilt from a dump's functions and its unit's types."""

from __future__ import annotations

import os
import re
from functools import partial
from pathlib import PurePath
from typing import TYPE_CHECKING, Final, assert_never

from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap, unanimous
from dynamic_call_tree_resolution.descriptors import (
	Element,
	Function,
	Null,
	Other,
	Parameter,
	Variable,
	descriptor_fields,
)
from dynamic_call_tree_resolution.gcc_dumps.expressions import (
	ASSIGNMENT,
	CALL,
	EXPRESSION,
	NAMED_SSA,
	Scope,
	array_name,
	file_scope_symbol,
	function_scope,
	function_symbol,
	hides_variable,
	is_certain,
	is_ssa,
	is_variable,
	member_record,
	names_variable,
	possible_types,
	record_layout,
	split_member,
	variable_symbol,
)
from dynamic_call_tree_resolution.gcc_dumps.typedefs import Ambiguous, Record
from dynamic_call_tree_resolution.model import FUNCTION_POINTER, Field, FunctionPointerMember

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator
	from pathlib import Path

	from dynamic_call_tree_resolution.descriptors import Descriptor
	from dynamic_call_tree_resolution.gcc_dumps.dump import DumpFunction, Statement
	from dynamic_call_tree_resolution.gcc_dumps.names import UnitTypes
	from dynamic_call_tree_resolution.model import StructureLayout

_OPERATION: Final = re.compile(r" [-+*/%&|^<>=!]+ |^\(.+\) ")
_UID: Final = re.compile(r"<([TD])[0-9a-f]+>")
_NULLS: Final = frozenset(("0B", "0"))
_UNTYPED: Final[frozenset[str | None]] = frozenset((None, "void"))
"""What stands for a type that the debug information leaves out, as ``-g1`` does."""


class Located(Struct):
	"""Where a record's statement is: its unit and function, and the file, line and column."""

	unit: str
	function: str
	file: str
	"""Relative to the root, as the plugin's replay writes it."""
	line: int
	column: int


class SiteRecord(Struct):
	"""An indirect call and what it loads its callee from."""

	at: Located
	callee: Descriptor


class StoreRecord(Struct):
	"""A store of a function pointer into a field or a variable."""

	at: Located
	place: Field | Variable
	value: Descriptor


class Gap(Struct):
	"""A statement the dump shows but the unit's types can't place."""

	at: Located
	statement: str


type DumpRecord = SiteRecord | StoreRecord | Gap


def unit_records(
	unit: str, functions: Iterable[DumpFunction], types: UnitTypes, root: Path
) -> tuple[DumpRecord, ...]:
	return tuple(flatmap(partial(_function_records, unit, types, root), functions))


def _function_records(
	unit: str, types: UnitTypes, root: Path, function: DumpFunction
) -> Iterator[DumpRecord]:
	scope = function_scope(types, function)
	return flatmap(
		lambda statement: _records(scope, located(unit, function, statement, root), statement.body),
		function.statements,
	)


def record_line(record: SiteRecord | StoreRecord) -> str:
	"""The record as the plugin's replay writes it."""
	match record:
		case SiteRecord(at=at, callee=callee):
			return "\t".join(("site", *location_fields(at), *descriptor_fields(callee)))
		case StoreRecord(at=at, place=place, value=value):
			return "\t".join(
				(
					"store",
					*location_fields(at),
					*descriptor_fields(place),
					*descriptor_fields(value),
				)
			)
		case _ as unreachable:
			assert_never(unreachable)


def location_fields(at: Located) -> tuple[str, ...]:
	return (at.unit, at.function, at.file, str(at.line), str(at.column))


def located(unit: str, function: DumpFunction, statement: Statement, root: Path) -> Located:
	path = os.path.normpath(statement.file)
	return Located(
		unit=unit,
		function=function.symbol,
		file=os.path.relpath(path, root) if PurePath(path).is_relative_to(root) else path,
		line=statement.line,
		column=statement.column,
	)


def _records(scope: Scope, at: Located, body: str) -> tuple[DumpRecord, ...]:
	call = CALL.match(body)
	if call is not None:
		return (
			(SiteRecord(at=at, callee=_describe(scope, call.group(1))),)
			if _indirect(scope, call.group(1))
			else ()
		)
	assignment = ASSIGNMENT.match(body)
	return _store(scope, at, assignment.group(1), assignment.group(2)) if assignment else ()


def _indirect(scope: Scope, callee: str) -> bool:
	"""Whether a call goes through a value: a name of the unit's functions is called directly."""
	return is_ssa(scope, callee) and callee not in scope.types.functions


def _store(scope: Scope, at: Located, target: str, value: str) -> tuple[DumpRecord, ...]:
	"""The record of an assignment that stores a function pointer: a clobber stores nothing."""
	if value.startswith("{CLOBBER"):
		return ()
	member = split_member(target)
	if member is not None:
		record = member_record(scope, member)
		layout = record_layout(scope, record)
		if not isinstance(record, Record) or layout is None:
			return (
				(Gap(at=at, statement=f"{target} = {value}"),)
				if _code(scope, value)
				or (isinstance(record, Ambiguous) and member.member in scope.types.function_members)
				else ()
			)
		return (
			(
				StoreRecord(
					at=at,
					place=Field(record=record.name, member=member.member),
					value=_describe(scope, value),
				),
			)
			if _function_pointer_member(layout, member.member)
			else ()
		)
	symbols = _stored_symbols(scope, target)
	if symbols:
		return tuple(
			StoreRecord(at=at, place=Variable(symbol=symbol), value=_describe(scope, value))
			for symbol in sorted(symbols)
		)
	return (
		(Gap(at=at, statement=f"{target} = {value}"),)
		if names_variable(scope, target) and _unplaced_code(scope, target, value)
		else ()
	)


def _stored_symbols(scope: Scope, target: str) -> frozenset[str]:
	"""Every variable that a function pointer's name may stand for: none, unless each is known."""
	if not (scope.types.typed and is_variable(scope, target) and _may_be_code(scope, target)):
		return frozenset()
	symbol = variable_symbol(scope, target)
	if symbol is None:
		return frozenset()
	return (
		frozenset((symbol, file_scope_symbol(scope, target)))
		if hides_variable(scope, target)
		else frozenset((symbol,))
	)


def _unplaced_code(scope: Scope, target: str, value: str) -> bool:
	"""Whether a store that names no known variable may store a function.

	GCC loads a variable only into a version of a local, never into another variable.
	"""
	if is_ssa(scope, target) and value not in scope.types.functions and not is_ssa(scope, value):
		return False
	return (
		_code(scope, value)
		and (not scope.types.typed or not _UNTYPED.isdisjoint(possible_types(scope, target)))
	) or (not is_ssa(scope, target) and _may_be_code(scope, target) and value not in _NULLS)


def _describe(scope: Scope, value: str) -> Descriptor:
	named = NAMED_SSA.match(value)
	symbol = function_symbol(scope, value)
	source = scope.definitions.get(value)
	if value in _NULLS:
		return Null()
	if named is not None and named.group(2) and named.group(1) in scope.function.parameters:
		return Parameter(name=named.group(1))
	if symbol is not None and possible_types(scope, value) == frozenset((None,)):
		return Function(symbol=symbol)
	if source is not None and _OPERATION.search(source) is None:
		return _loaded(scope, value, source)
	return _other(scope, value)


def _other(scope: Scope, value: str) -> Other:
	r"""A value by its type, printed as the plugin prints it: without GCC's internal uids.

	>>> _UID.sub(r"<\1xxxx>", "int (*<T2cf>) (int)")
	'int (*<Txxxx>) (int)'
	"""
	return Other(
		type=_UID.sub(r"<\1xxxx>", unanimous(possible_types(scope, value), None) or "<unknown>")
	)


def _loaded(scope: Scope, value: str, source: str) -> Descriptor:
	"""What a single load reads: a field, a variable or an array element."""
	member = split_member(source)
	array = array_name(source)
	if member is not None:
		record = member_record(scope, member)
		return (
			Field(record=record.name, member=member.member)
			if isinstance(record, Record)
			else _other(scope, value)
		)
	variable = _loaded_symbol(scope, source)
	element = _loaded_symbol(scope, array) if array is not None else None
	if variable is not None:
		return Variable(symbol=variable)
	if array == EXPRESSION:
		return Element(array=array)
	return Element(array=element) if element is not None else _other(scope, value)


def _loaded_symbol(scope: Scope, name: str) -> str | None:
	"""The one variable a name stands for, if it is known."""
	return (
		variable_symbol(scope, name)
		if is_variable(scope, name) and is_certain(scope, name)
		else None
	)


def _function_pointer_member(layout: StructureLayout, member: str) -> bool:
	return any(
		isinstance(candidate, FunctionPointerMember) and candidate.name == member
		for candidate in layout.members
	)


def _function_pointer_type(type_text: str | None) -> bool:
	return type_text is not None and ("(*" in type_text or type_text == FUNCTION_POINTER)


def _code(scope: Scope, value: str) -> bool:
	"""Whether a stored value is a function or a function pointer."""
	return value in scope.types.functions or _may_be_code(scope, value)


def _may_be_code(scope: Scope, name: str) -> bool:
	"""Whether a name may be a function pointer, by any type it may have."""
	return any(_function_pointer_type(declared) for declared in possible_types(scope, name))
