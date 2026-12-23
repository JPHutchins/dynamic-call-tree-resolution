# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Giving each function of the image the frames and the calls that are its own."""

from __future__ import annotations

import re
from collections import Counter
from functools import partial
from itertools import chain, groupby, product
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, assert_never

from salix import Struct, replace

from dynamic_call_tree_resolution.callgraph import CallEdge
from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.identity.evidence import (
	Candidates,
	Definition,
	ImageEvidence,
	candidates,
	image_evidence,
	is_renamed,
	visible,
)
from dynamic_call_tree_resolution.identity.records import (
	FunctionRecords,
	UnitRecords,
	is_replaceable,
	node_name,
	unit_records,
)
from dynamic_call_tree_resolution.stack_analysis import INDIRECT_CALLEE, frame_key

if TYPE_CHECKING:
	from collections.abc import Iterator, Mapping
	from collections.abc import Set as AbstractSet

	from dynamic_call_tree_resolution.callgraph import CallgraphFile
	from dynamic_call_tree_resolution.loader.definitions import FunctionSymbol
	from dynamic_call_tree_resolution.model import Address, Program
	from dynamic_call_tree_resolution.stack_usage import StackUsage, StackUsageFile


class Joined(Struct):
	"""The recorded calls and frames, under the names the stack graph gives the functions."""

	edges: tuple[CallEdge, ...]
	frames: tuple[StackUsage, ...]
	unproven: frozenset[str]
	"""The functions that may have a record, when nothing proves whose it is."""
	unproven_indirect_calls: int
	"""The recorded calls through pointers that ``edges`` leaves out, for none has a caller."""


def joined_by_title(
	callgraphs: tuple[CallgraphFile, ...], usages: tuple[StackUsageFile, ...]
) -> Joined:
	"""The records of a build whose image is not at hand."""
	units = unit_records(callgraphs, usages)
	return Joined(
		edges=tuple(flatmap(_titled_edges, units)),
		frames=tuple(flatmap(_titled_frames, units)),
		unproven=frozenset(),
		unproven_indirect_calls=0,
	)


def _titled_edges(unit: UnitRecords) -> Iterator[CallEdge]:
	return (
		CallEdge(
			caller=_unambiguous(unit.callgraph.source, edge.caller),
			callee=_unambiguous(unit.callgraph.source, edge.callee),
			kind=edge.kind,
		)
		for edge in unit.callgraph.edges
	)


def _titled_frames(unit: UnitRecords) -> Iterator[StackUsage]:
	yield from (located.usage for located in unit.unmatched)
	yield from chain.from_iterable(
		(
			replace(usage, function=_unambiguous(unit.callgraph.source, title))
			for usage in records.frames
		)
		for title, records in unit.functions.items()
	)


def _unambiguous(source: str, title: str) -> str:
	"""A title that :func:`frame_key` can reduce to the function's name.

	>>> _unambiguous("a.c", "a.c:helper"), _unambiguous("/src/a.c", "/src/a.c:helper")
	('helper', '/src/a.c:helper')
	"""
	return title if "/" in source and "*" not in title else node_name(source, title)


class Proven(Struct):
	"""The image shows which functions the definition became, each a copy of the others."""

	functions: frozenset[Address]


class Unproven(Struct):
	"""The definition may be any of these functions, or none."""

	functions: frozenset[Address]


class Replaced(Struct):
	"""The name belongs to another unit's definition."""

	renamed: frozenset[Address]
	"""What the definition is shown to have become instead."""


class Absent(Struct):
	"""The image has no function of the name."""

	renamed: frozenset[Address]
	"""What the definition is shown to have become instead."""


type Match = Proven | Unproven | Replaced | Absent


class _Node(Struct, order=True):
	"""One function a ``.ci`` file defines."""

	callgraph: Path
	title: str


class _Claim(Struct):
	"""What a definition brings, and the functions it may bring that to."""

	node: _Node
	definition: Definition
	candidates: Candidates
	records: FunctionRecords


class _Image(Struct):
	"""The image's functions, and the definitions matched with them."""

	names: Mapping[Address, str]
	keys: frozenset[str]
	"""The frame key of every name the image's functions go by."""
	symbols: Mapping[str, frozenset[FunctionSymbol]]
	defined: Mapping[str, frozenset[Address]]
	"""The functions that DWARF gives each external name and that have a symbol, whatever its name;
	and those that a strong definition of the name may be."""
	unaccounted: frozenset[str]
	"""The names of definitions that may be in the image under another name, or as local ones."""
	unaccounted_cxx: bool
	"""Whether a C++ function may be, of which only its printed name is known."""
	matches: Mapping[_Node, Match]


def joined_to_image(
	program: Program,
	names: Mapping[Address, str],
	callgraphs: tuple[CallgraphFile, ...],
	usages: tuple[StackUsageFile, ...],
) -> Joined:
	units = unit_records(callgraphs, usages)
	evidence = image_evidence(program, callgraphs)
	claims = tuple(flatmap(partial(_claims, evidence), units))
	matches = _matches(evidence, _uncalling(evidence, units), claims)
	unproven = _unproven(evidence, claims, matches, units)
	frames_alone = _frames_alone(units)
	image = _Image(
		names=names,
		keys=frozenset(map(frame_key, (*names.values(), *program.function_symbols))),
		symbols=program.function_symbols,
		defined=_defined(program, evidence, claims),
		unaccounted=frozenset(
			chain(
				(claim.definition.name for claim in claims if not claim.candidates.accounted),
				flatmap(_identifiers, frames_alone),
			)
		),
		unaccounted_cxx=any("(" in function for function in frames_alone),
		matches=matches,
	)
	return Joined(
		edges=tuple(flatmap(partial(_image_edges, image), units)),
		frames=tuple(flatmap(partial(_image_frames, image), units)),
		unproven=frozenset(names[function] for function in unproven if function in names),
		unproven_indirect_calls=_unproven_indirect_calls(claims, matches, unproven, units),
	)


def _frames_alone(units: tuple[UnitRecords, ...]) -> frozenset[str]:
	"""The printed name of each function of a unit with frames alone."""
	return frozenset(
		frame.usage.function
		for frame in flatmap(lambda unit: () if unit.calls_recorded else unit.unmatched, units)
	)


def _identifiers(printed: str) -> list[str]:
	"""What a printed name may call its function, among other words.

	>>> _identifiers("work"), _identifiers("void work(int)")
	(['work'], ['void', 'work', 'int'])
	"""
	return re.sub(r"[^\w$.]+", " ", printed).split()


class _Name(Struct, order=True):
	"""A name, and a function that has or had it."""

	name: str
	start: Address


def _name(name: _Name) -> str:
	return name.name


def _start(name: _Name) -> Address:
	return name.start


def _defined(
	program: Program, evidence: ImageEvidence, claims: tuple[_Claim, ...]
) -> Mapping[str, frozenset[Address]]:
	declared = (
		name
		for name in chain.from_iterable(
			map(partial(_Name, external), functions)
			for external, functions in program.external_names.items()
		)
		if is_renamed(name.name, evidence.names.get(name.start, frozenset()))
	)
	recorded = chain.from_iterable(
		map(partial(_Name, claim.definition.name), claim.candidates.functions)
		for claim in claims
		if not claim.definition.replaceable
	)
	return {
		name: frozenset(map(_start, group))
		for name, group in groupby(sorted(chain(declared, recorded)), key=_name)
	}


def _claims(evidence: ImageEvidence, unit: UnitRecords) -> Iterator[_Claim]:
	return (_claim(evidence, unit, _definition(unit, title), title) for title in unit.functions)


def _claim(
	evidence: ImageEvidence, unit: UnitRecords, definition: Definition, title: str
) -> _Claim:
	return _Claim(
		node=_Node(callgraph=unit.callgraph.path, title=title),
		definition=definition,
		candidates=candidates(evidence, definition),
		records=unit.functions[title],
	)


def _definition(unit: UnitRecords, title: str) -> Definition:
	return Definition(
		callgraph=unit.callgraph.path,
		source=unit.callgraph.source,
		name=node_name(unit.callgraph.source, title),
		replaceable=is_replaceable(unit.callgraph.source, title),
		location=unit.locations.get(title),
	)


def _unproven_indirect_calls(
	claims: tuple[_Claim, ...],
	matches: Mapping[_Node, Match],
	unproven: frozenset[Address],
	units: tuple[UnitRecords, ...],
) -> int:
	"""How many calls through pointers there are if each function is the claim that has most."""
	recorded = Counter(
		chain.from_iterable(
			(
				_Node(callgraph=unit.callgraph.path, title=edge.caller)
				for edge in unit.callgraph.edges
				if edge.callee == INDIRECT_CALLEE
			)
			for unit in units
		)
	)
	return sum(
		max(recorded[claim.node] for claim in group)
		for _, group in groupby(
			sorted(
				(
					claim
					for claim in claims
					if not isinstance(matches[claim.node], Absent)
					and unproven.intersection(_claimed_starts(claim))
				),
				key=_claimed_starts,
			),
			key=_claimed_starts,
		)
	)


def _claimed_starts(claim: _Claim) -> list[Address]:
	return sorted(claim.candidates.functions or claim.candidates.elsewhere)


def _uncalling(evidence: ImageEvidence, units: tuple[UnitRecords, ...]) -> frozenset[Address]:
	"""The functions that may be of a unit with frames alone, whose calls nothing records."""
	return frozenset(
		flatmap(
			partial(_perhaps_recorded, evidence),
			(unit for unit in units if not unit.calls_recorded),
		)
	)


def _matches(
	evidence: ImageEvidence, uncalling: frozenset[Address], claims: tuple[_Claim, ...]
) -> Mapping[_Node, Match]:
	claims_by_function = {
		function: tuple(claimed.claim for claimed in group)
		for function, group in groupby(
			sorted(flatmap(_claimed, claims), key=_claimed_function), key=_claimed_function
		)
	}
	return {claim.node: _match(evidence, uncalling, claims_by_function, claim) for claim in claims}


class _Claimed(Struct):
	"""One function a definition may have become."""

	function: Address
	claim: _Claim


def _claimed(claim: _Claim) -> Iterator[_Claimed]:
	return (_Claimed(function=function, claim=claim) for function in claim.candidates.functions)


def _claimed_function(claimed: _Claimed) -> Address:
	return claimed.function


def _match(
	evidence: ImageEvidence,
	uncalling: frozenset[Address],
	claims_by_function: Mapping[Address, tuple[_Claim, ...]],
	claim: _Claim,
) -> Match:
	functions = claim.candidates.functions
	if not functions:
		return (
			Replaced(renamed=claim.candidates.renamed)
			if claim.definition.replaceable and visible(evidence.symbols, claim.definition.name)
			else Absent(renamed=claim.candidates.renamed)
		)
	return (
		Proven(functions=functions)
		if not functions & uncalling
		and _covers(evidence, tuple(flatmap(claims_by_function.__getitem__, functions)), claim)
		else Unproven(functions=functions)
	)


def _covers(evidence: ImageEvidence, claims: tuple[_Claim, ...], claim: _Claim) -> bool:
	"""Whether the claims to its functions bring the same, one for each unit they may be of."""
	functions = claim.candidates.functions
	shown = tuple(other.candidates for other in claims if other.candidates.shown)
	copies = sum(max(1, len(evidence.units.get(function, ()))) for function in functions)
	return (
		len(shown) >= copies * len(functions)
		and all(
			other.candidates.functions == functions and other.records == claim.records
			for other in claims
		)
		and frozenset(flatmap(lambda function: evidence.units.get(function, ()), functions))
		<= frozenset(flatmap(lambda candidate: candidate.units, shown))
	)


def _image_edges(image: _Image, unit: UnitRecords) -> Iterator[CallEdge]:
	return flatmap(
		lambda edge: (
			CallEdge(caller=caller, callee=callee, kind=edge.kind)
			for caller, callee in product(
				_owners(image, unit, edge.caller), _called(image, unit, edge.callee)
			)
		),
		unit.callgraph.edges,
	)


def _image_frames(image: _Image, unit: UnitRecords) -> Iterator[StackUsage]:
	return chain.from_iterable(
		(
			replace(usage, function=owner)
			for owner, usage in product(_owners(image, unit, title), records.frames)
		)
		for title, records in unit.functions.items()
	)


def _owners(image: _Image, unit: UnitRecords, title: str) -> tuple[str, ...]:
	"""The functions whose records a definition's are."""
	match image.matches[_Node(callgraph=unit.callgraph.path, title=title)]:
		case Proven(functions=functions):
			return _named(image, functions)
		case Unproven() | Replaced():
			return ()
		case Absent():
			return (f"{_at_file(unit, title)} (no symbol in the image)",)
		case _ as unreachable:
			assert_never(unreachable)


def _called(image: _Image, unit: UnitRecords, title: str) -> tuple[str, ...]:
	"""Every function a call of a title may reach, and a name without a frame if that isn't all."""
	if title == INDIRECT_CALLEE:
		return (title,)
	reached = _reached(image, unit, title)
	functions = _named(image, reached.functions)
	return (
		(_outside(image, unit, title),)
		if not functions
		else (
			*functions,
			f"{node_name(unit.callgraph.source, title)} (a definition the image doesn't show)",
		)
		if reached.others
		else functions
	)


class _Reached(Struct):
	"""The functions of the image that a call may reach."""

	functions: frozenset[Address]
	others: bool
	"""Whether it may reach another one, which nothing shows."""


def _reached(image: _Image, unit: UnitRecords, title: str) -> _Reached:
	name = node_name(unit.callgraph.source, title)
	match image.matches.get(_Node(callgraph=unit.callgraph.path, title=title)):
		case Proven(functions=functions) | Unproven(functions=functions):
			return (
				_Reached(functions=functions, others=False)
				if functions <= _starts(image.symbols, name)
				else _Reached(
					functions=functions | _callable(image, name),
					others=_perhaps_hidden(image, name),
				)
			)
		case Replaced(renamed=renamed) | Absent(renamed=renamed):
			return _Reached(functions=renamed, others=_perhaps_hidden(image, name))
		case None:
			return _Reached(
				functions=_callable(image, name)
				| frozenset(
					symbol.start
					for symbol in image.symbols.get(name, frozenset())
					if is_replaceable(unit.callgraph.source, title)
					and symbol.file == PurePosixPath(unit.callgraph.source).name
				),
				others=_perhaps_hidden(image, name),
			)
		case _ as unreachable:
			assert_never(unreachable)


def _perhaps_hidden(image: _Image, name: str) -> bool:
	return name in image.unaccounted or (image.unaccounted_cxx and name.startswith("_Z"))


def _callable(image: _Image, name: str) -> frozenset[Address]:
	"""The functions that a call of a name from another unit may reach."""
	return visible(image.symbols, name) | image.defined.get(name, frozenset())


def _starts(symbols: Mapping[str, frozenset[FunctionSymbol]], name: str) -> frozenset[Address]:
	return frozenset(symbol.start for symbol in symbols.get(name, frozenset()))


def _named(image: _Image, functions: AbstractSet[Address]) -> tuple[str, ...]:
	return tuple(sorted(image.names[function] for function in functions if function in image.names))


def _outside(image: _Image, unit: UnitRecords, title: str) -> str:
	"""A name for what the image has no function of, that no function of the image has."""
	name = node_name(unit.callgraph.source, title)
	return (
		f"{_at_file(unit, title)} (not a function of the image)"
		if frame_key(name) in image.keys
		else name
	)


def _at_file(unit: UnitRecords, title: str) -> str:
	source = unit.callgraph.source
	return f"{node_name(source, title)}@{PurePosixPath(source).name}"


def _unproven(
	evidence: ImageEvidence,
	claims: tuple[_Claim, ...],
	matches: Mapping[_Node, Match],
	units: tuple[UnitRecords, ...],
) -> frozenset[Address]:
	return frozenset(
		chain(
			flatmap(lambda claim: _perhaps_claimed(claim, matches[claim.node]), claims),
			flatmap(partial(_perhaps_recorded, evidence), units),
		)
	).difference(flatmap(_proven, matches.values()))


def _proven(match: Match) -> frozenset[Address]:
	match match:
		case Proven(functions=functions):
			return functions
		case Unproven() | Replaced() | Absent():
			return frozenset()
		case _ as unreachable:
			assert_never(unreachable)


def _perhaps_claimed(claim: _Claim, match: Match) -> frozenset[Address]:
	match match:
		case Proven():
			return frozenset()
		case Unproven(functions=functions):
			return functions
		case Replaced() | Absent():
			return claim.candidates.elsewhere
		case _ as unreachable:
			assert_never(unreachable)


def _perhaps_recorded(evidence: ImageEvidence, unit: UnitRecords) -> Iterator[Address]:
	"""The functions a frame may be of that no ``.ci`` node has."""
	return chain(
		(
			symbol.start
			for symbol in flatmap(
				lambda located: evidence.symbols.get(located.usage.function, frozenset()),
				unit.unmatched,
			)
			if symbol.start not in evidence.units
		),
		flatmap(lambda located: evidence.declared(located.location), unit.unmatched),
	)
