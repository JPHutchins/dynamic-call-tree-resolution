# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""What the image shows of which function a unit's definition became."""

from __future__ import annotations

import posixpath
from itertools import chain, dropwhile, groupby, product, starmap
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final, assert_never

from salix import Struct, replace

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.identity.records import is_replaceable, node_name
from dynamic_call_tree_resolution.loader.definitions import Binding, CompilationUnit
from dynamic_call_tree_resolution.stack_analysis import frame_key
from dynamic_call_tree_resolution.vsa.abi import normalized

if TYPE_CHECKING:
	from collections.abc import Iterator, Mapping

	from dynamic_call_tree_resolution.callgraph import CallgraphFile
	from dynamic_call_tree_resolution.loader.definitions import (
		Declaration,
		FunctionSymbol,
	)
	from dynamic_call_tree_resolution.model import Address, Program, SourceLocation


class Definition(Struct):
	"""A function a ``.ci`` file says its unit defines."""

	callgraph: Path
	source: str
	"""The unit's source, as its command line named it."""
	name: str
	replaceable: bool
	"""Whether other units may define the name too: a static, or a weak definition."""
	location: SourceLocation | None


class Candidates(Struct):
	"""The functions of the image a definition may have become."""

	functions: frozenset[Address]
	shown: bool
	"""Whether the image shows each of them to come from this definition's place in its unit."""
	units: frozenset[CompilationUnit]
	"""The units among those that define them which may be this definition's."""
	elsewhere: frozenset[Address]
	"""Those declared there by a unit whose path only resembles the definition's."""
	renamed: frozenset[Address]
	"""Those the definition is shown to have become, under names that aren't its own."""
	accounted: bool
	"""Whether the image shows what the link made of the definition, be it nothing."""


class Sources(Struct):
	"""Each unit's source, as either side names it."""

	described: frozenset[str]
	"""By DWARF."""
	recorded: frozenset[str]
	"""By the ``.ci`` files."""


class _FileName(Struct):
	"""A name in a source file, wherever the file is."""

	file: str
	name: str


class ImageEvidence(Struct):
	"""What tells who defines each function of the image."""

	symbols: Mapping[str, frozenset[FunctionSymbol]]
	names: Mapping[Address, frozenset[str]]
	"""The names of each function's symbols."""
	unnamed: Mapping[Address, str]
	"""The frame key DWARF's name gives each function that has no symbol."""
	units: Mapping[Address, tuple[CompilationUnit, ...]]
	"""Every unit that may define each function that DWARF gives a place, in its own entry or the
	line table."""
	declared_at: Mapping[SourceLocation, frozenset[Address]]
	sources: Sources
	described: bool
	"""Whether DWARF describes any unit that has a ``.ci`` file."""
	replaceable: frozenset[_FileName]
	"""The statics and weak definitions the ``.ci`` files have, by the name of their source."""
	recorded_in: frozenset[Path]
	"""Every directory with a ``.ci`` file in it, or further down."""
	defined_as: Mapping[Address, frozenset[str]]
	"""What the units that define each function call it."""
	dropped: Mapping[str, frozenset[Declaration]]
	compilations: Mapping[str, tuple[CallgraphFile, ...]]
	"""The ``.ci`` files with functions, by the name of their source, wherever that is."""

	def declared(self, location: SourceLocation | None) -> frozenset[Address]:
		"""The functions declared at a place, or somewhere on its line where DWARF has no columns."""
		return frozenset(
			flatmap(lambda place: self.declared_at.get(place, frozenset()), _places(location))
		)


def image_evidence(program: Program, callgraphs: tuple[CallgraphFile, ...]) -> ImageEvidence:
	declarations = {
		normalized(address, program.machine): copies
		for address, copies in program.declarations.items()
	}
	places = {
		**program.line_declarations,
		**{function: frozenset(copies) for function, copies in declarations.items()},
	}
	sources = Sources(
		described=frozenset(unit.source for unit in program.units),
		recorded=frozenset(file.source for file in callgraphs),
	)
	names = symbol_names(program)
	return ImageEvidence(
		symbols=program.function_symbols,
		names=names,
		unnamed={
			normalized(address, program.machine): frame_key(function.name)
			for address, function in program.functions.items()
			if normalized(address, program.machine) not in names
		},
		units={
			**{
				function: tuple({declaration.unit for declaration in lines})
				for function, lines in program.line_declarations.items()
			},
			**{
				function: tuple(declaration.unit for declaration in copies)
				for function, copies in declarations.items()
			},
		},
		declared_at={
			location: frozenset(declared.function for declared in group)
			for location, group in groupby(
				sorted(chain.from_iterable(starmap(_declared, places.items()))),
				key=_declared_location,
			)
		},
		sources=sources,
		described=any(
			_same_source(sources, pair.source, pair.unit)
			for pair in starmap(_Pair, product(sources.recorded, program.units))
		),
		replaceable=frozenset(flatmap(_replaceable, callgraphs)),
		recorded_in=frozenset(flatmap(lambda file: file.path.resolve().parents, callgraphs)),
		defined_as={
			function: frozenset(declaration.name for declaration in copies)
			for function, copies in declarations.items()
		},
		dropped={
			name: frozenset(group)
			for name, group in groupby(
				sorted(program.dropped, key=_declared_name), key=_declared_name
			)
		},
		compilations={
			name: tuple(files)
			for name, files in groupby(
				sorted((file for file in callgraphs if file.nodes), key=_source_name),
				key=_source_name,
			)
		},
	)


def _source_name(callgraph: CallgraphFile) -> str:
	return PurePosixPath(callgraph.source).name


def _declared_name(declaration: Declaration) -> str:
	return declaration.name


class _Named(Struct, order=True):
	"""One symbol's name, under the function it names."""

	start: Address
	name: str


def _named_start(named: _Named) -> Address:
	return named.start


def symbol_names(program: Program) -> Mapping[Address, frozenset[str]]:
	return {
		start: frozenset(named.name for named in group)
		for start, group in groupby(
			sorted(
				chain.from_iterable(
					(_Named(start=symbol.start, name=name) for symbol in symbols)
					for name, symbols in program.function_symbols.items()
				)
			),
			key=_named_start,
		)
	}


def is_renamed(external: str, symbols: frozenset[str]) -> bool:
	"""Whether a function of an external name has only symbols that are not that name's clones.

	>>> is_renamed("work", frozenset({"lib_work"})), is_renamed("work", frozenset({"work"}))
	(True, True)
	>>> is_renamed("work", frozenset({"work.constprop.0"})), is_renamed("work", frozenset())
	(False, False)
	"""
	return external in symbols or (
		bool(symbols) and external not in frozenset(map(frame_key, symbols))
	)


def _replaceable(callgraph: CallgraphFile) -> Iterator[_FileName]:
	return (
		_FileName(
			file=PurePosixPath(callgraph.source).name, name=node_name(callgraph.source, node.title)
		)
		for node in callgraph.nodes
		if node.defined and is_replaceable(callgraph.source, node.title)
	)


class _Pair(Struct):
	"""A ``.ci`` file's source and a unit, which may be the same compilation's."""

	source: str
	unit: CompilationUnit


class _Declared(Struct, order=True):
	"""A function's start, under its place of declaration."""

	location: SourceLocation
	function: Address


def _declared(function: Address, places: frozenset[Declaration]) -> Iterator[_Declared]:
	return (_Declared(location=place.location, function=function) for place in places)


def _declared_location(declared: _Declared) -> SourceLocation:
	return declared.location


def candidates(evidence: ImageEvidence, definition: Definition) -> Candidates:
	named = frozenset(
		symbol.start
		for symbol in evidence.symbols.get(definition.name, frozenset())
		if _may_name(evidence, symbol, definition)
	)
	declared = frozenset(
		function
		for function in evidence.declared(definition.location)
		if any(_compiles(evidence, unit, definition) for unit in evidence.units[function])
	)
	elsewhere = frozenset(
		function
		for function in evidence.declared(definition.location) - declared
		if any(_may_compile(unit, definition) for unit in evidence.units[function])
	)
	functions = (
		named & declared
		or named - evidence.units.keys()
		or frozenset(
			function
			for function in declared
			if evidence.unnamed.get(function) == frame_key(definition.name)
		)
	)
	called = visible(evidence.symbols, definition.name)
	renamed = frozenset(
		function
		for function in declared
		if not functions
		and definition.name in evidence.defined_as.get(function, frozenset())
		and is_renamed(definition.name, evidence.names.get(function, frozenset()))
	)
	return Candidates(
		functions=functions,
		shown=functions <= declared
		or (not evidence.described and functions <= _bound(evidence, definition, Binding.GLOBAL)),
		units=frozenset(
			unit
			for unit in flatmap(
				lambda function: evidence.units.get(function, ()), functions & declared
			)
			if _compiles(evidence, unit, definition)
		),
		elsewhere=elsewhere,
		renamed=renamed,
		accounted=(bool(functions) and functions <= evidence.units.keys() | called)
		or any(
			_alone_compiles(evidence, unit, definition)
			for unit in chain(
				flatmap(lambda function: evidence.units.get(function, ()), renamed | called),
				(declaration.unit for declaration in _dropped(evidence, definition)),
			)
		),
	)


def _alone_compiles(evidence: ImageEvidence, unit: CompilationUnit, definition: Definition) -> bool:
	"""Whether a unit is of a definition's compilation, and can't be of another that has records."""
	return (unit.source != _LINK_TIME_UNIT or definition.source.endswith(".o")) and [
		file.path
		for file in evidence.compilations.get(PurePosixPath(definition.source).name, ())
		if _compiles(evidence, unit, replace(definition, source=file.source, callgraph=file.path))
	] == [definition.callgraph]


def visible(symbols: Mapping[str, frozenset[FunctionSymbol]], name: str) -> frozenset[Address]:
	"""The functions that any unit's call of a name may reach."""
	return frozenset(
		symbol.start
		for symbol in symbols.get(name, frozenset())
		if symbol.binding is not Binding.LOCAL or not symbol.file
	)


def _dropped(evidence: ImageEvidence, definition: Definition) -> Iterator[Declaration]:
	return (
		declaration
		for declaration in evidence.dropped.get(definition.name, frozenset())
		if declaration.location in _places(definition.location)
	)


def _places(location: SourceLocation | None) -> frozenset[SourceLocation]:
	"""A place, and what is left of it where DWARF has no columns."""
	return (
		frozenset({location, replace(location, column=0)}) if location is not None else frozenset()
	)


def _may_name(evidence: ImageEvidence, symbol: FunctionSymbol, definition: Definition) -> bool:
	match symbol.binding:
		case Binding.LOCAL:
			return symbol.file in {"", PurePosixPath(definition.source).name} or (
				not definition.replaceable
				and _FileName(symbol.file, definition.name) not in evidence.replaceable
			)
		case Binding.GLOBAL:
			return not definition.replaceable
		case Binding.WEAK:
			return True
		case _ as unreachable:
			assert_never(unreachable)


def _bound(evidence: ImageEvidence, definition: Definition, binding: Binding) -> frozenset[Address]:
	return frozenset(
		symbol.start
		for symbol in evidence.symbols.get(definition.name, frozenset())
		if symbol.binding is binding
	)


def _may_compile(unit: CompilationUnit, definition: Definition) -> bool:
	return unit.recorded and (
		PurePosixPath(unit.source).name == PurePosixPath(definition.source).name
	)


def _compiles(evidence: ImageEvidence, unit: CompilationUnit, definition: Definition) -> bool:
	"""Whether a unit is of a definition's source, and nothing puts it in another directory."""
	return (
		unit.recorded
		and _same_source(evidence.sources, definition.source, unit)
		and (
			definition.source.startswith("/")
			or not unit.directory.startswith("/")
			or _within(evidence, Path(unit.directory).resolve(), definition.callgraph)
		)
	)


def _within(evidence: ImageEvidence, directory: Path, callgraph: Path) -> bool:
	return directory not in evidence.recorded_in or callgraph.resolve().is_relative_to(directory)


def _same_source(sources: Sources, source: str, unit: CompilationUnit) -> bool:
	"""Whether a ``.ci`` file's source is a unit's, whose name may have had its prefix mapped.

	>>> def same(source: str, unit: str, *others: str) -> bool:
	...     return _same_source(
	...         Sources(described=frozenset({unit}), recorded=frozenset({source, *others})),
	...         source,
	...         CompilationUnit(source=unit, directory="/mapped/build", recorded=True),
	...     )
	>>> same("/home/me/src/a.c", "/mapped/src/a.c"), same("/home/me/lib/a.c", "/mapped/src/a.c")
	(True, False)
	>>> same("/home/me/a.c", "/mapped/a.c"), same("a.c", "<artificial>")
	(False, True)
	>>> same("/home/me/src/a.c", "/mapped/src/a.c", "/mapped/src/a.c")
	False
	"""
	return unit.source in {source, _LINK_TIME_UNIT} or (
		source not in sources.described
		and unit.source not in sources.recorded
		and len(_below_build(unit).parts) > 1
		and source.endswith(f"/{_below_build(unit)}")
	)


_LINK_TIME_UNIT: Final = "<artificial>"


def _below_build(unit: CompilationUnit) -> PurePosixPath:
	"""A unit's source from where its path leaves the path of its build directory.

	>>> _below_build(CompilationUnit(source="//src/lib/a.c", directory="/src/build", recorded=True))
	PurePosixPath('lib/a.c')
	"""
	return (
		PurePosixPath(
			*dropwhile(
				"..".__eq__,
				PurePosixPath(posixpath.relpath(unit.source, unit.directory)).parts,
			)
		)
		if unit.source.startswith("/") and unit.directory.startswith("/")
		else PurePosixPath()
	)
