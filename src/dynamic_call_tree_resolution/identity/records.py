# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""What a build's artifacts record of each function: its frames, and its calls."""

from __future__ import annotations

import re
from itertools import chain, groupby, starmap
from typing import TYPE_CHECKING

from salix import Struct

from dynamic_call_tree_resolution.callgraph import CallgraphFile, call_pair, node_locations
from dynamic_call_tree_resolution.stack_usage import StackUsageFile, located_usages

if TYPE_CHECKING:
	from collections.abc import Iterator, Mapping

	from dynamic_call_tree_resolution.callgraph import CallEdge, CallgraphNode
	from dynamic_call_tree_resolution.model import SourceLocation
	from dynamic_call_tree_resolution.stack_usage import LocatedUsage, StackUsage


class FunctionRecords(Struct):
	"""What one compilation records of a function it defines."""

	frames: frozenset[StackUsage]
	callees: frozenset[str]
	"""As the ``.ci`` file titles them."""


class UnitRecords(Struct):
	"""What one compilation records."""

	callgraph: CallgraphFile
	"""Without nodes or edges when the compilation wrote none."""
	calls_recorded: bool
	"""Whether the compilation wrote a ``.ci`` file."""
	locations: Mapping[str, SourceLocation]
	functions: Mapping[str, FunctionRecords]
	"""By the title of each function's ``.ci`` node."""
	unmatched: tuple[LocatedUsage, ...]
	"""The frames that no node, or more than one, may have."""


def unit_records(
	callgraphs: tuple[CallgraphFile, ...], usages: tuple[StackUsageFile, ...]
) -> tuple[UnitRecords, ...]:
	usages_by_stem = {file.path.with_suffix(""): file for file in usages}
	stems = frozenset(file.path.with_suffix("") for file in callgraphs)
	return tuple(
		_unit_records(
			file,
			usages_by_stem.get(file.path.with_suffix("")),
			calls_recorded=file.path.with_suffix("") in stems,
		)
		for file in chain(
			callgraphs,
			(
				CallgraphFile(path=file.path, source=stem.name, nodes=(), edges=())
				for stem, file in usages_by_stem.items()
				if stem not in stems
			),
		)
	)


def _unit_records(
	callgraph: CallgraphFile, usages: StackUsageFile | None, *, calls_recorded: bool
) -> UnitRecords:
	locations = node_locations(callgraph)
	nodes_at = _nodes_at(callgraph, locations)
	nodes_by_usage = {
		located: _nodes_of(callgraph.source, nodes_at.get(located.location, ()), located.usage)
		for located in (located_usages(usages) if usages is not None else ())
	}
	frames = _frames_by_title(nodes_by_usage)
	callees = {
		caller: frozenset(edge.callee for edge in edges)
		for caller, edges in groupby(sorted(callgraph.edges, key=call_pair), key=_caller)
	}
	return UnitRecords(
		callgraph=callgraph,
		calls_recorded=calls_recorded,
		locations=locations,
		functions={
			title: FunctionRecords(
				frames=frames.get(title, frozenset()), callees=callees.get(title, frozenset())
			)
			for title in callees.keys() | {node.title for node in callgraph.nodes if node.defined}
		},
		unmatched=tuple(located for located, nodes in nodes_by_usage.items() if not nodes),
	)


def _caller(edge: CallEdge) -> str:
	return edge.caller


class _NodeAt(Struct):
	"""A defined node, and its place."""

	location: SourceLocation
	node: CallgraphNode


def _nodes_at(
	callgraph: CallgraphFile, locations: Mapping[str, SourceLocation]
) -> Mapping[SourceLocation, tuple[CallgraphNode, ...]]:
	return {
		location: tuple(placed.node for placed in group)
		for location, group in groupby(
			sorted(
				(
					_NodeAt(location=locations[node.title], node=node)
					for node in callgraph.nodes
					if node.defined and node.title in locations
				),
				key=_node_location,
			),
			key=_node_location,
		)
	}


def _node_location(placed: _NodeAt) -> SourceLocation:
	return placed.location


class _TitledFrame(Struct):
	"""A frame, and a node that has it."""

	title: str
	usage: StackUsage


def _frames_by_title(
	nodes_by_usage: Mapping[LocatedUsage, frozenset[str]],
) -> Mapping[str, frozenset[StackUsage]]:
	return {
		title: frozenset(titled.usage for titled in group)
		for title, group in groupby(
			sorted(
				chain.from_iterable(starmap(_titled_frames, nodes_by_usage.items())),
				key=_frame_title,
			),
			key=_frame_title,
		)
	}


def _titled_frames(located: LocatedUsage, titles: frozenset[str]) -> Iterator[_TitledFrame]:
	return (_TitledFrame(title=title, usage=located.usage) for title in titles)


def _frame_title(titled: _TitledFrame) -> str:
	return titled.title


def _nodes_of(source: str, here: tuple[CallgraphNode, ...], usage: StackUsage) -> frozenset[str]:
	"""The nodes at its place that a ``.su`` record is of: several only if each prints its frame.

	A ``.su`` file leaves out a clone's number, and gives C++ functions another name.
	"""
	named = tuple(node for node in here if node_name(source, node.title) == usage.function)
	numbered = tuple(
		node
		for node in here
		if re.sub(r"\.\d+$", "", node_name(source, node.title)) == usage.function
	)
	sized = tuple(node for node in (named or numbered or here) if node.bytes in {None, usage.bytes})
	return (
		frozenset(node.title for node in sized)
		if len(sized) == 1 or all(node.bytes is not None for node in sized)
		else frozenset()
	)


def node_name(source: str, title: str) -> str:
	"""A function's symbol, from the title of its ``.ci`` node.

	>>> node_name("src/a.c", "src/a.c:helper"), node_name("src/a.c", "*renamed")
	('helper', 'renamed')
	"""
	return title.removeprefix(f"{source}:").removeprefix("*")


def is_replaceable(source: str, title: str) -> bool:
	"""Whether a node's title is qualified, as those of statics and weak definitions are.

	>>> is_replaceable("src/a.c", "src/a.c:helper"), is_replaceable("src/a.c", "main")
	(True, False)
	"""
	return title.startswith(f"{source}:")
