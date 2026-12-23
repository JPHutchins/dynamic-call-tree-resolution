# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Parsing GCC ``-fcallgraph-info`` (``.ci`` VCG) call graphs."""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Final

from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap, merged
from dynamic_call_tree_resolution.model import SourceLocation

if TYPE_CHECKING:
	from collections.abc import Mapping
	from pathlib import Path


class EdgeKind(StrEnum):
	"""Where a call edge comes from."""

	STATIC = "static"
	CANDIDATE = "indirect: candidate"
	FIELD = "indirect: field"
	SIGNATURE = "indirect: signature"
	FALLBACK = "indirect: fallback"
	EXTERNAL = "indirect: external"
	DISPATCH = "indirect: dispatch"
	THREAD = "thread record"
	SYSTEM_THREAD = "system thread"
	SYSTEM_CALL = "system call"
	USER_START = "user thread start"
	EXCEPTION = "exception"
	BINARY = "binary"


class CallEdge(Struct):
	"""A resolved call edge from a ``.ci`` file."""

	caller: str
	callee: str
	kind: EdgeKind = EdgeKind.STATIC


class CallPair(Struct, order=True):
	"""A caller and a callee, whatever kinds of edge join them."""

	caller: str
	callee: str


def call_pair(edge: CallEdge) -> CallPair:
	return CallPair(caller=edge.caller, callee=edge.callee)


def edge_nodes(edge: CallEdge) -> tuple[str, ...]:
	return (edge.caller, edge.callee)


_TOKEN: Final = re.compile(r'"(?P<quoted>[^"]*)"|(?P<unterminated>")|[{}:]|[^\s{}:"][^\s{}:]*')
_FRAME_BYTES: Final = re.compile(r"(?P<bytes>\d+) bytes \(")
_LOCATED: Final = re.compile(r"(?P<path>.+):(?P<line>\d+):(?P<column>\d+)")


class IndirectCall(Struct):
	"""A ``.ci`` edge to ``__indirect_call``."""

	caller: str
	location: SourceLocation


class _VcgGraph(Struct):
	"""A ``.ci`` graph's title, and its raw entries by kind."""

	title: str | None
	entries: Mapping[str, list[dict[str, str]]]


class _Parsed[T](Struct):
	"""What a parse of ``.ci`` tokens read."""

	value: T
	end: int
	"""The index of the token after it."""


def parse_callgraph(path: Path) -> tuple[CallEdge, ...]:
	return callgraph_file(path).edges


def load_callgraph(build_directory: Path) -> tuple[CallEdge, ...]:
	return tuple(flatmap(lambda file: file.edges, callgraph_files(build_directory)))


class CallgraphNode(Struct):
	"""A function a ``.ci`` file defines or calls."""

	title: str
	place: str
	"""Where it is declared, as GCC prints it: empty for a placeholder, ``<built-in>`` for a
	routine of GCC's own."""
	defined: bool
	"""Whether the unit defines it."""
	bytes: int | None
	"""Its frame, when GCC also printed the stack usage."""


class CallgraphFile(Struct):
	"""One ``.ci`` file's functions and call edges."""

	path: Path
	source: str
	"""The unit's source, as its command line named it."""
	nodes: tuple[CallgraphNode, ...]
	edges: tuple[CallEdge, ...]


def callgraph_files(build_directory: Path) -> tuple[CallgraphFile, ...]:
	return tuple(map(callgraph_file, sorted(build_directory.glob("**/*.ci"))))


def callgraph_file(path: Path) -> CallgraphFile:
	graph = _parse_body(_tokenize(path.read_text()), 0, "graph").value
	return CallgraphFile(
		path=path,
		source=graph.title if graph.title is not None else path.name.removesuffix(".ci"),
		nodes=tuple(_node(entry) for entry in graph.entries.get("node", ()) if "title" in entry),
		edges=tuple(map(_edge, graph.entries.get("edge", ()))),
	)


def _node(entry: dict[str, str]) -> CallgraphNode:
	label = entry.get("label", "").split(r"\n")
	return CallgraphNode(
		title=entry["title"],
		place=next(iter(label[1:2]), ""),
		defined=entry.get("shape") != "ellipse",
		bytes=_frame_bytes(next(iter(label[2:3]), "")),
	)


def _frame_bytes(usage: str) -> int | None:
	"""The bytes a node's stack usage states.

	>>> _frame_bytes("264 bytes (static)"), _frame_bytes("")
	(264, None)
	"""
	match _FRAME_BYTES.match(usage):
		case None:
			return None
		case found:
			return int(found["bytes"])


def node_locations(file: CallgraphFile) -> Mapping[str, SourceLocation]:
	return merged(map(_node_location, file.nodes))


def _node_location(node: CallgraphNode) -> Mapping[str, SourceLocation]:
	match _location(node.place):
		case None:
			return {}
		case location:
			return {node.title: location}


def indirect_calls(path: Path) -> tuple[IndirectCall, ...]:
	return tuple(
		IndirectCall(caller=entry["sourcename"], location=location)
		for entry in _parse_body(_tokenize(path.read_text()), 0, "graph").value.entries.get(
			"edge", ()
		)
		if entry.get("targetname") == "__indirect_call"
		if (location := _location(entry.get("label", ""))) is not None
	)


def libcall_nodes(file: CallgraphFile) -> frozenset[str]:
	"""The calls GCC records as ``<built-in>``: libgcc and libc routines it emits itself."""
	return frozenset(node.title for node in file.nodes if node.place == "<built-in>")


def _location(place: str) -> SourceLocation | None:
	"""A ``path:line:column`` place.

	>>> _location("/src/kernel/timeout.c:397:4")
	SourceLocation(file='timeout.c', line=397, column=4)
	>>> _location("timeout.c") is None
	True
	"""
	match _LOCATED.fullmatch(place):
		case None:
			return None
		case located:
			return SourceLocation(
				file=PurePosixPath(located["path"]).name,
				line=int(located["line"]),
				column=int(located["column"]),
			)


def _edge(entry: dict[str, str]) -> CallEdge:
	missing = next((key for key in ("sourcename", "targetname") if key not in entry), None)
	if missing is not None:
		raise ValueError(f"edge entry is missing {missing!r}")
	return CallEdge(caller=entry["sourcename"], callee=entry["targetname"])


def _tokenize(text: str) -> tuple[str, ...]:
	"""Split a VCG text into its quoted strings, punctuation and bare words.

	>>> _tokenize('graph: { title: "a b" }')
	('graph', ':', '{', 'title', ':', 'a b', '}')
	>>> _tokenize('edge: "open')
	Traceback (most recent call last):
	ValueError: unterminated string at offset 6
	"""
	return tuple(_token(match) for match in _TOKEN.finditer(text))


def _token(match: re.Match[str]) -> str:
	if match["unterminated"] is not None:
		raise ValueError(f"unterminated string at offset {match.start()}")
	return match["quoted"] if match["quoted"] is not None else match[0]


def _parse_body(
	tokens: tuple[str, ...],
	index: int,
	key: str,
) -> _Parsed[_VcgGraph]:
	if tokens[index] != key or tokens[index + 1] != ":" or tokens[index + 2] != "{":
		raise ValueError(f"expected '{key}: {{' at token {index}")
	title: str | None = None
	entries: dict[str, list[dict[str, str]]] = {}
	index += 3
	while tokens[index] != "}":
		entry_key = tokens[index]
		if tokens[index + 1] != ":":
			raise ValueError(f"expected ':' after '{entry_key}' at token {index + 1}")
		index += 2
		if tokens[index] == "{":
			parsed = _parse_entry(tokens, index)
			entries.setdefault(entry_key, []).append(parsed.value)
			index = parsed.end
		else:
			title = tokens[index] if entry_key == "title" else title
			index += 1
	return _Parsed(value=_VcgGraph(title=title, entries=entries), end=index + 1)


def _parse_entry(tokens: tuple[str, ...], index: int) -> _Parsed[dict[str, str]]:
	entry: dict[str, str] = {}
	index += 1
	while tokens[index] != "}":
		entry_key = tokens[index]
		if tokens[index + 1] != ":":
			raise ValueError(f"expected ':' after '{entry_key}' at token {index + 1}")
		index += 2
		entry[entry_key] = tokens[index]
		index += 1
	return _Parsed(value=entry, end=index + 1)
