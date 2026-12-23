# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Tests for :mod:`dynamic_call_tree_resolution.callgraph`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from dynamic_call_tree_resolution import CallEdge
from dynamic_call_tree_resolution.callgraph import (
	CallgraphNode,
	callgraph_file,
	libcall_nodes,
	load_callgraph,
	node_locations,
	parse_callgraph,
)
from dynamic_call_tree_resolution.model import SourceLocation

if TYPE_CHECKING:
	from pathlib import Path

VCG_CONTENT = """\
graph: {
title: "callgraph"
node: { title: "main" label: "main\\n/path/to/main.c:13:1\\n8 bytes (static)\\n0 dynamic objects" }
node: { title: "can_send" label: "can_send\\n" shape : ellipse }
edge: { sourcename: "main" targetname: "can_send" label: "/path/to/main.c:24\\n" }
edge: { sourcename: "can_send" targetname: "z_impl_can_send" label: "16 bytes (static)\\n" }
}
"""


def test_parse_callgraph(tmp_path: Path) -> None:
	path = tmp_path / "canbus.c.ci"
	path.write_text(VCG_CONTENT)
	assert parse_callgraph(path) == (
		CallEdge(caller="main", callee="can_send"),
		CallEdge(caller="can_send", callee="z_impl_can_send"),
	)


def test_a_callgraph_file_tells_what_its_unit_defines_and_where(tmp_path: Path) -> None:
	path = tmp_path / "t.c.ci"
	path.write_text(
		'graph: { title: "src/t.c"\n'
		'node: { title: "src/t.c:hidden" label: "hidden\\nsrc/t.c:3:39\\n8 bytes (static)\\n0 dynamic objects" }\n'
		'node: { title: "unmeasured" label: "unmeasured\\nsrc/t.c:4:1" }\n'
		'node: { title: "observe" label: "observe\\nharness.h:3:6" shape : ellipse }\n'
		'node: { title: "memset" label: "memset\\nsrc/t.c:5:1" }\n'
		'node: { title: "memset" label: "memset\\n<built-in>" shape : ellipse }\n'
		'node: { title: "memcpy" label: "memcpy\\n<built-in>" shape : ellipse }\n'
		'node: { title: "__indirect_call" label: "Indirect Call Placeholder" shape : ellipse }\n'
		"}\n"
	)
	file = callgraph_file(path)
	assert (file.source, file.nodes, libcall_nodes(file), node_locations(file)) == (
		"src/t.c",
		(
			CallgraphNode("src/t.c:hidden", "src/t.c:3:39", defined=True, bytes=8),
			CallgraphNode("unmeasured", "src/t.c:4:1", defined=True, bytes=None),
			CallgraphNode("observe", "harness.h:3:6", defined=False, bytes=None),
			CallgraphNode("memset", "src/t.c:5:1", defined=True, bytes=None),
			CallgraphNode("memset", "<built-in>", defined=False, bytes=None),
			CallgraphNode("memcpy", "<built-in>", defined=False, bytes=None),
			CallgraphNode("__indirect_call", "", defined=False, bytes=None),
		),
		frozenset({"memcpy", "memset"}),
		{
			"src/t.c:hidden": SourceLocation(file="t.c", line=3, column=39),
			"unmeasured": SourceLocation(file="t.c", line=4, column=1),
			"observe": SourceLocation(file="harness.h", line=3, column=6),
			"memset": SourceLocation(file="t.c", line=5, column=1),
		},
	)


def test_parse_callgraph_without_edges(tmp_path: Path) -> None:
	path = tmp_path / "empty.ci"
	path.write_text('graph: { title: "callgraph" node: { title: "leaf" } }\n')
	assert parse_callgraph(path) == ()


def test_parse_callgraph_rejects_malformed_graph(tmp_path: Path) -> None:
	path = tmp_path / "bad.ci"
	path.write_text("graph: { edge: { sourcename main }\n")
	with pytest.raises(ValueError, match="expected ':' after 'sourcename'"):
		parse_callgraph(path)


def test_parse_callgraph_rejects_graph_without_braces(tmp_path: Path) -> None:
	path = tmp_path / "bad.ci"
	path.write_text('graph: edge: { sourcename: "main" }\n')
	with pytest.raises(ValueError, match=r"expected 'graph: {'"):
		parse_callgraph(path)


def test_parse_callgraph_rejects_edge_without_target(tmp_path: Path) -> None:
	path = tmp_path / "bad.ci"
	path.write_text('graph: { edge: { sourcename: "main" } }\n')
	with pytest.raises(ValueError, match="targetname"):
		parse_callgraph(path)


def test_parse_callgraph_rejects_entry_without_colon(tmp_path: Path) -> None:
	path = tmp_path / "bad.ci"
	path.write_text('graph: { edge sourcename: "main" }\n')
	with pytest.raises(ValueError, match="expected ':' after 'edge'"):
		parse_callgraph(path)


def test_load_callgraph_collects_all_ci_files(tmp_path: Path) -> None:
	build_directory = tmp_path / "build"
	nested = build_directory / "CMakeFiles" / "app.dir"
	nested.mkdir(parents=True)
	(nested / "a.c.ci").write_text('graph: { edge: { sourcename: "a" targetname: "b" } }\n')
	(nested / "b.c.ci").write_text('graph: { edge: { sourcename: "b" targetname: "c" } }\n')
	assert load_callgraph(build_directory) == (
		CallEdge(caller="a", callee="b"),
		CallEdge(caller="b", callee="c"),
	)
