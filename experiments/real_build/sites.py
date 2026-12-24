# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""A build's unresolved indirect calls, each with its cause and what it really calls."""

from __future__ import annotations

import re
import subprocess
from functools import partial
from itertools import batched, groupby
from typing import TYPE_CHECKING

from salix import Struct

from dynamic_call_tree_resolution.call_sites import site_targets
from dynamic_call_tree_resolution.cli.expansion import field_narrowed_spans
from dynamic_call_tree_resolution.descriptors import load_descriptors
from dynamic_call_tree_resolution.field_narrowing import narrowing_at
from dynamic_call_tree_resolution.model import Address, Dead, Field
from dynamic_call_tree_resolution.points_to import field_slots, in_writable_memory, pointer_at
from experiments.real_build.truth import HIDING_OBJECT, MERGED, TRUTHS, Cause, Merged, Truth

if TYPE_CHECKING:
	from collections.abc import Iterable, Mapping
	from pathlib import Path

	from dynamic_call_tree_resolution.call_sites import ProgramResolution
	from dynamic_call_tree_resolution.field_narrowing import FieldNarrowing, NarrowedSpan
	from dynamic_call_tree_resolution.model import CallSite, Program


class Place(Struct):
	"""A function and the source line in it that an address comes from."""

	function: str
	line: str


class Located(Struct):
	"""A site no analysis resolves, with why, and what the source says it calls."""

	site: Address
	place: Place
	within: str
	"""The outermost function the place was inlined into."""
	cause: Cause
	field: Field | None
	targets: frozenset[Address]
	source: str


class _DescribedCall(Struct, order=True):
	"""A call the descriptors saw load its callee from a field."""

	line: str
	field: Field


def _line_of(call: _DescribedCall) -> str:
	return call.line


def located_sites(
	elf: Path, program: Program, resolution: ProgramResolution
) -> tuple[Located, ...]:
	sites = unresolved_sites(program, resolution)
	context = _Context(
		program=program,
		chains=places(elf, (site.site_address for site in sites)),
		spans=field_narrowed_spans(elf, program),
		slots=field_slots(program),
		described=_described(elf),
	)
	return tuple(map(partial(_located, context), sites))


def unresolved_sites(program: Program, resolution: ProgramResolution) -> tuple[CallSite, ...]:
	by_slot = {assignment.slot: assignment for assignment in resolution.assignments}
	return tuple(
		site
		for site in resolution.sites
		if not isinstance(site.target, Dead)
		and site.external is None
		and not site_targets(program, site, by_slot)
	)


def places(elf: Path, addresses: Iterable[Address]) -> Mapping[Address, tuple[Place, ...]]:
	"""Each address's source places, innermost first."""
	listing = subprocess.run(
		["arm-none-eabi-addr2line", "-e", str(elf), "-f", "-i", "-a"],
		input="\n".join(map(hex, addresses)),
		text=True,
		capture_output=True,
		check=True,
	).stdout
	return {
		int(address, 16): tuple(
			Place(function=function, line=line.split(" ")[0].rsplit("/", 1)[-1])
			for function, line in batched(rest.strip().splitlines(), 2, strict=True)
		)
		for address, rest in re.findall(
			r"^(0x[0-9a-f]+)\n((?:(?!0x).*\n?)*)", listing, re.MULTILINE
		)
	}


def _described(elf: Path) -> Mapping[str, frozenset[Field]]:
	"""The fields the descriptors saw a call load from, by source line."""
	calls = sorted(
		_DescribedCall(f"{site.location.file}:{site.location.line}", site.callee)
		for site in load_descriptors(elf.parent / "descriptors.txt").sites
		if isinstance(site.callee, Field)
	)
	return {
		line: frozenset(call.field for call in group)
		for line, group in groupby(calls, key=_line_of)
	}


class _Context(Struct):
	"""What a site's truth is looked up in."""

	program: Program
	chains: Mapping[Address, tuple[Place, ...]]
	spans: tuple[NarrowedSpan, ...]
	slots: Mapping[Field, frozenset[Address]]
	described: Mapping[str, frozenset[Field]]


def _located(context: _Context, site: CallSite) -> Located:
	chain = context.chains[site.site_address]
	place = chain[0]
	fields = context.described.get(place.line, frozenset())
	narrowing = narrowing_at(context.spans, site.site_address)
	truth = (
		_hidden(context.program, place, fields)
		or next((truth for truth in TRUTHS if _is_at(truth, place)), None)
		or (_narrowed(context, place, narrowing) if narrowing is not None else None)
	)
	if truth is None:
		raise LookupError(f"{site.site_address:#x}: no truth for {place.function} at {place.line}")
	merged = next((merged for merged in MERGED if _is_at(merged, place)), None)
	return Located(
		site=site.site_address,
		place=place,
		within=chain[-1].function,
		cause=truth.cause,
		field=narrowing.field if narrowing is not None else next(iter(fields), None),
		targets=_named(context.program, truth.targets)
		| _named(context.program, merged.targets if merged is not None else ()),
		source=truth.source if merged is None else f"{truth.source}; merged with {merged.source}",
	)


def _is_at(known: Truth | Merged, place: Place) -> bool:
	return known.function == place.function and known.place == place.line


def _named(program: Program, names: tuple[str, ...]) -> frozenset[Address]:
	found = frozenset(
		address for address, function in program.functions.items() if function.name in names
	)
	if names and not found:
		raise LookupError(f"none of {', '.join(names)} is in the image")
	return found


def _narrowed(context: _Context, place: Place, narrowing: FieldNarrowing) -> Truth:
	slots = context.slots.get(narrowing.field, frozenset())
	writable = any(in_writable_memory(context.program, slot) for slot in slots)
	return Truth(
		function=place.function,
		place=place.line,
		cause=Cause.STORED_FUNCTION if writable or not slots else Cause.CONSTANT_TABLE,
		targets=tuple(context.program.functions[target].name for target in narrowing.targets),
		source=f"{narrowing.field.record}.{narrowing.field.member}'s initializers and stores",
	)


def _hidden(program: Program, place: Place, fields: frozenset[Field]) -> Truth | None:
	"""What the table that an empty object hides holds in the field, read at that address."""
	layout = program.layouts.get("struct udc_api")
	table = next(
		(found.address for found in program.objects.values() if found.name == HIDING_OBJECT), None
	)
	member = next((field.member for field in fields if field.record == "struct udc_api"), None)
	if layout is None or table is None or member is None:
		return None
	target = pointer_at(program, Address(table + layout.extents[member].offset))
	return (
		Truth(
			function=place.function,
			place=place.line,
			cause=Cause.HIDDEN_TABLE,
			targets=(program.functions[target].name,),
			source=f"drivers/usb/udc/udc_sam_usbhs.c:1665, .{member}",
		)
		if target
		else None
	)
