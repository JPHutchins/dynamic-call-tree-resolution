# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""Narrowing an indirect call to what its field can hold, assuming no cast writes it (#159)."""

from __future__ import annotations

from bisect import bisect_right
from functools import partial
from itertools import chain, groupby
from typing import TYPE_CHECKING, assert_never

from salix import Struct

from dynamic_call_tree_resolution.composition import flatmap
from dynamic_call_tree_resolution.descriptors import (
	Element,
	Function,
	Null,
	Other,
	Parameter,
	Variable,
)
from dynamic_call_tree_resolution.model import ANONYMOUS, Field
from dynamic_call_tree_resolution.points_to import field_slots, pointer_at
from dynamic_call_tree_resolution.vsa.abi import normalized
from dynamic_call_tree_resolution.vsa.links import function_covering

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator, Mapping

	from dynamic_call_tree_resolution.descriptors import Descriptor, Descriptors, Place, Site, Store
	from dynamic_call_tree_resolution.model import Address, LineSpan, Program, SourceLocation


class FieldNarrowing(Struct):
	"""What a site's field can hold: its initializers and the functions stored into it."""

	field: Field
	targets: frozenset[Address]


class NarrowedSpan(Struct):
	"""Code whose line places it at a call through a narrowable field."""

	start: Address
	end: Address
	narrowing: FieldNarrowing


class _SiteKey(Struct, order=True):
	"""Where an indirect call is, by function and source location."""

	function: str
	location: SourceLocation


class _StoredValue(Struct):
	"""A value the descriptors saw stored into a field."""

	field: Field
	value: Descriptor


class _NamedAddress(Struct, order=True):
	"""One of the names a function symbol gives an address."""

	address: Address
	name: str


def field_narrowings(
	program: Program, descriptors: Descriptors, spans: tuple[LineSpan, ...]
) -> tuple[NarrowedSpan, ...]:
	targets = field_targets(program, descriptors.stores)
	span_field = partial(
		_span_field, program, _callees(descriptors.sites), _names_by_address(program)
	)
	narrowed_spans = (
		NarrowedSpan(
			start=span.start,
			end=span.end,
			narrowing=FieldNarrowing(field=field, targets=targets[field]),
		)
		for span, field in zip(spans, map(span_field, spans), strict=True)
		if field is not None and field in targets
	)
	return tuple(sorted(narrowed_spans, key=_span_start))


def narrowing_at(spans: tuple[NarrowedSpan, ...], address: Address) -> FieldNarrowing | None:
	match spans[bisect_right(spans, address, key=_span_start) - 1 :][:1]:
		case (NarrowedSpan(start=start, end=end, narrowing=narrowing),) if start <= address < end:
			return narrowing
		case _:
			return None


def narrowed(
	candidates: frozenset[Address], spans: tuple[NarrowedSpan, ...], address: Address
) -> frozenset[Address]:
	"""The candidates, or, when there are none, what the site's field holds."""
	match candidates or narrowing_at(spans, address):
		case frozenset():
			return candidates
		case None:
			return frozenset()
		case FieldNarrowing(targets=targets):
			return targets
		case _ as unreachable:
			assert_never(unreachable)


def _span_start(span: NarrowedSpan) -> Address:
	return span.start


def field_targets(
	program: Program, stores: tuple[Store, ...]
) -> Mapping[Field, frozenset[Address]]:
	"""Each field that holds only known functions, and at least one.

	A field holds what its instances in the image are initialized to and what every store
	into it stores. A store of anything but a function or a null leaves the field unknown, and
	so does a member of its name that the image holds in a record whose name can't be matched.
	"""
	stored = _stored(stores)
	slots = field_slots(program)
	functions = {normalized(address, program.machine): address for address in program.functions}
	held = {
		field: _held(
			program,
			functions,
			slots.get(field, frozenset()),
			stored.get(field, frozenset()),
		)
		for field in slots.keys() | stored.keys()
	}
	unmatched = _unmatched_members(slots)
	return {
		field: targets
		for field, targets in held.items()
		if targets and field.member not in unmatched
	}


def _unmatched_members(fields: Iterable[Field]) -> frozenset[str]:
	"""The members that the image holds in records without a tag, which stores and sites name otherwise."""
	return frozenset(field.member for field in fields if not _has_tag(field.record))


def _has_tag(record: str) -> bool:
	return record.startswith(("struct ", "union ")) and ANONYMOUS not in record


def _held(
	program: Program,
	functions: Mapping[Address, Address],
	slots: frozenset[Address],
	stored: frozenset[Descriptor],
) -> frozenset[Address]:
	initialized = (pointer_at(program, slot) for slot in slots)
	initial = frozenset(value for value in initialized if value)
	values = tuple(_stored_functions(program, functions, value) for value in stored)
	return (
		initial.union(*(value for value in values if value is not None))
		if None not in values and initial <= program.functions.keys()
		else frozenset()
	)


def _stored_functions(
	program: Program, functions: Mapping[Address, Address], value: Descriptor
) -> frozenset[Address] | None:
	match value:
		case Function(symbol=symbol):
			starts = program.symbol_addresses.get(symbol, frozenset())
			return (
				frozenset(functions[start] for start in starts)
				if starts and starts <= functions.keys()
				else None
			)
		case Null():
			return frozenset()
		case Field() | Variable() | Parameter() | Element() | Other():
			return None
		case _ as unreachable:
			assert_never(unreachable)


def _stored(stores: tuple[Store, ...]) -> Mapping[Field, frozenset[Descriptor]]:
	fields = (_stored_field(store.place) for store in stores)
	stored_values = (
		_StoredValue(field=field, value=store.value)
		for store, field in zip(stores, fields, strict=True)
		if field is not None
	)
	return {
		field: frozenset(stored.value for stored in group)
		for field, group in groupby(sorted(stored_values, key=_stored_into), key=_stored_into)
	}


def _stored_field(place: Place) -> Field | None:
	match place:
		case Field():
			return place
		case Variable():
			return None
		case _ as unreachable:
			assert_never(unreachable)


def _stored_into(stored: _StoredValue) -> Field:
	return stored.field


def _callees(sites: tuple[Site, ...]) -> Mapping[_SiteKey, frozenset[Descriptor]]:
	return {
		key: frozenset(site.callee for site in group)
		for key, group in groupby(sorted(sites, key=_site_key), key=_site_key)
	}


def _site_key(site: Site) -> _SiteKey:
	return _SiteKey(function=site.function, location=site.location)


def _names_by_address(program: Program) -> Mapping[Address, frozenset[str]]:
	named_addresses = chain.from_iterable(
		_addresses_named(name, addresses) for name, addresses in program.symbol_addresses.items()
	)
	return {
		address: frozenset(named.name for named in group)
		for address, group in groupby(sorted(named_addresses), key=_address_of)
	}


def _addresses_named(name: str, addresses: Iterable[Address]) -> Iterator[_NamedAddress]:
	return (_NamedAddress(address=address, name=name) for address in addresses)


def _address_of(named: _NamedAddress) -> Address:
	return named.address


def _span_field(
	program: Program,
	callees: Mapping[_SiteKey, frozenset[Descriptor]],
	names: Mapping[Address, frozenset[str]],
	span: LineSpan,
) -> Field | None:
	function = function_covering(program, span.start)
	return (
		_site_field(
			callees,
			names.get(normalized(function.address, program.machine), frozenset()),
			span.location,
		)
		if function is not None
		else None
	)


def _site_field(
	callees: Mapping[_SiteKey, frozenset[Descriptor]],
	names: frozenset[str],
	location: SourceLocation,
) -> Field | None:
	named_callees = flatmap(
		lambda name: callees.get(_SiteKey(function=name, location=location), frozenset()), names
	)
	match tuple(frozenset(named_callees)):
		case (Field() as field,):
			return field
		case _:
			return None
