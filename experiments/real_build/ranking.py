# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""What each cause is worth: the stacks that become exact when it is removed.

``python -m experiments.real_build.ranking BUILD...`` prints, for each build, every cause alone,
all causes but each one, and the order that makes the most stacks exact first.
"""

from __future__ import annotations

import sys
from collections import Counter
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Final

from salix import Struct

from experiments.real_build.builds import STACKS, analyzed, depths
from experiments.real_build.truth import Cause

if TYPE_CHECKING:
	from collections.abc import Callable, Iterator, Mapping

	from experiments.real_build.builds import Depth

IN_THE_GRAPH: Final = frozenset(
	{
		Cause.MERGED_CALLS,
		Cause.OTHER_NAME,
		Cause.EVERY_CALLER,
		Cause.LOG_IN_LOG,
		Cause.SWITCH_HELPER,
		Cause.SHARED_BODY,
	}
)
"""The causes that lie in the graph and not at an unresolved call."""

type Rows = Callable[[frozenset[Cause]], Mapping[str, Depth]]


class Worth(Struct, order=True):
	"""What removing causes gives: more exact stacks first, then smaller bounds."""

	exact: int
	less: int
	"""The bounds' sum, negated."""


def worth(rows: Rows, removed: frozenset[Cause]) -> Worth:
	found = rows(removed).values()
	return Worth(
		exact=sum(depth.exact for depth in found), less=-sum(depth.bytes for depth in found)
	)


def exact(rows: Rows, removed: frozenset[Cause]) -> tuple[str, ...]:
	return tuple(sorted(stack for stack, depth in rows(removed).items() if depth.exact))


def order(
	rows: Rows, left: frozenset[Cause], removed: frozenset[Cause] = frozenset()
) -> Iterator[Cause]:
	"""The causes, each the one that is worth most with those before it already removed."""

	def together(cause: Cause) -> Worth:
		return worth(rows, removed | {cause})

	if left:
		best = max(sorted(left), key=together)
		yield best
		yield from order(rows, left - {best}, removed | {best})


def report(directory: Path) -> None:
	build = analyzed(directory, with_truth=True)

	@cache
	def rows(removed: frozenset[Cause]) -> Mapping[str, Depth]:
		return {entry: depth for entry, depth in depths(build, removed).items() if entry in STACKS}

	sites = Counter(located.cause for located in build.located)
	causes = IN_THE_GRAPH.union(sites)
	print(f"== {directory.name}: {len(exact(rows, frozenset()))} exact")
	for entry, depth in rows(causes).items():
		print(f"without any cause, {entry}: {depth.bytes}{'' if depth.exact else ' at least'}")
	for cause in sorted(causes):
		alone, others = exact(rows, frozenset({cause})), exact(rows, causes - {cause})
		print(
			f"{cause.name}: {sites[cause]} calls; exact without it alone {len(alone)}, "
			f"without every other {len(others)}: {', '.join(others)}"
		)
	ranked = tuple(order(rows, causes))
	for count, cause in enumerate(ranked, start=1):
		together = exact(rows, frozenset(ranked[:count]))
		print(f"+ {cause.name}: {len(together)} exact: {', '.join(together)}")


if __name__ == "__main__":
	for given in sys.argv[1:]:
		report(Path(given))
