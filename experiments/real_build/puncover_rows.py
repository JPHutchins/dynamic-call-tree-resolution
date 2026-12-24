# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""puncover's stack size of each entry, with and without the paper's two hand-entered calls.

``python -m experiments.real_build.puncover_rows BUILD...``, with ``arm-none-eabi-*`` on PATH.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Final
from unittest.mock import patch

from puncover import collector as puncover_collector
from puncover.builders import Builder, ElfBuilder
from puncover.collector import Collector
from puncover.gcc_tools import GCCTools
from salix import Struct

if TYPE_CHECKING:
	from collections.abc import Mapping


class AddedCall(Struct):
	"""A call that puncover doesn't see."""

	caller: str
	callee: str


ADDED: Final = (
	AddedCall("z_impl_can_send", "can_mcan_send"),
	AddedCall("can_mcan_send", "gs_usb_can_tx_callback"),
)
ENTRIES: Final = (
	"idle",
	"bg_thread_main",
	"_isr_wrapper",
	"log_process_thread_func",
	"work_queue_main",
	"usbd_thread",
	"udc_sam_usbhs_thread_0",
	"udc_stm32_thread_handler",
	"udc_mcux_work_handler",
	"gs_usb_rx_thread",
	"gs_usb_tx_thread",
)


def sizes(build: Path, added: tuple[AddedCall, ...]) -> Mapping[str, int]:
	gcc = shutil.which("arm-none-eabi-gcc")
	if gcc is None:
		raise RuntimeError("arm-none-eabi-gcc is not on PATH")
	collected = Collector(GCCTools(str(Path(gcc).with_name("arm-none-eabi-"))))
	builder = ElfBuilder(collected, None, str(build / "zephyr/zephyr.elf"), str(build))
	build_call_trees = Builder.build_call_trees

	def with_added(self: Builder) -> None:
		for call in added:
			for caller in _functions(self.collector, call.caller):
				for callee in _functions(self.collector, call.callee):
					self.collector.add_function_call(caller, callee)
		build_call_trees(self)

	with patch.object(Builder, "build_call_trees", with_added):
		builder.build()
	return {
		entry: function["deepest_callee_tree"][0]
		for entry in ENTRIES
		for function in _functions(collected, entry)
	}


def _functions(collected: Collector, name: str) -> tuple[dict[str, object], ...]:
	return tuple(
		function
		for function in collected.all_functions()
		if function[puncover_collector.NAME] == name
	)


if __name__ == "__main__":
	for build in map(Path, sys.argv[1:]):
		without, together = sizes(build, ()), sizes(build, ADDED)
		print(f"== {build.name}")
		for entry, size in without.items():
			print(f"{entry}: {size}, with the two calls {together[entry]}")
