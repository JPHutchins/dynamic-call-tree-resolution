# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT

"""What CANnectivity v1.4.0's unresolved indirect calls really call, read from its source."""

from __future__ import annotations

from enum import StrEnum
from typing import Final

from salix import Struct


class Cause(StrEnum):
	"""Why the analysis has no target for an indirect call."""

	CONSTANT_TABLE = "a constant table, reached through a pointer it can't follow"
	STORED_FUNCTION = "a writable field that only known functions are stored into"
	HIDDEN_TABLE = "a constant table hidden by an empty object at its address"
	LOCAL_COPY = "a constant table's field, copied to a local before the call"
	STORED_ARGUMENT = "a field stored from an argument"
	ARGUMENT = "an argument, or a field of an object on the caller's stack"
	NEVER_SET = "a hook that nothing sets"
	RETURN = "a return through a register, not a call"
	MERGED_CALLS = "calls that GCC records apart and its code makes from one place"
	OTHER_NAME = "a call between a function and its clone or twin, read as recursion"
	EVERY_CALLER = "one call's targets joined over all its callers, read as recursion"
	LOG_IN_LOG = "the logger's own warning, a real cycle that its messages end after one round"
	SWITCH_HELPER = "a jump table behind a call to __gnu_thumb1_case_*, read as running on"
	SHARED_BODY = "a library function that branches into another's body"


class Truth(Struct):
	"""The functions that one source line calls through a pointer."""

	function: str
	place: str
	cause: Cause
	targets: tuple[str, ...]
	"""Every function some board's image can call here, whether or not every image holds it."""
	source: str
	"""The lines that set the pointer, or why nothing does."""


HIDING_OBJECT: Final = "__pinctrl_states__device_dts_ord_59"
"""The empty object at the address of canbardo's ``udc_sam_usbhs_api``."""


class Merged(Struct):
	"""What a place calls beside its own line's targets, where GCC merged two calls into one."""

	function: str
	place: str
	targets: tuple[str, ...]
	source: str


MERGED: Final[tuple[Merged, ...]] = (
	Merged(
		"z_impl_gpio_port_clear_bits_raw",
		"gpio.h:1462",
		(
			"gpio_sam_port_set_bits_raw",
			"gpio_stm32_port_set_bits_raw",
			"gpio_mcux_lpc_port_set_bits_raw",
		),
		"include/zephyr/drivers/gpio.h:1419",
	),
	Merged(
		"usbd_class_control_to_host",
		"usbd_class_api.h:69",
		("gs_usb_control_to_dev",),
		"subsys/usb/device_next/usbd_class_api.h:102; cannectivity gs_usb.c:1658",
	),
	Merged(
		"vendor_device_request",
		"usbd_ch9.c:955",
		("cannectivity_usb_vendorcode_handler",),
		"subsys/usb/device_next/usbd_ch9.c:961; cannectivity usb.c:310",
	),
)


class Round(Struct):
	"""A cycle in the graph that the code can go round only once more."""

	cause: Cause
	closing_callers: tuple[str, ...]
	again: str
	"""What the closing callers call to go round again."""
	nested: tuple[str, ...]
	"""The functions that the second round runs."""
	ends: tuple[str, ...]
	"""What the second round doesn't call."""
	source: str


ROUNDS: Final[tuple[Round, ...]] = (
	Round(
		Cause.LOG_IN_LOG,
		("z_impl_z_log_msg_static_create", "cbprintf_package_convert"),
		"z_impl_z_log_msg_static_create",
		("z_impl_z_log_msg_static_create", "cbprintf_package_convert"),
		("z_impl_z_log_msg_static_create",),
		"subsys/logging/log_msg.c:316; lib/os/cbprintf_packaged.c:1007: constant formats",
	),
	Round(
		Cause.EVERY_CALLER,
		("led_state_normal_stopped_entry",),
		"smf_set_state",
		("smf_set_state", "smf_execute_all_entry_actions"),
		("led_state_normal_stopped_entry", "led_state_identify_entry"),
		"cannectivity led.c:233 enters LED_STATE_NORMAL_STARTED only",
	),
)

_LENGTH: Final = ("log_msg_generic_get_wlen",)
_LENGTH_SOURCE: Final = "subsys/logging/log_core.c:140"
_COPY: Final = ("z_cbprintf_cpy",)
_COPY_SOURCE: Final = "include/zephyr/sys/cbprintf.h:591"
_ALLOCATORS: Final = ("sys_heap_noalign_alloc", "sys_heap_aligned_alloc")


def _length(function: str, line: int) -> Truth:
	return Truth(function, f"mpsc_pbuf.c:{line}", Cause.STORED_ARGUMENT, _LENGTH, _LENGTH_SOURCE)


def _copy(function: str, line: int) -> Truth:
	return Truth(function, f"cbprintf_packaged.c:{line}", Cause.ARGUMENT, _COPY, _COPY_SOURCE)


def _event(function: str, line: int) -> Truth:
	return Truth(
		function,
		f"udc_common.c:{line}",
		Cause.STORED_ARGUMENT,
		("usbd_event_carrier",),
		"subsys/usb/device_next/usbd_core.c:232",
	)


def _state_change(line: int) -> Truth:
	return Truth(
		"can_mcan_state_change_handler",
		f"can_mcan.c:{line}",
		Cause.STORED_ARGUMENT,
		("gs_usb_can_state_change_callback",),
		"cannectivity gs_usb.c:1533",
	)


def _transmitted(function: str, line: int) -> Truth:
	return Truth(
		function,
		f"can_mcan.c:{line}",
		Cause.STORED_ARGUMENT,
		("gs_usb_can_tx_callback",),
		"cannectivity gs_usb.c:1294",
	)


def _channels(function: str, line: int, prefix: str, source_line: int) -> Truth:
	return Truth(
		function,
		f"counter_stm32_timer.c:{line}",
		Cause.CONSTANT_TABLE,
		tuple(f"{prefix}{channel}" for channel in range(1, 5)),
		f"drivers/counter/counter_stm32_timer.c:{source_line}",
	)


def _usb_interface(function: str, line: int, target: str) -> Truth:
	return Truth(
		function,
		f"udc_mcux_ip3511.c:{line}",
		Cause.CONSTANT_TABLE,
		(f"USB_DeviceLpc3511Ip{target}",),
		"drivers/usb/udc/udc_mcux_ip3511.c:809",
	)


def _never_set(function: str, place: str, source: str) -> Truth:
	return Truth(function, place, Cause.NEVER_SET, (), source)


def _return(function: str, place: str) -> Truth:
	return Truth(function, place, Cause.RETURN, (), "pop {r3}; add sp, #n; bx r3")


TRUTHS: Final[tuple[Truth, ...]] = (
	_return("__aeabi_uidivmod", "??:?"),
	_return("USB_DevInit", "stm32g0xx_ll_usb.c:212"),
	_return("printk", "printk.c:201"),
	Truth(
		"__l_vfprintf",
		"??:?",
		Cause.ARGUMENT,
		("cbputc", "__file_str_put"),
		"lib/libc/picolibc/cbprintf.c:26; picolibc snprintf.c",
	),
	Truth(
		"cbputc",
		"cbprintf.c:19",
		Cause.ARGUMENT,
		("out_func", "cr_out_func"),
		"subsys/logging/log_output.c:133,685",
	),
	_copy("append_string", 230),
	*(_copy("cbprintf_package_convert", line) for line in (1123, 1132, 1141, 1153, 1167)),
	_length("drop_item_locked", 202),
	_length("mpsc_pbuf_commit", 418),
	_length("mpsc_pbuf_claim", 560),
	_length("mpsc_pbuf_claim", 571),
	_length("mpsc_pbuf_free", 591),
	Truth(
		"mpsc_pbuf_alloc",
		"mpsc_pbuf.c:398",
		Cause.STORED_ARGUMENT,
		("z_log_notify_drop",),
		"subsys/logging/log_core.c:141",
	),
	Truth(
		"log_output_write",
		"log_output.h:210",
		Cause.CONSTANT_TABLE,
		("char_out",),
		"subsys/logging/backends/log_backend_uart.c:237",
	),
	Truth(
		"process",
		"log_backend_uart.c:134",
		Cause.CONSTANT_TABLE,
		("log_output_msg_process",),
		"subsys/logging/log_core.c:85",
	),
	Truth(
		"z_log_msg_commit",
		"log_core.c:722",
		Cause.STORED_ARGUMENT,
		("default_lf_get_timestamp", "dummy_timestamp"),
		"subsys/logging/log_core.c:117,283",
	),
	Truth(
		"can_mcan_get_message",
		"can_mcan.c:800",
		Cause.STORED_ARGUMENT,
		("gs_usb_can_rx_callback",),
		"cannectivity gs_usb.c:1526",
	),
	Truth(
		"z_shared_isr",
		"shared_irq.c:31",
		Cause.CONSTANT_TABLE,
		("can_mcan_line_0_isr", "can_mcan_line_1_isr"),
		"the build's zephyr/isr_tables.c:32",
	),
	_state_change(500),
	_state_change(516),
	_transmitted("can_mcan_stop", 389),
	_transmitted("can_mcan_tx_event_handler", 587),
	Truth(
		"sys_clock_announce_locked",
		"timeout.c:252",
		Cause.STORED_ARGUMENT,
		(
			"z_timer_expiration_handler",
			"work_timeout",
			"triggered_work_expiration_handler",
			"z_thread_timeout",
			"slice_timeout",
		),
		"kernel/timer.c:107; work.c:1103; poll.c:730; timeout_q.h:82; timeslicing.c:83",
	),
	Truth(
		"z_timer_expiration_handler",
		"timer.c:125",
		Cause.STORED_ARGUMENT,
		("led_tick", "log_process_thread_timer_expiry_fn"),
		"cannectivity led.c:113; subsys/logging/log_core.c:1007",
	),
	Truth(
		"work_queue_main",
		"work.c:756",
		Cause.STORED_ARGUMENT,
		("triggered_work_handler", "msg_work_handler", "udc_mcux_work_handler"),
		"kernel/poll.c:654; usbd_msg.c:19; udc_mcux_ip3511.c:725",
	),
	Truth(
		"triggered_work_handler",
		"poll.c:585",
		Cause.STORED_ARGUMENT,
		("led_event_triggered_work_handler",),
		"cannectivity led.c:574",
	),
	Truth("z_alloc_helper", "mempool.c:43", Cause.ARGUMENT, _ALLOCATORS, "mempool.c:213,218"),
	Truth("z_heap_alloc_helper", "kheap.c:93", Cause.ARGUMENT, _ALLOCATORS, "kheap.c:123,140"),
	_event("udc_submit_ep_event", 204),
	_event("udc_submit_event", 183),
	Truth(
		"stm32_intc_gpio_isr",
		"intc_gpio_stm32.c:132",
		Cause.STORED_ARGUMENT,
		("gpio_stm32_isr",),
		"drivers/gpio/gpio_stm32.c:458",
	),
	Truth(
		"nxp_pint_isr",
		"intc_nxp_pint.c:201",
		Cause.STORED_ARGUMENT,
		("gpio_mcux_lpc_pint_cb",),
		"drivers/gpio/gpio_mcux_lpc.c:299",
	),
	Truth(
		"z_impl_reset_line_toggle",
		"reset.h:361",
		Cause.LOCAL_COPY,
		("reset_stm32_line_toggle", "reset_nxp_syscon_line_toggle"),
		"drivers/reset/reset_stm32.c:70; reset_lpc_syscon.c",
	),
	Truth(
		"clock_control_on",
		"clock_control.h:183",
		Cause.LOCAL_COPY,
		("mcux_lpc_syscon_clock_control_on", "stm32_clock_control_on"),
		"drivers/clock_control/clock_control_mcux_syscon.c:914",
	),
	_channels("counter_stm32_set_cc", 226, "LL_TIM_OC_GetCompareCH", 48),
	_channels("counter_stm32_set_cc", 227, "LL_TIM_OC_SetCompareCH", 40),
	_channels("counter_stm32_set_cc", 228, "LL_TIM_ClearFlag_CC", 83),
	_channels("counter_stm32_set_cc", 249, "LL_TIM_OC_SetCompareCH", 40),
	_channels("counter_stm32_set_cc", 269, "LL_TIM_EnableIT_CC", 58),
	_channels("counter_stm32_cancel_alarm", 299, "LL_TIM_DisableIT_CC", 64),
	_usb_interface("udc_mcux_control", 85, "Control"),
	_usb_interface("udc_mcux_ep_feed", 122, "Recv"),
	_usb_interface("udc_mcux_ep_feed", 127, "Send"),
	_usb_interface("udc_mcux_handler_zlt", 272, "Send"),
	_usb_interface("udc_mcux_init", 640, "Init"),
	_usb_interface("udc_mcux_shutdown", 665, "Deinit"),
	_never_set("counter_stm32_alarm_irq_handle", "counter_stm32_timer.c:506", "no alarm is set"),
	_never_set("counter_stm32_top_irq_handle", "counter_stm32_timer.c:484", "no top callback"),
	_never_set("mcux_lpc_ctimer_isr", "counter_mcux_ctimer.c:241", "no alarm is set"),
	_never_set("mcux_lpc_ctimer_isr", "counter_mcux_ctimer.c:247", "no top callback"),
	_never_set("mcux_flexcomm_isr", "uart_mcux_flexcomm.c:1038", "polled console only"),
	_never_set("nxp_gint_isr", "intc_nxp_gint.c:99", "nothing registers a callback"),
	_never_set("gpio_fire_callbacks", "gpio_utils.h:139", "nothing calls gpio_add_callback"),
	_never_set("wdt_sam_isr", "wdt_sam.c:57", "nothing installs a timeout"),
	_never_set("msg_work_handler", "usbd_msg.c:81", "nothing calls usbd_msg_register_cb"),
	_never_set("smf_execute_all_exit_actions", "smf.c:250", "cannectivity led.c:388"),
	_never_set("smf_set_state", "smf.c:387", "cannectivity led.c:388"),
	_never_set("log_backend_is_ready", "log_backend.h:162", "no backend in the image"),
	_never_set("z_impl_k_timer_stop", "timer.c:263", "led.c:113; log_core.c:1007 pass NULL"),
	_never_set("z_impl_led_on", "led.h:344", "drivers/led/led_gpio.c:70 leaves it out"),
	_never_set("z_impl_led_off", "led.h:374", "drivers/led/led_gpio.c:70 leaves it out"),
	_never_set("usbd_class_feature_halt", "usbd_class_api.h:130", "cannectivity gs_usb.c:1658"),
	_never_set("usbd_class_sof", "usbd_class_api.h:200", "cannectivity gs_usb.c:1658"),
	_never_set("usbd_class_update", "usbd_class_api.h:154", "cannectivity gs_usb.c:1658"),
	_never_set("udc_test_mode", "udc.h:495", "the board's table leaves it out"),
	_never_set("udc_stm32_clock_enable", "udc_stm32.c:424", "the device has no PHY"),
	_never_set("udc_stm32_clock_disable", "udc_stm32.c:442", "the device has no PHY"),
	_never_set("vendor_device_request", "usbd_ch9.c:955", "cannectivity usb.c:310: no to_dev"),
	_never_set("can_transceiver_enable", "transceiver.h:74", "the device has no transceiver"),
	_never_set("can_transceiver_disable", "transceiver.h:93", "the device has no transceiver"),
)
