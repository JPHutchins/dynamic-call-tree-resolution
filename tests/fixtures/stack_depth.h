#pragma once

#include "harness.h"

#include <stdint.h>

extern uint32_t initial_stack[];

enum { painted_words = 1024, paint = 0xa5a5a5a5u };

[[gnu::always_inline]] static inline void paint_stack(void) {
	uint32_t * stack_pointer;
	__asm__ volatile ("mov %0, sp" : "=r"(stack_pointer));
	for (uint32_t volatile * word = initial_stack - painted_words; word < stack_pointer; ++word) {
		*word = paint;
	}
}

[[gnu::always_inline]] static inline void observe_stack_depth(void) {
	static char digits[] = "00000";
	uint32_t volatile const * deepest = initial_stack - painted_words;
	while (*deepest == paint) {
		++deepest;
	}
	unsigned bytes = (initial_stack - deepest) * sizeof(*deepest);
	for (int digit = sizeof(digits) - 2; digit >= 0; --digit) {
		digits[digit] = '0' + bytes % 10;
		bytes /= 10;
	}
	observe(digits);
}
