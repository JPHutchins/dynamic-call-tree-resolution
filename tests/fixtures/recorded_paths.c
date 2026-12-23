#include "harness.h"

#ifndef RESET_ATTRIBUTE
#	define RESET_ATTRIBUTE [[noreturn]]
#endif

void rom_function(void);
void inner(void (* callee)(void));
void outer(void);
void cycle_second(void);

[[gnu::noinline, gnu::used]] void calls_rom(void) {
	rom_function();
	observe("rom");
}

[[gnu::noinline, gnu::used]] void calls_rom_in_assembly(void) {
	__asm__ volatile ("bl rom_function" ::: "r0", "r1", "r2", "r3", "ip", "lr", "cc", "memory");
	observe("rom");
}

RESET_ATTRIBUTE void rom_reset(void);

/* GCC ends this at its call, before two bytes of padding. */
[[gnu::noinline, gnu::used]] void ends_in_reset(void) {
	rom_reset();
	__builtin_unreachable();
}

[[gnu::noinline, gnu::used]] void after_reset(void) {
	observe("after reset");
}

[[noreturn, gnu::used]] void stops(void) {
	for (;;) {}
}

[[gnu::noinline]] void comes_back(void) {
	observe("back");
}

/* `inner` is the end of `outer`, and both run on into `after_inner`. */
[[gnu::naked, gnu::used]] void outer(void) {
	__asm__(
		"movw r0, :lower16:stops\n"
		"movt r0, :upper16:stops\n"
		".global inner\n"
		".type inner, %function\n"
		".thumb_func\n"
		"inner:\n"
		"push {r4, lr}\n"
		"blx r0\n"
		".size inner, . - inner\n"
	);
}

[[gnu::noinline, gnu::used]] void after_inner(void) {
	char volatile space[256];
	space[0] = 1;
	if (space[0]) {
		observe("after inner");
	}
}

[[gnu::noinline, gnu::used]] void calls_inner(void) {
	inner(comes_back);
	observe("inner");
}

[[gnu::naked, gnu::used]] void cycle_first(void) {
	__asm__("nop\n nop");
}

[[gnu::noinline, gnu::used]] void cycle_second(void) {
	char volatile space[256];
	space[0] = 1;
	cycle_first();
	if (space[0]) {
		observe("cycle");
	}
}

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	return argc;
}
