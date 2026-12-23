// Copyright (c) 2026 JP Hutchins
// SPDX-License-Identifier: MIT

struct ops {
	void (*run)(void);
};
void sink(struct ops *) __asm__("sink_symbol");
void taken(int volatile *);
extern void one(void) __asm__("two");
void two(void) __asm__("one");
static void three(void) __asm__("three_symbol");
static void three(void) {
	__asm__ volatile ("nop");
}
void two(void) {
	__asm__ volatile ("nop");
}
extern void ( * volatile outer)(void) __asm__("outer_symbol");
static int volatile plain __asm__("plain_symbol");
void install(struct ops * first, struct ops * second, struct ops * third) __asm__("install_symbol");
void install(struct ops * first, struct ops * second, struct ops * third) {
	static int volatile kept __asm__("kept_symbol");
	first->run = one;
	second->run = two;
	third->run = three;
	outer = three;
	plain = 1;
	kept = 2;
	taken(&plain);
	taken(&kept);
	sink(first);
}
void call(void);
void call(void) {
	outer();
}
