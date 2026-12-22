#include "harness.h"

struct device {
	int id;
	int ( * init)(int);
	int ( * stop)(int);
};

struct k_spinlock {};

[[gnu::noinline]] int clock_init(int const value) {
	observe("clock_init");
	return value;
}

[[gnu::noinline]] int clock_stop(int const value) {
	observe("clock_stop");
	return value + 1;
}

struct device dropped[4] = {{.init = clock_stop}};
struct device clock_device = {.id = 7, .init = clock_init, .stop = clock_stop};

__asm__ (
	".pushsection .rodata.table, \"a\"\n"
	"	.balign 4\n"
	"	.global table\n"
	"	.type table, %object\n"
	"	.size table, 8\n"
	"table:\n"
	"	.4byte 1, 2\n"
	"	.popsection\n"
);
extern int const table[2];
[[gnu::section(".rodata.empty")]] struct k_spinlock const volatile empty [[gnu::aligned(4)]] = {};

[[gnu::noinline]] int scaled(int const factor) {
	int const product = clock_device.id * factor;
	[[maybe_unused]] int const local_id = clock_device.id;
	return product;
}

[[gnu::noinline]] int stops(int const factor) {
	int const product = (int) clock_device.stop * factor;
	[[maybe_unused]] int const local_stop = (int) clock_device.stop;
	return product;
}

[[gnu::noinline]] int counted(int const step) {
	static int calls = 5;
	calls += step;
	return calls;
}

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	(void) empty;
	clock_device.id = argc;
	return clock_device.init(argc) + scaled(argc) + stops(argc) + counted(argc) + table[argc & 1];
}
