#include "harness.h"

struct device {
	int id;
	int ( * init)(int);
	int ( * stop)(int);
};

struct driver {
	int ( * open)(int);
	int id;
};

struct k_spinlock {};

struct handlers {
	int count;
	int ( * entries[])(int);
};

[[gnu::noinline]] int clock_init(int const value) {
	observe("clock_init");
	return value;
}

[[gnu::noinline]] int clock_stop(int const value) {
	observe("clock_stop");
	return value + 1;
}

struct device dropped[4] = {{.init = clock_stop}};
extern struct driver declared_driver __asm__ ("unit.declared_driver");
struct driver declared_driver = {.open = clock_init, .id = 9};
struct device clock_device = {.id = 7, .init = clock_init, .stop = clock_stop};

__asm__ (
	".pushsection .rodata.table, \"a\"\n"
	"	.balign 4\n"
	"	.global table\n"
	"	.type table, %object\n"
	"	.size table, 8\n"
	"table:\n"
	"	.4byte clock_init, clock_stop\n"
	"	.popsection\n"
);
extern int ( * const table[2])(int);
static struct handlers const volatile labelled __asm__ ("other_name") = {
	.count = 2,
	.entries = {clock_init, clock_stop},
};
[[gnu::section(".rodata.tabl")]] struct k_spinlock const volatile empty [[gnu::aligned(4)]] = {};

static inline int driver_open(void) {
	return (int) declared_driver.open;
}

[[gnu::noinline]] int scaled(int const factor) {
	int const product = driver_open() * factor;
	[[maybe_unused]] int const local_open = driver_open();
	return product;
}

[[gnu::noinline]] int renamed(int const factor) {
	int const product = driver_open() * factor;
	[[maybe_unused]] int const declared_driver = driver_open();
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
	__asm__ volatile ("" : : "r"(&empty));
	clock_device.id = argc;
	declared_driver.id = argc;
	return (
		clock_device.init(argc) +
		scaled(argc) +
		stops(argc) +
		counted(argc) +
		renamed(argc) +
		labelled.entries[argc & 1](argc) +
		table[argc & 1](argc)
	);
}
