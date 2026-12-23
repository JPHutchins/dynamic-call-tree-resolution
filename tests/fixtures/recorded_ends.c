#include "harness.h"

struct ops {
	__attribute__((noreturn)) void (* stop)(void);
};

[[noreturn, gnu::noinline]] void stop(void) {
	for (;;) {}
}

[[gnu::noinline]] void fail(struct ops const volatile * const ops) {
	ops->stop();
}

[[gnu::noinline]] void after_fail(void) {
	char volatile space[256];
	space[0] = 1;
	if (space[0]) {
		observe("after fail");
	}
}

void handler(void) __asm__("handler.lto_priv.0");

[[gnu::naked, gnu::used]] void handler(void) {
	__asm__("nop\n nop");
}

[[gnu::noinline, gnu::used]] void after_handler(void) {
	char volatile space[256];
	space[0] = 1;
	if (space[0]) {
		observe("after handler");
	}
}

struct ops const volatile ops = {.stop = stop};

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	if (argc > 100) {
		after_fail();
	}
	fail(&ops);
	return 0;
}
