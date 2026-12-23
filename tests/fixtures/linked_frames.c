#include <stdint.h>

#include "harness.h"

static uintptr_t volatile entered_at;
static unsigned volatile sink;

[[gnu::noipa]] void shallow(void) {
	sink = 1;
}

[[gnu::noipa]] void deep(void) {
	char volatile space[256];
	space[0] = 1;
	if (entered_at - (uintptr_t) space >= sizeof(space)) {
		observe("256 bytes deeper");
	}
}

[[noreturn, gnu::used]] void forever(void) {
	for (;;) {}
}

#ifdef CALLEE
static void ( * volatile held)(void) = deep;

[[gnu::naked, gnu::noinline]] void callee([[maybe_unused]] int const taken) {
	__asm__(CALLEE);
}
#else
#	define TIMES_4(statement) statement statement statement statement
#	define TIMES_256(statement) TIMES_4(TIMES_4(TIMES_4(TIMES_4(statement))))

static void ( * volatile held)(void) = shallow;

/* Far enough apart that GCC needs a `bl` to get from the one end to the other on Armv6-M. */
[[gnu::noipa]] void callee(int const taken) {
	void (* call)(void) = shallow;
	if (taken) {
		call = deep;
		goto out;
	}
	TIMES_256(sink = sink * 1001 + 3;)
out:
	call();
	sink = 3;
}
#endif

[[gnu::noipa]] void caller(int const taken) {
	callee(taken);
	held();
	sink = 2;
}

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	entered_at = (uintptr_t) __builtin_frame_address(0);
	caller(1);
	return 0;
}
