#include <stdint.h>

#include "harness.h"

#ifndef FIRST
#	define FIRST "nop\n nop"
#endif

struct _static_thread_data {
	void (* init_entry)(void *, void *, void *);
	void * init_p1;
	void * init_p2;
	void * init_p3;
};

static uintptr_t volatile entered_at;

void second(void);

/* GCC records 0 bytes for `first`, whose code runs on into `second`. */
#ifdef INLINED
[[noreturn, gnu::always_inline]] static inline void never_comes_back(void) {
	__asm__ volatile (INLINED);
	__builtin_unreachable();
}

[[gnu::noipa]] void first(void) {
	never_comes_back();
}
#else
[[gnu::naked, gnu::noinline]] void first(void) {
	__asm__(FIRST);
}
#endif

[[gnu::noinline]] void second(void) {
	char volatile space[256];
	space[0] = 1;
	if (entered_at - (uintptr_t) space >= sizeof(space)) {
		observe("256 bytes deeper");
	}
}

[[gnu::naked, gnu::used]] void returns(void) {
	__asm__("bx lr");
}

[[noreturn, gnu::used]] void stops(void) {
	for (;;) {}
}

/* Code without a symbol type or size, 256 bytes deep. */
__asm__(
	".text\n"
	".thumb\n"
	".balign 4\n"
	"stray:\n"
	"	sub sp, #256\n"
	"	add sp, #256\n"
	"	bx lr\n"
);

[[gnu::noinline]] void worker(
	[[maybe_unused]] void * const p1,
	[[maybe_unused]] void * const p2,
	[[maybe_unused]] void * const p3
) {
	entered_at = (uintptr_t) __builtin_frame_address(0);
	first();
	entered_at = 0;
}

struct _static_thread_data const volatile _k_thread_data_tid = {.init_entry = worker};

[[gnu::noinline]] void z_thread_entry(
	void ( * const entry)(void *, void *, void *),
	void * const p1,
	void * const p2,
	void * const p3
) {
	entry(p1, p2, p3);
}

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	z_thread_entry(
		_k_thread_data_tid.init_entry,
		_k_thread_data_tid.init_p1,
		_k_thread_data_tid.init_p2,
		_k_thread_data_tid.init_p3
	);
	return 0;
}
