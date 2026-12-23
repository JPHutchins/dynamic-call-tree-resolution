#include "harness.h"

struct _static_thread_data {
	void (* init_entry)(void *, void *, void *);
	void * init_p1;
	void * init_p2;
	void * init_p3;
};

void falls(void (*)(void));

/* `falls` runs into `calls`, which takes the stack 256 bytes deeper and calls through r0. */
__asm__(
	".syntax unified\n"
	".thumb\n"
	".text\n"
	".global falls\n"
	".thumb_func\n"
	".type falls, %function\n"
	"falls:\n"
	"	nop\n"
	".size falls, .-falls\n"
	".thumb_func\n"
	".type calls, %function\n"
	"calls:\n"
	"	push {r3, lr}\n"
	"	sub sp, #248\n"
	"	blx r0\n"
	"	add sp, #248\n"
	"	pop {r3, pc}\n"
	".size calls, .-calls\n"
);

[[gnu::noinline]] void leaf(void) {}

[[gnu::noinline]] void worker(
	[[maybe_unused]] void * const p1,
	[[maybe_unused]] void * const p2,
	[[maybe_unused]] void * const p3
) {
	falls(leaf);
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
