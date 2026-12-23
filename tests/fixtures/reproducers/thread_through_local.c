#include "harness.h"

struct _static_thread_data {
	void ( * init_entry)(void *, void *, void *);
	void * init_p1;
	void * init_p2;
	void * init_p3;
};

[[gnu::noinline]] void worker(
	[[maybe_unused]] void * const p1,
	[[maybe_unused]] void * const p2,
	[[maybe_unused]] void * const p3
) {
	char volatile space[256];
	space[0] = 1;
	if (space[0]) {
		observe("worker");
	}
}

#ifdef DECLARED
extern struct _static_thread_data const volatile _k_thread_data_tid;
#endif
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
#ifdef THROUGH_LOCAL
	struct _static_thread_data const volatile * const tid = &_k_thread_data_tid;
	z_thread_entry(tid->init_entry, tid->init_p1, tid->init_p2, tid->init_p3);
#else
	z_thread_entry(
		_k_thread_data_tid.init_entry,
		_k_thread_data_tid.init_p1,
		_k_thread_data_tid.init_p2,
		_k_thread_data_tid.init_p3
	);
#endif
	return 0;
}
