#include "harness.h"

[[gnu::noinline]] int opened(int const value) {
	observe("opened");
	return value;
}

[[gnu::noinline]] int call(int ( * const function)(int), int const value) {
	static int ( * hook)(int) __asm__ ("the_hook");
	if (function) {
		hook = function;
	}
	return hook ? hook(value) : 0;
}

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	return call(argc & 1 ? opened : nullptr, argc);
}
