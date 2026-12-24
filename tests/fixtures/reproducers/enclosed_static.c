#include "harness.h"

[[gnu::noinline]] int opened(int const value) {
	observe("opened");
	return value;
}

__asm__ (
	"	.pushsection .data.block\n"
	"	.type block, %object\n"
	"	.size block, 8\n"
	"block:\n"
	"	.4byte 1\n"
	"	.popsection\n"
);

[[gnu::noinline]] int call(int ( * const function)(int), int const value) {
	[[gnu::section(".data.block")]] static int ( * hook)(int) __asm__ (".Lhook") = opened;
	if (function) {
		hook = function;
	}
	return hook(value);
}

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	return call(argc & 1 ? opened : nullptr, argc);
}
