#include "harness.h"

[[gnu::noinline]] void one(void) {
	observe("one");
}

[[gnu::noinline]] void two(void) {
	observe("two");
}

void ( * volatile cell)(void) = one;

void ( * const table[])(void) = {one, two};

[[noreturn, gnu::used]] void forever(void) {
	for (;;) {}
}

void jumps(int taken);

__asm__(
	".text\n"
	".syntax unified\n"
	".thumb\n"
	".macro fn name\n"
	".globl \\name\n"
	".type \\name, %function\n"
	".thumb_func\n"
	"\\name:\n"
	".endm\n"
	"fn jumps\n" JUMPS "\n"
	".size jumps, .-jumps\n"
	".pool\n"
	"fn callee\n" CALLEE "\n"
	".size callee, .-callee\n"
	".pool\n"
	"fn other\n" OTHER "\n"
	".size other, .-other\n"
	".pool\n"
	"fn past_the_end\n"
	"	bx lr\n"
	".size past_the_end, .-past_the_end\n"
);

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	jumps(1);
	return 0;
}
