#include "harness.h"

struct ops {
	int ( * open)(int);
	int ( * close)(int);
};

[[gnu::noinline]] int opened(int const value) {
	observe("opened");
	return value;
}

struct ops table = {.open = opened, .close = opened};

__asm__ (
	"	.type block, %object\n"
	"	.set block, table - 4\n"
	"	.size block, 12\n"
);

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	extern struct ops table;
	return table.open(argc) + table.close(argc);
}
