#include "harness.h"

struct handler {
	int ( * run)(int);
};

struct handler hooks[1];

int through_table(int value);

[[gnu::noinline]] int opened(int const value) {
	observe("opened");
	return value;
}

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	hooks[0].run = opened;
	return hooks[0].run(argc) + through_table(argc);
}
