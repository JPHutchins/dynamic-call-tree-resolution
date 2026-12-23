#include "harness.h"

struct handler {
	int ( * run)(int);
	int kind;
};

struct handler hook;

int stops(int value);

[[gnu::noinline]] int opened(int const value) {
	observe("opened");
	return value;
}

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	hook.run = opened;
	return stops(argc) + hook.kind;
}
