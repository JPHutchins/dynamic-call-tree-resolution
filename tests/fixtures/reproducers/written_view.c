#include "harness.h"

struct ops {
	int ( * open)(int);
	int ( * close)(int);
};

int through_other_type(int value);

[[gnu::noinline]] int opened(int const value) {
	observe("opened");
	return value;
}

[[gnu::noinline]] int closed(int const value) {
	observe("closed");
	return value + 1;
}

[[gnu::noinline]] int reopened(int const value) {
	observe("reopened");
	return value + 2;
}

struct ops first = {.open = opened, .close = closed};

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	if (argc == 7) {
		first.open = reopened;
	}
	return first.open(argc) + through_other_type(argc);
}
