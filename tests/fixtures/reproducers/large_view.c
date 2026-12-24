#include "harness.h"

struct large {
	int ( * open)(int);
	int ( * close)(int);
};

[[gnu::noinline]] int opened(int const value) {
	observe("opened");
	return value;
}

[[gnu::noinline]] int closed(int const value) {
	observe("closed");
	return value + 1;
}

struct large view __asm__ ("first") = {.open = opened, .close = closed};

int opens(int value);

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	return opens(argc) + view.close(argc);
}
