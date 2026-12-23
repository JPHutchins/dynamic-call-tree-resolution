#include "harness.h"

struct swapped {
	int ( * run)(int);
	int kind;
	int ( * stop)(int);
};

[[gnu::noinline]] int opened(int const value) {
	observe("opened");
	return value;
}

[[gnu::noinline]] int closed(int const value) {
	observe("closed");
	return value + 1;
}

int ( * view)(int) __asm__ ("hook") = opened;
struct swapped other __asm__ ("entry") = {.run = closed, .kind = 3, .stop = opened};

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	return view(argc) + other.run(argc) + other.stop(argc);
}
