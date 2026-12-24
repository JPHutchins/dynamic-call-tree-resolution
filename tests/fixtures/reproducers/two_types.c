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

struct ops first = {.open = opened, .close = CLOSE};

int shared;
int number;
int ( * stored)(int);
struct {
	int ( * open)(int);
	int id;
} nameless = {.open = opened, .id = 3};

int ( * hook)(int);
int ( * hooks[2])(int);

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	shared = argc;
	hook = opened;
	stored = closed;
	hooks[0] = closed;
	return first.open(argc) + number + nameless.id + stored(argc) + through_other_type(argc);
}
