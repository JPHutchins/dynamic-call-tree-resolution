#include "harness.h"

int dropped[4] = {7};

int main([[maybe_unused]] int argc, [[maybe_unused]] char * argv[argc + 1]) {
	observe("main");
	return 0;
}
