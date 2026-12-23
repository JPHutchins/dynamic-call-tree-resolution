#include "harness.h"

[[gnu::noinline, gnu::used]] static int opened(int const value) {
	observe("opened");
	return value;
}

[[gnu::noinline, gnu::used]] static int closed(int const value) {
	observe("closed");
	return value + 1;
}

[[gnu::section(".data.hooks")]] int ( * first)(int) = opened;

__asm__ (
	"	.pushsection .data.hooks\n"
	"	.4byte closed, closed\n"
	"	.global whole\n"
	"	.type whole, %object\n"
	"	.set whole, first\n"
	"	.size whole, 12\n"
	"	.popsection\n"
);
extern int ( * whole[3])(int);

[[gnu::section(".data.others")]] static int ( * second)(int) __asm__ ("the_second") = opened;

__asm__ (
	"	.pushsection .data.others\n"
	"	.4byte closed, closed\n"
	"	.global others\n"
	"	.type others, %object\n"
	"	.set others, the_second\n"
	"	.size others, 12\n"
	"	.popsection\n"
);
extern int ( * others[3])(int);

struct counts {
	int length;
	int values[];
};

struct counts counts = {.length = 2, .values = {1, 2}};

[[gnu::noinline]] void close_second(int const value) {
	if (value == 7) {
		second = closed;
	}
}

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	close_second(argc);
	return (
		whole[argc % 3u](argc) +
		first(argc) +
		others[argc % 3u](argc) +
		second(argc) +
		counts.values[argc % 2u]
	);
}
