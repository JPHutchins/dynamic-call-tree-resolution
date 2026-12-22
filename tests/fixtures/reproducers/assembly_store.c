#include "harness.h"

void small(void) {
	observe("small");
}

void deep(void) {
	observe("deep");
}

void (*hook)(void) = small;

[[gnu::noipa]] void run(void) {
	hook();
}

__asm__(
	"\t.text\n"
	"\t.global install\n"
#ifdef __thumb__
	"\t.thumb_func\n"
#endif
	"\t.type install, %function\n"
	"install:\n"
	"\tmovw r0, #:lower16:deep\n"
	"\tmovt r0, #:upper16:deep\n"
	"\tmovw r1, #:lower16:hook\n"
	"\tmovt r1, #:upper16:hook\n"
	"\tstr r0, [r1]\n"
	"\tbx lr\n"
);

void install(void);

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	observe("@run");
	run();
	install();
	run();
	return 0;
}
