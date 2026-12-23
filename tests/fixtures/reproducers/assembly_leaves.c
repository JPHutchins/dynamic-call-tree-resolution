#include "harness.h"

void small(void) {
	observe("small");
}

void deep(void) {
	observe("deep");
}

[[gnu::noipa]] void run(void ( * const fp)(void)) {
	fp();
}

#ifdef __thumb__
#	define THUMB "\t.thumb_func\n"
#else
#	define THUMB
#endif

__asm__(
	"\t.text\n"
	"\t.global second\n"
	"\t.global first\n"
	THUMB
	"\t.type first, %function\n"
	"first:\n"
	"\tmovw r0, #:lower16:deep\n"
	"\tmovt r0, #:upper16:deep\n"
#ifdef MIDDLE
	"\tb .Lmiddle\n"
#endif
	THUMB
	"\t.type second, %function\n"
	"second:\n"
	"\tnop\n"
	".Lmiddle:\n"
	"\tpush {r4, r5, r6, lr}\n"
	"\tbl run\n"
	"\tpop {r4, r5, r6, pc}\n"
);

void first(void);
void second(void ( *)(void));

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	observe("@run");
	second(small);
	first();
	return 0;
}
