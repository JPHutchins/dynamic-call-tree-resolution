#include "harness.h"

#if defined(PLAIN_DECLARATION)
void rom_reset(void);

[[gnu::used]] void calls_reset(void) {
	rom_reset();
	observe("reset came back");
}
#elif defined(STATIC_FUNCTION)
[[noreturn, gnu::noinline, gnu::used]] static void rom_reset(void) {
	for (;;) {}
}
#elif defined(LOCAL_LABEL)
__asm__(".set rom_reset, 0x30201");
#endif
