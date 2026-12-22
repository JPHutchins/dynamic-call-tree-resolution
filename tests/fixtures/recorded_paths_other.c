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
#elif defined(WEAK_DEFINITION)
[[gnu::weak]] void rom_reset(void) {
	observe("reset");
}
#elif defined(ALIAS)
void rom_alias(void);

[[gnu::used]] void calls_alias(void) {
	rom_alias();
	observe("alias");
}
#elif defined(LOCAL_LABEL)
__asm__(".set rom_reset, 0x30201");
#endif
