#include "harness.h"

void falls_into_push(void);
void falls_after_call(void);
void falls_when_not_taken(void);
void pushes_then_falls(void);
void falls_into_padding(void);
void ends_in_noreturn(void);
void ends_in_trap(void);
void ends_in_a_call_that_traps(void);
void branches_into_middle(void);
void falls_only_from_its_middle(void);
void ends_at_its_literal(void);
void returns_ahead_of_its_literal(void);
void ends_at_an_unloaded_word(void);
void ends_hand_encoded(void);

/* Each function that falls is followed by `pushes`, which takes the stack 20 bytes deeper. */
#define PUSHES(name) \
	".thumb_func\n" \
	".type " name ", %function\n" name ":\n" \
	"	push {r4, r5, r6, r7, lr}\n" \
	"	pop {r4, r5, r6, r7, pc}\n" \
	".size " name ", .-" name "\n"

#define FUNCTION(name) \
	".global " name "\n" \
	".thumb_func\n" \
	".type " name ", %function\n" name ":\n"

__asm__(
	".syntax unified\n"
	".thumb\n"
	".text\n"
	FUNCTION("falls_into_push")
	"	movs r0, #0\n"
	PUSHES("pushes_a")
	FUNCTION("falls_after_call")
	"	push {r3, lr}\n"
	"	bl pushes_a\n"
	PUSHES("pushes_b")
	FUNCTION("falls_when_not_taken")
	"	cmp r0, #0\n"
	"	beq pushes_a\n"
	PUSHES("pushes_c")
	FUNCTION("pushes_then_falls")
	"	push {r0, r1, r2, r3}\n"
	PUSHES("pushes_d")
	FUNCTION("falls_into_padding")
	"	movs r0, #0\n"
	".size falls_into_padding, .-falls_into_padding\n"
	"	nop\n"
	PUSHES("pushes_e")
	FUNCTION("stops")
	"	b stops\n"
	".size stops, .-stops\n"
	FUNCTION("ends_in_noreturn")
	"	push {r3, lr}\n"
	"	bl stops\n"
	PUSHES("pushes_f")
	FUNCTION("ends_in_trap")
	"	udf #254\n"
	PUSHES("pushes_g")
	FUNCTION("ends_in_a_call_that_traps")
	"	push {r3, lr}\n"
	"	bl ends_in_trap\n"
	PUSHES("pushes_after_a_trap")
	FUNCTION("branches_into_middle")
	"	b pushes_g + 2\n"
	".size branches_into_middle, .-branches_into_middle\n"
	FUNCTION("branches_past_a_return")
	"	b falls_only_from_its_middle + 2\n"
	".size branches_past_a_return, .-branches_past_a_return\n"
	FUNCTION("falls_only_from_its_middle")
	"	bx lr\n"
	"	movs r0, #0\n"
	PUSHES("pushes_h")
	".balign 4\n"
	FUNCTION("ends_at_its_literal")
	"	push {r3, lr}\n"
	"	ldr r0, 1f\n"
	"	bl pushes_a\n"
	"1:	.word 0x12345678\n"
	".size ends_at_its_literal, .-ends_at_its_literal\n"
	PUSHES("pushes_i")
	".balign 4\n"
	FUNCTION("returns_ahead_of_its_literal")
	"	push {r3, lr}\n"
	"	ldr r0, 1f\n"
	"	bl pushes_a\n"
	"	pop {r3, pc}\n"
	".balign 4\n"
	"1:	.word 0x12345678\n"
	".size returns_ahead_of_its_literal, .-returns_ahead_of_its_literal\n"
	PUSHES("pushes_after_a_literal")
	".balign 4\n"
	FUNCTION("ends_at_an_unloaded_word")
	"	push {r3, lr}\n"
	"	ldr r0, 1f\n"
	"	bl pushes_a\n"
	"	.word 0x12345678\n"
	"1:	.word 0x12345678\n"
	".size ends_at_an_unloaded_word, .-ends_at_an_unloaded_word\n"
	PUSHES("pushes_j")
	FUNCTION("ends_hand_encoded")
	"	nop\n"
	"	.short 0xbf00\n"
	".size ends_hand_encoded, .-ends_hand_encoded\n"
	PUSHES("pushes_k")
);

int main(int argc, [[maybe_unused]] char * argv[argc + 1]) {
	falls_into_push();
	falls_after_call();
	falls_when_not_taken();
	pushes_then_falls();
	falls_into_padding();
	ends_in_noreturn();
	ends_in_trap();
	ends_in_a_call_that_traps();
	branches_into_middle();
	falls_only_from_its_middle();
	ends_at_its_literal();
	returns_ahead_of_its_literal();
	ends_at_an_unloaded_word();
	ends_hand_encoded();
	return 0;
}
