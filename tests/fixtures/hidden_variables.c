// Copyright (c) 2026 JP Hutchins
// SPDX-License-Identifier: MIT

void three(void);
void keep(void const volatile *);
struct ops {
	void (*run)(void);
};
struct other {
	int run;
};
struct ops record;
int volatile count;
void ( * volatile hook)(void);
static inline void set(void) {
	record.run = three;
	count = 1;
	hook = three;
	keep(&count);
}
void install(void (*next)(void));
void install(void (*next)(void)) {
	struct other record = {3};
	int volatile count = 2;
	static void ( * volatile hook)(void);
	hook = next;
	keep(&record);
	keep(&count);
	keep(&hook);
	set();
}
