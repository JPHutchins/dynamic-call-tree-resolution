struct k_spinlock {};

[[gnu::section(".rodata._empty")]] struct k_spinlock const volatile empty [[gnu::aligned(4)]] = {};
