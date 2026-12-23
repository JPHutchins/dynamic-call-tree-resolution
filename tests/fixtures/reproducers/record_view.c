struct words {
	unsigned low;
	int ( * run)(int);
	int ( * stop[4])(int);
};

struct words view __asm__ ("_k_thread_data_tid");
