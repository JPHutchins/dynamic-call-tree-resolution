struct tagged {
	int kind;
	int ( * run)(int);
	int ( * stop)(int);
};

unsigned hook;
struct tagged entry;
