struct handler {
	int kind;
	int ( * stop)(int);
	int ( * * table)(int);
};

struct handler hook;

int stops(int value);

int stops(int const value) {
	return hook.stop ? hook.stop(value) : hook.kind;
}
