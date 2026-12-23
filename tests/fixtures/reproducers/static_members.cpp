struct ops {
	int (*open)(int);
};

static int first(int value) {
	return value + 1;
}

static int second(int value) {
	return value + 2;
}

struct A {
	static ops table;
};

struct B {
	static ops table;
};

ops A::table = {first};
ops B::table = {second};

extern "C" {
[[gnu::used, gnu::section(".data.aligned")]] ops neighbour = {first};
[[gnu::used, gnu::section(".data.aligne")]] int (*none[0])(int) = {};
}

extern "C" int main(int argc, char **) {
	return A::table.open(argc) + B::table.open(argc) + neighbour.open(argc);
}
