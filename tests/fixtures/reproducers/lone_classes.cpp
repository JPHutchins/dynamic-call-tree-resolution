using Function = int (int);

extern "C" int opened(int value) {
	return value;
}

class Private {
	Function * run;

public:
	constexpr explicit Private(Function * const function) : run{function} {}
	int call(int const value) const {
		return run(value);
	}
};

struct Handler {
	Function * run;
};

struct Derived : Handler {
	int kind;
};

struct Holder {
	int kind;
	Private inner;
};

struct Methods {
	int call(int const value) {
		return value;
	}
};

int (Methods::*methods[2])(int){&Methods::call, &Methods::call};
Private hook{opened};
Private hooks[2]{Private{opened}, Private{opened}};
Derived derived{{opened}, 1};
Holder holder{1, Private{opened}};

extern "C" int main(int argc, char **) {
	Methods object;
	return (object.*methods[argc & 1])(argc) + hook.call(argc) + hooks[argc & 1].call(argc) + derived.run(argc) + holder.inner.call(argc);
}
