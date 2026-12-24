struct small {
	int ( * open)(int);
};

struct small first;

int opens(int value);

int opens(int const value) {
	return first.open(value);
}
