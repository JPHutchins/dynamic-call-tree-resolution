struct words {
	int low;
	int high;
};

struct words first;

int through_other_type(int value);

int through_other_type(int const value) {
	return first.high + value;
}
