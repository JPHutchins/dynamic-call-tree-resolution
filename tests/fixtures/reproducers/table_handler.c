struct handler {
	int ( * * table)(int);
	int ( * stop)(int);
};

struct handler other;

int through_table(int value);

int through_table(int const value) {
	return other.table ? other.table[0](value) : value;
}
