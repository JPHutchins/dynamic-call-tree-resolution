struct words {
	int low;
	int high;
};

struct words first;

int ( * hook)(long);
int ( * hooks[4])(int);
int shared;
unsigned number;
unsigned stored;
struct {
	int ( * open)(int);
	int id;
} nameless;

int through_other_type(int value);

int through_other_type(int const value) {
	return (
		first.high +
		shared +
		(int) number +
		(int) stored +
		nameless.id +
		hook(value) +
		hooks[3](value)
	);
}
