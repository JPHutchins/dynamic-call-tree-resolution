using Function = int (int);

extern "C" int opened(int value) {
	return value;
}

class Private {
	Function * run;

public:
	constexpr explicit Private(Function * const function) : run{function} {}
};

struct Handler {
	Function * run;
};

struct Derived : Handler {};

struct Virtual : virtual Handler {};

struct Methods {
	int value;
	int method(int other);
};

struct Flexible {
	int count;
	Function * entries[];
};

class Plain {
	int value;
	static Plain shared;

public:
	constexpr explicit Plain(int const initial) : value{initial} {}
};

int number = 4;
Function * pointer = opened;

Private class_member{opened};
Private private_handler{opened};
Derived base_member{{opened}};
Virtual virtual_base;
int (Methods::*member_function)(int) = nullptr;
Function & function_reference = opened;
Function *& pointer_reference = pointer;
Function ** pointer_to_pointer = &pointer;
Flexible flexible_array = {1, {opened}};
Function * pointer_array[2] = {opened, opened};
int Methods::*unknown_size = &Methods::value;
Plain plain_class{3};
int & plain_reference = number;
int * plain_pointer = &number;
int plain_array[3] = {1, 2, 3};

extern "C" int main(int argc, char **) {
	return pointer(argc);
}
