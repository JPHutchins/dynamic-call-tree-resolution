struct handler {
	int ( * run)(int);
};

struct handler view __asm__ ("private_handler");
unsigned class_member;
unsigned base_member;
unsigned virtual_base;
unsigned member_function;
unsigned function_reference;
unsigned pointer_reference;
unsigned pointer_to_pointer;
unsigned flexible_array;
unsigned pointer_array;
unsigned unknown_size;
unsigned plain_class;
unsigned plain_reference;
unsigned plain_pointer;
unsigned plain_array;
