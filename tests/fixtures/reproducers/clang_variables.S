	.syntax unified
	.thumb

	.text
	.global main
	.type main, %function
	.thumb_func
main:
	bx lr
main_end:
	.size main, . - main

	.type opened, %function
	.thumb_func
opened:
	bx lr
	.size opened, . - opened

	.type closed, %function
	.thumb_func
closed:
	bx lr
	.size closed, . - closed

	.data
	.balign 4
	.global table
	.type table, %object
table:
	.4byte opened, closed
	.global _ZN1A8handlersB2v2E
	.type _ZN1A8handlersB2v2E, %object
_ZN1A8handlersB2v2E:
	.4byte closed, opened
	.type _ZZL3useILi7EEiiE5calls.0, %object
	.size _ZZL3useILi7EEiiE5calls.0, 8
_ZZL3useILi7EEiiE5calls.0:
	.4byte opened, opened
	.type first_half, %object
	.size first_half, 4
first_half:
	.type whole, %object
	.size whole, 8
whole:
	.4byte closed, opened
	.type entries, %object
	.size entries, 12
entries:
	.4byte opened, closed, opened
	.type pair, %object
pair:
	.4byte opened, closed

	.section .debug_abbrev, "", %progbits
abbreviations:
	.uleb128 1, 0x11
	.byte 1
	.uleb128 0x03, 0x08
	.uleb128 0, 0
	.uleb128 2, 0x24
	.byte 0
	.uleb128 0x03, 0x08
	.uleb128 0x0b, 0x0b
	.uleb128 0x3e, 0x0b
	.uleb128 0, 0
	.uleb128 3, 0x15
	.byte 0
	.uleb128 0x49, 0x13
	.uleb128 0, 0
	.uleb128 4, 0x0f
	.byte 0
	.uleb128 0x49, 0x13
	.uleb128 0, 0
	.uleb128 5, 0x01
	.byte 1
	.uleb128 0x49, 0x13
	.uleb128 0, 0
	.uleb128 6, 0x21
	.byte 0
	.uleb128 0x49, 0x13
	.uleb128 0x37, 0x0b
	.uleb128 0, 0
	.uleb128 14, 0x21
	.byte 0
	.uleb128 0x49, 0x13
	.uleb128 0, 0
	.uleb128 7, 0x13
	.byte 1
	.uleb128 0x03, 0x08
	.uleb128 0x0b, 0x0b
	.uleb128 0, 0
	.uleb128 8, 0x0d
	.byte 0
	.uleb128 0x03, 0x08
	.uleb128 0x49, 0x13
	.uleb128 0x38, 0x0b
	.uleb128 0, 0
	.uleb128 13, 0x0d
	.byte 0
	.uleb128 0x03, 0x08
	.uleb128 0x49, 0x13
	.uleb128 0x38, 0x18
	.uleb128 0, 0
	.uleb128 9, 0x34
	.byte 0
	.uleb128 0x03, 0x08
	.uleb128 0x49, 0x13
	.uleb128 0x02, 0x18
	.uleb128 0, 0
	.uleb128 10, 0x34
	.byte 0
	.uleb128 0x03, 0x08
	.uleb128 0x49, 0x13
	.uleb128 0x3c, 0x19
	.uleb128 0, 0
	.uleb128 11, 0x34
	.byte 0
	.uleb128 0x47, 0x13
	.uleb128 0x02, 0x18
	.uleb128 0x6e, 0x08
	.uleb128 0, 0
	.uleb128 12, 0x2e
	.byte 1
	.uleb128 0x03, 0x08
	.uleb128 0x11, 0x01
	.uleb128 0x12, 0x06
	.uleb128 0, 0
	.uleb128 0

	.section .debug_info, "", %progbits
unit:
	.4byte unit_end - unit_version
unit_version:
	.2byte 4
	.4byte abbreviations
	.byte 4
	.uleb128 1
	.asciz "clang_variables.S"
int_type:
	.uleb128 2
	.asciz "int"
	.byte 4
	.byte 5
function_type:
	.uleb128 3
	.4byte int_type - unit
pointer_type:
	.uleb128 4
	.4byte function_type - unit
pointer_array_type:
	.uleb128 5
	.4byte pointer_type - unit
	.uleb128 6
	.4byte int_type - unit
	.byte 2
	.byte 0
ops_type:
	.uleb128 7
	.asciz "ops"
	.byte 8
	.uleb128 8
	.asciz "runs"
	.4byte pointer_array_type - unit
	.byte 0
	.byte 0
endless_array_type:
	.uleb128 5
	.4byte pointer_type - unit
	.uleb128 14
	.4byte int_type - unit
	.byte 0
single_type:
	.uleb128 7
	.asciz "single"
	.byte 4
	.uleb128 8
	.asciz "run"
	.4byte pointer_type - unit
	.byte 0
	.byte 0
	.uleb128 9
	.asciz "endless"
	.4byte endless_array_type - unit
	.uleb128 5
	.byte 0x03
	.4byte whole
entry_type:
	.uleb128 7
	.asciz "entry"
	.byte 4
	.uleb128 8
	.asciz "run"
	.4byte pointer_type - unit
	.byte 0
	.byte 0
	.uleb128 7
	.asciz "entry"
	.byte 12
	.uleb128 8
	.asciz "run"
	.4byte pointer_type - unit
	.byte 0
	.uleb128 8
	.asciz "stop"
	.4byte pointer_type - unit
	.byte 8
	.byte 0
entry_array_type:
	.uleb128 5
	.4byte entry_type - unit
	.uleb128 14
	.4byte int_type - unit
	.byte 0
	.uleb128 9
	.asciz "entries"
	.4byte entry_array_type - unit
	.uleb128 5
	.byte 0x03
	.4byte entries
	.uleb128 9
	.asciz "pair"
	.4byte single_type - unit
	.uleb128 5
	.byte 0x03
	.4byte pair
	.uleb128 9
	.asciz "pair_of_pointers"
	.4byte pointer_array_type - unit
	.uleb128 5
	.byte 0x03
	.4byte pair
	.uleb128 9
	.asciz "table"
	.4byte pointer_array_type - unit
	.uleb128 5
	.byte 0x03
	.4byte table
unplaced_type:
	.uleb128 7
	.asciz "unplaced"
	.byte 8
	.uleb128 13
	.asciz "run"
	.4byte pointer_type - unit
	.uleb128 2
	.byte 0x34, 0x22
	.byte 0
	.uleb128 9
	.asciz "view"
	.4byte unplaced_type - unit
	.uleb128 5
	.byte 0x03
	.4byte table
	.uleb128 7
	.asciz "A"
	.byte 1
handlers_declaration:
	.uleb128 10
	.asciz "handlers"
	.4byte ops_type - unit
	.byte 0
	.uleb128 11
	.4byte handlers_declaration - unit
	.uleb128 5
	.byte 0x03
	.4byte _ZN1A8handlersB2v2E
	.asciz "_ZN1A8handlersB2v2E"
	.uleb128 12
	.asciz "use"
	.4byte main
	.4byte main_end - main
	.uleb128 9
	.asciz "calls"
	.4byte ops_type - unit
	.uleb128 5
	.byte 0x03
	.4byte _ZZL3useILi7EEiiE5calls.0
	.byte 0
	.byte 0
unit_end:
