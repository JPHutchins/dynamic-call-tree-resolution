	.syntax unified
	.thumb

	.text
	.global main
	.type main, %function
	.thumb_func
main:
	bx lr
	.size main, . - main

	.data
	.balign 4
	.global first
	.type first, %object
	.size first, 4
first:
	.4byte 1
	.skip 0x90 - 4
	.global second
	.type second, %object
	.size second, 4
second:
	.4byte 2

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
	.uleb128 3, 0x34
	.byte 0
	.uleb128 0x03, 0x08
	.uleb128 0x49, 0x13
	.uleb128 0x02, 0x18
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
	.asciz "object_location.S"
int_type:
	.uleb128 2
	.asciz "int"
	.byte 4
	.byte 5
	.uleb128 3
	.asciz "first"
	.4byte int_type - unit
	.uleb128 first_location_end - first_location
first_location:
	.byte 0x03
	.4byte first
first_location_end:
	.uleb128 3
	.asciz "second"
	.4byte int_type - unit
	.uleb128 second_location_end - second_location
second_location:
	SECOND_LOCATION
second_location_end:
	.byte 0
unit_end:
