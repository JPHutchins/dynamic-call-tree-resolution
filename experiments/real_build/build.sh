#!/usr/bin/env bash
# Copyright (c) 2026 JP Hutchins
# SPDX-License-Identifier: MIT
#
# build.sh NAME BOARD CFLAGS LDFLAGS [CMAKE_ARG...]
#
# Builds CANnectivity in the west workspace $REAL_BUILD_WORKSPACE into $REAL_BUILD_OUTPUT/NAME.
# Run from the repository's root, in `nix develop .#testbeds`.
set -euo pipefail

name=$1 board=$2 cflags=$3 ldflags=$4
shift 4
repository=$PWD
directory=$REAL_BUILD_OUTPUT/$name

cd "$REAL_BUILD_WORKSPACE"
ZEPHYR_TOOLCHAIN_VARIANT=zephyr uv run --project "$repository" --group build west build -p always \
	-b "$board" -d "$directory" cannectivity/app -o=-j6 -- \
	"-DEXTRA_CFLAGS=$cflags" "-DEXTRA_LDFLAGS=$ldflags" "$@" > "$directory.log" 2>&1

sed -n '/Linking C executable zephyr\/zephyr.elf$/,$p' "$directory.log" \
	| sed -n 's|^.*/ld\.bfd: \(removing unused section .*\)$|\1|p' > "$directory/zephyr/gc-sections.txt"
