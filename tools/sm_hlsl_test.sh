#!/bin/sh
# Run the numeric checks of the HLSL translator on WARP
# (tests/gfx/sm_hlsl_exec.c), then translate every shader in a folder and
# compile each result with D3DCompile (tests/gfx/sm_hlsl_test.c), checking
# the constant buffer layout and the vertex-to-pixel linkage. Windows only.
# Prints the failures and the counts; the HLSL of each failure goes to the
# output folder. Options after the folders go to sm_hlsl_test.
#   usage: tools/sm_hlsl_test.sh <shader folder> <output folder> [--opts]
#          [--jobs n] [--save] [--warnings] [--cost]
cd "$(dirname "$0")/.." || exit 1
DIR=${1:?shader folder}
OUT=${2:?output folder}
shift 2
mkdir -p build "$OUT" || exit 1
rm -f "$OUT"/*.hlsl
CC=${CC:-clang}
INC="-I runtime/portable -I runtime/portable/gfx"
$CC -O1 -Wall $INC runtime/portable/gfx/sm_hlsl.c tests/gfx/sm_hlsl_exec.c \
	-ld3d11 -ld3dcompiler_47 -o build/sm_hlsl_exec.exe || exit 1
$CC -O1 -Wall $INC runtime/portable/gfx/sm_hlsl.c tests/gfx/sm_hlsl_test.c \
	-ld3dcompiler_47 -o build/sm_hlsl_test.exe || exit 1
build/sm_hlsl_exec.exe || exit 1
build/sm_hlsl_test.exe "$DIR" "$OUT" "$@"
