#!/bin/bash
set -e
set -o pipefail

make -B debug   # -B: rebuild even if a non-debug ./main exists
./main 1000000 4 6 #|& tee out_device.txt

