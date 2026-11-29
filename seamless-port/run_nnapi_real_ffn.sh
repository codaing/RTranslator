#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
adb get-state
adb shell getprop ro.product.model
adb shell mkdir -p /data/local/tmp/seamless-real-ffn
adb push nnapi_real_ffn ffn.weights.bin ffn-m1.cases.bin ffn-m32.cases.bin /data/local/tmp/seamless-real-ffn/
adb shell chmod 755 /data/local/tmp/seamless-real-ffn/nnapi_real_ffn
adb shell /data/local/tmp/seamless-real-ffn/nnapi_real_ffn /data/local/tmp/seamless-real-ffn 2>&1 | tee NNAPI-REAL-FFN.txt
