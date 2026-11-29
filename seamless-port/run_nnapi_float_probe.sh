#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
adb get-state
adb shell getprop ro.product.model
adb shell getprop ro.build.version.release
adb shell getprop ro.build.fingerprint
adb push nnapi_float_probe /data/local/tmp/nnapi_float_probe
adb shell chmod 755 /data/local/tmp/nnapi_float_probe
adb shell /data/local/tmp/nnapi_float_probe 2>&1 | tee NNAPI-FLOAT-PROBE.txt
