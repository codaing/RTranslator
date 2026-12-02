#!/usr/bin/env python3
"""Build an arm64 native AppKit .app with the standalone ORT Python engine."""
import os
import argparse
import plistlib
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
DIST=ROOT/"dist"
APP=DIST/"SeamlessMacBenchmark.app"
def call(*args):subprocess.run([str(x) for x in args],check=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--mlx",action="store_true");args=parser.parse_args()
    app=DIST/("SeamlessMacMLXBenchmark.app" if args.mlx else "SeamlessMacBenchmark.app")
    if sys.platform!="darwin" or os.uname().machine!="arm64":
        raise RuntimeError("Run on macOS ARM64")
    if DIST.exists():shutil.rmtree(DIST)
    DIST.mkdir()
    extra=["--collect-all","onnxruntime_ep_mlx","--copy-metadata","onnxruntime-ep-mlx","--collect-all","onnx"] if args.mlx else []
    call(sys.executable,"-m","PyInstaller","--noconfirm","--clean","--onedir",
         "--name","seamless-benchmark","--target-architecture","arm64",
         "--collect-all","onnxruntime",*extra,"--distpath",DIST/"python",
         "--workpath",DIST/"work","--specpath",DIST,ROOT/"benchmark.py")
    macos=app/"Contents/MacOS";resources=app/"Contents/Resources"
    macos.mkdir(parents=True);resources.mkdir()
    info=plistlib.loads((ROOT/"Info.plist").read_bytes())
    if args.mlx:
        info.update(CFBundleIdentifier="nie.translator.seamless.macbenchmark.mlx",
                    CFBundleName="Seamless Mac MLX Benchmark",
                    CFBundleDisplayName="Seamless Mac MLX Benchmark",
                    LSMinimumSystemVersion="14.0",SeamlessMLXEnabled=True,
                    CFBundleShortVersionString="0.2.0",CFBundleVersion="2")
    (app/"Contents/Info.plist").write_bytes(plistlib.dumps(info))
    shutil.move(str(DIST/"python/seamless-benchmark"),str(resources/"engine"))
    call("xcrun","swiftc","-swift-version","5","-target",("arm64-apple-macos14.0" if args.mlx else "arm64-apple-macos13.0"),
         "-O",ROOT/"main.swift","-framework","AppKit","-o",macos/"SeamlessMacBenchmark")
    call("codesign","--force","--deep","--sign","-",app)
    call("codesign","--verify","--deep","--strict",app)
    call(resources/"engine/seamless-benchmark","--self-test")
    if args.mlx:call(resources/"engine/seamless-benchmark","--mlx-self-test","--output",DIST/"mlx-preflight")
    call("ditto","-c","-k","--sequesterRsrc","--keepParent",app,DIST/("SeamlessMacMLXBenchmark-arm64.zip" if args.mlx else "SeamlessMacBenchmark-arm64.zip"))
if __name__=="__main__":main()
