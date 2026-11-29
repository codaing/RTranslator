#!/usr/bin/env python3
"""Build an arm64 native AppKit .app with the standalone ORT Python engine."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
DIST=ROOT/"dist"
APP=DIST/"SeamlessMacBenchmark.app"
def call(*args):subprocess.run([str(x) for x in args],check=True)
def main():
    if sys.platform!="darwin" or os.uname().machine!="arm64":
        raise RuntimeError("Run on macOS ARM64")
    if DIST.exists():shutil.rmtree(DIST)
    DIST.mkdir()
    call(sys.executable,"-m","PyInstaller","--noconfirm","--clean","--onedir",
         "--name","seamless-benchmark","--target-architecture","arm64",
         "--collect-all","onnxruntime","--distpath",DIST/"python",
         "--workpath",DIST/"work","--specpath",DIST,ROOT/"benchmark.py")
    macos=APP/"Contents/MacOS";resources=APP/"Contents/Resources"
    macos.mkdir(parents=True);resources.mkdir()
    shutil.copy(ROOT/"Info.plist",APP/"Contents/Info.plist")
    shutil.move(str(DIST/"python/seamless-benchmark"),str(resources/"engine"))
    call("xcrun","swiftc","-swift-version","5","-target","arm64-apple-macos13.0",
         "-O",ROOT/"main.swift","-framework","AppKit","-o",macos/"SeamlessMacBenchmark")
    call("codesign","--force","--deep","--sign","-",APP)
    call("codesign","--verify","--deep","--strict",APP)
    call(resources/"engine/seamless-benchmark","--self-test")
    call("ditto","-c","-k","--sequesterRsrc","--keepParent",APP,DIST/"SeamlessMacBenchmark-arm64.zip")
if __name__=="__main__":main()
