"""Repackage an already validated floating-point encoder; do not re-export weights."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

BASE="155a98d195871cb43d7b4e025033948037c390bec8e6338617ec83c90c015107"
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()

def pack(source,out):
    source,out=Path(source),Path(out)
    candidates=list(source.rglob("manifest.json"))
    if len(candidates)!=1:raise ValueError("expected one encoder manifest")
    src=candidates[0].parent
    meta=json.loads(candidates[0].read_text())
    if meta["profile"]!="fp16-weights" or not meta["host_screen_pass"] or not 0<=meta["candidate_nrms"]<=.05:
        raise ValueError("encoder host screen failed")
    rows=meta["partitions"]
    if len(rows)!=17:raise ValueError("unexpected number of partitions")
    meta["base_model_manifest_sha256"]=BASE
    manifest=(json.dumps(meta,indent=2)+"\n").encode()
    license_text=(src/"MODEL-LICENSE.txt").read_bytes()
    hashes={"manifest.json":hashlib.sha256(manifest).hexdigest(),
            "MODEL-LICENSE.txt":hashlib.sha256(license_text).hexdigest()}
    for i,row in enumerate(rows):
        name=f"encoder-part-{i:02d}.tflite"
        if row["file"]!=name or (src/name).stat().st_size!=row["bytes"]:raise ValueError("invalid partition "+name)
        hashes[name]=digest(src/name)
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        z.writestr("manifest.json",manifest)
        z.writestr("MODEL-LICENSE.txt",license_text)
        for row in rows:z.write(src/row["file"],row["file"])
        z.writestr("sha256.json",json.dumps(hashes,indent=2)+"\n")
    print("FP16 encoder add-on",out.stat().st_size,"bytes; original model unchanged")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("source");p.add_argument("out")
    a=p.parse_args();pack(a.source,a.out)
