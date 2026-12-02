"""Restore byte-identical original CSV inputs; never starts a simulation."""
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import os
import shutil
import tempfile

ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"data/case33_3min_final")
    parser.add_argument("--verify-only",action="store_true",
                        help="Check compressed parts and network without writing CSVs")
    args=parser.parse_args()
    source=ROOT/"data/case33_3min_final"
    manifest=json.loads((source/"DATA_MANIFEST.json").read_text(encoding="utf-8"))
    assert sha(source/"model.p")==manifest["network"]["sha256"],"Network hash mismatch"
    if not args.verify_only:args.output_dir.mkdir(parents=True,exist_ok=True)
    for entry in manifest["files"]:
        for part in entry["parts"]:
            p=source/part["name"]
            if p.stat().st_size!=part["bytes"] or sha(p)!=part["sha256"]:
                raise ValueError("Damaged/missing input part: "+part["name"])
        if args.verify_only:
            print(entry["name"]+": compressed parts verified")
            continue
        dest=args.output_dir/entry["name"]
        if dest.exists():
            if sha(dest)!=entry["sha256"]:
                raise FileExistsError("Refusing to replace a different input: "+str(dest))
            print(entry["name"]+": existing CSV verified")
            continue
        # Concatenate the gzip stream in a temporary file, not in memory.
        with tempfile.TemporaryFile() as joined:
            for part in entry["parts"]:
                with (source/part["name"]).open("rb") as inp:
                    shutil.copyfileobj(inp,joined,1024*1024)
            joined.seek(0)
            fd,tmp=tempfile.mkstemp(prefix="restore_",suffix=".tmp",dir=args.output_dir)
            tmp=Path(tmp)
            try:
                with os.fdopen(fd,"wb") as output,gzip.GzipFile(fileobj=joined,mode="rb") as dec:
                    shutil.copyfileobj(dec,output,1024*1024)
                if tmp.stat().st_size!=entry["bytes"] or sha(tmp)!=entry["sha256"]:
                    raise ValueError("Restored CSV hash mismatch: "+entry["name"])
                os.replace(tmp,dest)
            finally:
                if tmp.exists():tmp.unlink()
        print(entry["name"]+": restored and SHA256 verified")
    if not args.verify_only and args.output_dir.resolve()!=source.resolve():
        target=args.output_dir/"model.p"
        if target.exists() and sha(target)!=manifest["network"]["sha256"]:
            raise FileExistsError("Refusing to replace a different network")
        if not target.exists():shutil.copyfile(source/"model.p",target)

if __name__=="__main__":
    main()
