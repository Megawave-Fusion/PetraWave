"""Join downloaded release assets; verify each SHA-256 and the complete original ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Directory containing the manifest and .partNNN files")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.assets / "bundle-manifest.json").read_text(encoding="utf-8"))
    target = args.output or args.assets / manifest["zip_name"]
    if target.exists():
        parser.error(f"Output already exists: {target}")
    whole = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix="petram-", suffix=".partial", delete=False) as out:
        tmp = Path(out.name)
    try:
        with tmp.open("wb") as out:
            for idx, part in enumerate(manifest["parts"], start=1):
                name = f"PetraM-2p5D.zip.part{idx:03d}"
                if part["name"] != name:
                    raise ValueError("Unexpected part index or name")
                p = args.assets / name
                if p.stat().st_size != part["bytes"]:
                    raise ValueError(f"Size mismatch: {name}")
                h = hashlib.sha256()
                with p.open("rb") as src:
                    while buf := src.read(4 << 20):
                        h.update(buf)
                        whole.update(buf)
                        out.write(buf)
                if h.hexdigest() != part["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {name}")
        if tmp.stat().st_size != manifest["bytes"] or whole.hexdigest() != manifest["sha256"]:
            raise ValueError("Full bundle verification failed")
        tmp.rename(target)
        print(f"{target}  SHA-256 {whole.hexdigest()}")
    finally:
        tmp.unlink(missing_ok=True)

if __name__ == "__main__":
    main()
