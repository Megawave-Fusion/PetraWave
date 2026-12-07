"""Reconstruct and verify the archived PetraM2.5d folder from both organization releases."""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

INVENTORY = "关键备份补充_20261205/全目录.sha256"
INVENTORY_SHA256 = "47de0eac8def0f365404877822fd85d130bc0c98df2fdcc3d239348d3a1a016f"
BUNDLE = "PetraM_2p5D_三算例独立复现包.zip"

def safe_name(name):
    parts = name.split("/")
    if "\\" in name or ":" in name or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid archive path: {name}")
    return PurePosixPath(name)

def copy_checked(source, target, expected, combined=None):
    digest = hashlib.sha256()
    while block := source.read(4 << 20):
        target.write(block)
        digest.update(block)
        if combined is not None:
            combined.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {getattr(source, 'name', 'input')}")

def restore(assets, target):
    if target.exists():
        raise FileExistsError(f"Choose a new output folder: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    m = json.loads((assets / "workspace-manifest.json").read_text("utf-8"))
    with tempfile.TemporaryDirectory(dir=target.parent, prefix="petram-restore-") as folder:
        scratch = Path(folder)
        supplemental = scratch / "supplement.zip"
        combined = hashlib.sha256()
        with supplemental.open("xb") as out:
            for idx, p in enumerate(m["parts"], 1):
                if p["name"] != f"workspace.zip.part{idx:03}":
                    raise ValueError("Unexpected part name or order")
                src = assets / p["name"]
                if src.stat().st_size != p["bytes"]:
                    raise ValueError(f"Size mismatch: {src}")
                with src.open("rb") as inp:
                    copy_checked(inp, out, p["sha256"], combined)
        if combined.hexdigest() != m["sha256"] or supplemental.stat().st_size != m["bytes"]:
            raise ValueError("Supplementary archive failed verification")
        with ZipFile(supplemental) as z:
            inv = z.read(INVENTORY)
            if hashlib.sha256(inv).hexdigest() != INVENTORY_SHA256:
                raise ValueError("Original inventory failed verification")
            hashes = {name: sha for sha, name in (line.split("  ", 1) for line in inv.decode("utf-8-sig").splitlines())}
            hashes[INVENTORY] = INVENTORY_SHA256
            members = z.namelist()
            if len(hashes) != 596 or len(members) != 595 or set(members) != set(hashes) - {BUNDLE}:
                raise ValueError("Incomplete workspace or duplicate ZIP entries")
            # Create the final directory directly. Windows may deny a rename
            # of a populated tree while a scanner still holds a child handle.
            target.mkdir(exist_ok=False)
            marker = target / ".restore-in-progress"
            marker.write_text("Recovery is incomplete until this marker disappears.\n", encoding="utf-8")
            for member in members:
                dst = target / safe_name(member)
                dst.parent.mkdir(parents=True, exist_ok=True)
                with z.open(member) as inp, dst.open("xb") as out:
                    copy_checked(inp, out, hashes[member])
        supplemental.unlink()
        bundle_info = json.loads((assets / "bundle-manifest.json").read_text("utf-8"))
        if bundle_info["sha256"] != hashes[BUNDLE]:
            raise ValueError("Reproduction bundle differs from original F drive inventory")
        subprocess.run([sys.executable, str(Path(__file__).with_name("restore_bundle.py")),
                        str(assets), "--output", str(target / BUNDLE)], check=True)
        marker.unlink()
    print(f"Verified all 596 files. Restored to {target}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path, help="Folder containing both sets of release assets")
    parser.add_argument("output", type=Path, help="New destination folder")
    args = parser.parse_args()
    restore(args.assets.resolve(), args.output.resolve())

