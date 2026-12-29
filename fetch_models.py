"""Download versioned AeroTFC model assets without importing PyTorch."""
import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent


def validate(path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"wrong size for {path.name}")
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def fetch(path, url, spec, offline):
    if path.exists() or offline:
        validate(path, spec)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name} ({spec['bytes']:,} bytes)", flush=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        request = Request(url, headers={"User-Agent": "AeroTFC Linux model installer"})
        with urlopen(request, timeout=180) as response, tmp.open("xb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        validate(tmp, spec)
        if not path.exists():
            tmp.rename(path)
        else:
            validate(path, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", nargs="?", choices=["inference", "all"], default="inference")
    parser.add_argument("--verify-only", action="store_true", help="Only check existing local files")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "models.json").read_text(encoding="utf-8"))
    prefix = "https://github.com/jkersmith/AeroTFC/releases/download/" + manifest["release"]
    for relative, spec in manifest["weights"].items():
        if args.group == "inference" and relative.startswith("weights/training/"):
            continue
        path = ROOT / relative
        try:
            fetch(path, f"{prefix}/{path.name}", spec, args.verify_only)
        except (ValueError, URLError, OSError) as exc:
            sys.exit(f"{relative}: {exc}. Existing files are never overwritten. "
                     "Move any mismatched file aside before retrying.")
        print("Verified", relative, flush=True)


if __name__ == "__main__":
    main()
