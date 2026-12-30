"""Download the Go2 model and two trained walking controllers for the physics check.

The files are not part of this repository. They come from fixed commits of
google-deepmind/mujoco_menagerie (BSD-3-Clause) and fan-ziqi/rl_sar (Apache-2.0) and are
compared with the checksums in configs/go2_assets.json.
Example: python scripts/fetch_go2.py
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "configs" / "go2_assets.json"
OUT = ROOT / "assets" / "go2"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--record", action="store_true", help="write new checksums")
    args = parser.parse_args()
    sources = json.loads(LIST.read_text(encoding="utf-8"))
    for source in sources:
        base = f"https://raw.githubusercontent.com/{source['repo']}/{source['commit']}/"
        for name, entry in source["files"].items():
            path = OUT / entry["to"]
            if not path.exists():
                with urllib.request.urlopen(base + name, timeout=60) as response:
                    data = response.read()
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if args.record:
                entry["sha256"] = digest
            elif digest != entry["sha256"]:
                raise SystemExit(f"{path} does not have the expected checksum")
            print("ok", entry["to"])
    if args.record:
        LIST.write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
