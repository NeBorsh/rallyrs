#!/usr/bin/env python3
"""Build rally-serve, fetch the latest model release, and prepare a launch-ready folder."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "rallyrs"
REPO = "NeBorsh/rallyrs"
FILES = ("config.json", "model.safetensors", "tokenizer.json")


def download(url: str, dest: Path, expected_size: int | None) -> None:
    if dest.exists() and (expected_size is None or dest.stat().st_size == expected_size):
        print(f"  {dest.name} already up to date")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {dest.name}...")
    with urllib.request.urlopen(url) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0)) or (expected_size or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {dest.name}: {done / 1e6:6.1f}/{total / 1e6:.1f} MB", end="", flush=True)
    if total:
        print()
    os.replace(tmp, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", nargs="?", type=Path, help="workspace dir to launch the server against")
    args = parser.parse_args()

    print("Building rally-serve (release)...")
    subprocess.run(["cargo", "build", "--release", "-p", "rally-serve"], cwd=ROOT, check=True)

    exe_name = "rally-serve.exe" if sys.platform == "win32" else "rally-serve"
    exe_src = ROOT / "target" / "release" / exe_name
    OUT.mkdir(exist_ok=True)
    shutil.copy2(exe_src, OUT / exe_name)

    print(f"Fetching latest release from {REPO}...")
    req = urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/releases/latest",
        headers={"User-Agent": "rallyrs-setup"},
    )
    with urllib.request.urlopen(req) as resp:
        release = json.load(resp)
    assets = {a["name"]: a for a in release["assets"]}
    print(f"  release {release.get('tag_name', '?')}")
    for name in FILES:
        asset = assets.get(name)
        if asset is None:
            raise SystemExit(f"Release is missing asset: {name}")
        download(asset["browser_download_url"], OUT / name, asset.get("size"))

    exe = (OUT / exe_name).resolve()
    print(f"\nReady in {OUT}:")
    for path in sorted(OUT.iterdir()):
        print(f"  {path.name}")

    if args.workspace:
        workspace = args.workspace.resolve()
        print(f"\nLaunching {exe.name} for workspace {workspace}...")
        subprocess.run([str(exe), "--workspace-dir", str(workspace)], cwd=OUT, check=True)
    else:
        print(f"\nLaunch with:\n  cd {OUT}\n  .{os.sep}{exe_name} --workspace-dir <path-to-workspace>")


if __name__ == "__main__":
    main()
