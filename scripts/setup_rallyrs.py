#!/usr/bin/env python3
"""Build rally-serve, fetch the latest model release, and prepare a launch-ready folder."""

import argparse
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
CACHE = OUT / ".cache"
DOWNLOAD_BASE = f"https://github.com/{REPO}/releases/latest/download"


def latest_release_url() -> str:
    req = urllib.request.Request(
        f"https://github.com/{REPO}/releases/latest",
        method="HEAD",
        headers={"User-Agent": "rallyrs-setup"},
    )
    with urllib.request.urlopen(req) as resp:
        url = resp.geturl().rstrip("/")
    if "/releases/tag/" not in url:
        raise SystemExit(f"Could not determine latest release from {url}")
    return url


def read_cached_release() -> str | None:
    try:
        return CACHE.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def download(url: str, dest: Path, *, refresh: bool = False) -> None:
    if dest.exists() and not refresh:
        print(f"  {dest.name} already up to date")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {dest.name}...")
    req = urllib.request.Request(url, headers={"User-Agent": "rallyrs-setup"})
    try:
        with urllib.request.urlopen(req) as resp, open(tmp, "wb") as f:
            total = int(resp.headers.get("Content-Length", 0))
            done = 0
            while chunk := resp.read(1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r    {dest.name}: {done / 1e6:6.1f}/{total / 1e6:.1f} MB", end="", flush=True)
        if total:
            print()
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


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
    release_url = latest_release_url()
    release_changed = read_cached_release() != release_url
    tag = release_url.rsplit("/releases/tag/", 1)[-1]
    print(f"  release {tag}" + ("" if release_changed else " (unchanged)"))
    for name in FILES:
        download(f"{DOWNLOAD_BASE}/{name}", OUT / name, refresh=release_changed)
    if release_changed:
        CACHE.write_text(release_url + "\n", encoding="utf-8")

    exe = (OUT / exe_name).resolve()
    print(f"\nReady in {OUT}:")
    for path in sorted(OUT.iterdir()):
        if path != CACHE:
            print(f"  {path.name}")

    if args.workspace:
        workspace = args.workspace.resolve()
        print(f"\nLaunching {exe.name} for workspace {workspace}...")
        subprocess.run([str(exe), "--workspace-dir", str(workspace)], cwd=OUT, check=True)
    else:
        print(f"\nLaunch with:\n  cd {OUT}\n  .{os.sep}{exe_name} --workspace-dir <path-to-workspace>")


if __name__ == "__main__":
    main()
