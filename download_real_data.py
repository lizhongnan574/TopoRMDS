"""Download and inspect real Hi-C and 3D-FISH datasets for TopoRMDS paper."""

from __future__ import annotations

import json
import subprocess
import urllib.request
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "real_data"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [SKIP] {dest.name} ({dest.stat().st_size} bytes)", flush=True)
        return
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dest.write_bytes(data)
    print(f"  [OK] {dest.name} ({len(data)} bytes)", flush=True)


def fetch_json(url: str):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. GM06990 Dual-Enzyme Hi-C from fangzhen-li/ShNeigh/data
    print("=== 1. Downloading GM06990 Dual-Enzyme Hi-C ===", flush=True)
    gm06990_dir = DATA_DIR / "GM06990"
    gm06990_files = [
        "ICE_matrix_clean_HIndIII_1000k.zip",
        "ICE_matrix_clean_Ncol_1000k.zip",
        "ICE_matrix_clean_HindIII_500k.zip",
        "ICE_matrix_clean_Ncol_500k.zip",
        "ICE_matrix_clean_HindIII_200k.rar",
        "ICE_matrix_clean_Ncol_200k.rar",
    ]
    for fname in gm06990_files:
        url = f"https://raw.githubusercontent.com/fangzhen-li/ShNeigh/master/data/{fname}"
        fpath = gm06990_dir / fname
        download_file(url, fpath)
        extract_dir = gm06990_dir / fname.rsplit(".", 1)[0]
        if not extract_dir.exists() or not any(extract_dir.iterdir()):
            extract_dir.mkdir(parents=True, exist_ok=True)
            if fname.endswith(".zip"):
                with zipfile.ZipFile(fpath, "r") as zf:
                    zf.extractall(extract_dir)
                print(f"  [EXTRACT ZIP] -> {extract_dir.name}", flush=True)
            elif fname.endswith(".rar"):
                res = subprocess.run(
                    ["tar", "-xf", str(fpath), "-C", str(extract_dir)],
                    capture_output=True,
                    text=True,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"Failed to extract {fname}: {res.stderr}")
                print(f"  [EXTRACT RAR] -> {extract_dir.name}", flush=True)

    # 2. Bintu et al. (Science 2018) 3D-FISH Chromatin Tracing Coordinates
    print("\n=== 2. Downloading Bintu 2018 3D-FISH Coordinates ===", flush=True)
    fish_dir = DATA_DIR / "Bintu_FISH"
    fish_files = [
        "IMR90_chr21-28-30Mb.csv",
        "A549_chr21-28-30Mb.csv",
        "HCT116_chr21-28-30Mb_untreated.csv",
    ]
    for fname in fish_files:
        url = f"https://raw.githubusercontent.com/BogdanBintu/ChromatinImaging/master/Data/{fname}"
        download_file(url, fish_dir / fname)

    # 3. GM12878 Multi-Resolution Hi-C from beyzoskaya/GAT-HiC
    print("\n=== 3. Downloading GM12878 Multi-Resolution Hi-C (1mb & 500kb) ===", flush=True)
    gm12878_dir = DATA_DIR / "GM12878"
    for res_name in ("1mb", "500kb"):
        api_url = f"https://api.github.com/repos/beyzoskaya/GAT-HiC/contents/Hi-C_Data/GM12878/{res_name}"
        entries = fetch_json(api_url)
        print(f"  {res_name}: {len(entries)} entries -> {[e['name'] for e in entries[:8]]}", flush=True)
        for e in entries:
            if e["type"] == "file" and e.get("download_url"):
                download_file(e["download_url"], gm12878_dir / res_name / e["name"])

    # 4. Inspect extracted formats
    print("\n=== 4. Inspecting Downloaded File Formats ===", flush=True)
    for sub in sorted(gm06990_dir.iterdir()):
        if sub.is_dir():
            files = sorted(sub.rglob("*"))
            files = [f for f in files if f.is_file()]
            print(f"  GM06990/{sub.name}: {len(files)} files, sample={[f.name for f in files[:3]]}", flush=True)
            if files:
                sample_lines = files[0].read_text(encoding="utf-8", errors="replace").splitlines()[:3]
                print(f"    sample head: {sample_lines[0][:100]}", flush=True)

    for f in sorted(fish_dir.glob("*.csv")):
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()[:5]
        print(f"  Bintu/{f.name}: {len(f.read_text(encoding='utf-8', errors='replace').splitlines())} lines", flush=True)
        for ln in lines[:3]:
            print(f"    {ln[:100]}", flush=True)

    for res_name in ("1mb", "500kb"):
        rdir = gm12878_dir / res_name
        if rdir.exists():
            files = sorted(rdir.iterdir())
            print(f"  GM12878/{res_name}: {len(files)} files, sample={[f.name for f in files[:4]]}", flush=True)
            if files:
                lines = files[0].read_text(encoding="utf-8", errors="replace").splitlines()[:3]
                print(f"    sample head: {[ln[:80] for ln in lines]}", flush=True)


if __name__ == "__main__":
    main()
