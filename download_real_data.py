"""Download and extract official public Hi-C and 3D-FISH datasets for TopoRMDS.

Primary data sources:
  1. GM12878 in-situ Hi-C (MboI primary & DpnII combined, 23 chromosomes at native 1Mb/500kb/250kb/100kb):
     Rao et al., Cell 2014; GEO accession GSE63525 (streamed via HTTP Range from NCBI FTP).
     Matrices are ICE-balanced (Imakaev et al., Nature Methods 2012) and saved as .npz.
  2. Bintu et al. (Science 2018) super-resolution 3D-FISH coordinates (chr21:28-30 Mb):
     https://github.com/BogdanBintu/ChromatinImaging
  3. GM12878 RAWobserved chr4/chr18/chr19 benchmark subsets (from GSE63525 via GAT-HiC & HiC-GNN repos)
     for exact parity comparison with mask-aware GNN baselines.
"""

from __future__ import annotations

import json
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "real_data"
HEADERS = {"User-Agent": "Mozilla/5.0"}

sys.path.insert(0, str(BASE_DIR))
import topormds as tm

GEO_BASE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE63nnn/GSE63525/suppl/"
HIC_SOURCES = {
    "MboI": GEO_BASE + "GSE63525_GM12878_insitu_primary_30.hic",
    "DpnII": GEO_BASE + "GSE63525_GM12878_insitu_DpnII_combined_30.hic",
}
CHROMS = [str(k) for k in range(1, 23)] + ["X"]
RES_MAP = {"1000k": 1_000_000, "500k": 500_000, "250k": 250_000, "100k": 100_000}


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


def _read_range(url: str, start: int, length: int, retries: int = 4) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start}-{start + length - 1}", "User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                return resp.read()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                import time
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"HTTP Range failed for {url} [{start}:{start + length}]: {last_exc}")


def _read_hic_index(url: str) -> tuple[int, dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    """Read .hic v7/v8 header and master index (only ~300 KB over HTTP Range)."""
    buf = _read_range(url, 0, 262144)
    pos = 4
    ver, = struct.unpack_from("<i", buf, pos)
    pos += 4
    master, = struct.unpack_from("<q", buf, pos)
    pos += 8
    pos = buf.index(b"\x00", pos) + 1  # genome string
    n_attr, = struct.unpack_from("<i", buf, pos)
    pos += 4
    for _ in range(n_attr):
        pos = buf.index(b"\x00", pos) + 1
        pos = buf.index(b"\x00", pos) + 1
    n_chr, = struct.unpack_from("<i", buf, pos)
    pos += 4
    chroms: dict[str, tuple[int, int]] = {}
    for idx in range(n_chr):
        ce = buf.index(b"\x00", pos)
        cname = buf[pos:ce].decode("utf-8")
        pos = ce + 1
        clen, = struct.unpack_from("<i", buf, pos)
        pos += 4
        chroms[cname] = (idx, clen)

    fbuf = _read_range(url, master, 65536)
    _, n_entries = struct.unpack_from("<ii", fbuf, 0)
    fpos = 8
    master_idx: dict[str, tuple[int, int]] = {}
    for _ in range(n_entries):
        if fpos + 24 > len(fbuf):
            extra = _read_range(url, master + len(fbuf), 65536)
            fbuf += extra
        ke = fbuf.index(b"\x00", fpos)
        key = fbuf[fpos:ke].decode("utf-8")
        fpos = ke + 1
        fp, sz = struct.unpack_from("<qi", fbuf, fpos)
        fpos += 12
        master_idx[key] = (fp, sz)
    return ver, chroms, master_idx


def _decode_hic_block(raw_comp: bytes, ver: int) -> list[tuple[int, int, float]]:
    raw = zlib.decompress(raw_comp)
    rp = 0
    n_rec, = struct.unpack_from("<i", raw, rp)
    rp += 4
    out: list[tuple[int, int, float]] = []
    if ver >= 7:
        bx_off, by_off = struct.unpack_from("<ii", raw, rp)
        rp += 8
        use_float, rtype = struct.unpack_from("<bb", raw, rp)
        rp += 2
        if rtype == 1:
            rc, = struct.unpack_from("<h", raw, rp)
            rp += 2
            fmt = "<f" if use_float else "<h"
            step = 4 if use_float else 2
            for _ in range(rc):
                yo, cc = struct.unpack_from("<hh", raw, rp)
                rp += 4
                y = by_off + yo
                for _ in range(cc):
                    xo, = struct.unpack_from("<h", raw, rp)
                    rp += 2
                    val, = struct.unpack_from(fmt, raw, rp)
                    rp += step
                    if val > 0 and np.isfinite(val):
                        out.append((bx_off + xo, y, float(val)))
        elif rtype == 2:
            npts, w = struct.unpack_from("<ih", raw, rp)
            rp += 6
            fmt = "<f" if use_float else "<h"
            step = 4 if use_float else 2
            for idx_p in range(npts):
                val, = struct.unpack_from(fmt, raw, rp)
                rp += step
                if ((use_float and np.isfinite(val)) or (not use_float and val != -32768)) and val > 0:
                    out.append((bx_off + idx_p % w, by_off + idx_p // w, float(val)))
    else:
        for _ in range(n_rec):
            bx, by, val = struct.unpack_from("<iif", raw, rp)
            rp += 12
            if val > 0 and np.isfinite(val):
                out.append((bx, by, float(val)))
    return out


def extract_gm12878_dual_enzyme(res_map: dict[str, int] | None = None) -> None:
    """Stream all 23 GM12878 chromosomes (MboI & DpnII) at requested resolutions from NCBI GSE63525."""
    active_res = res_map if res_map is not None else RES_MAP
    out_root = DATA_DIR / "GM12878_dual_enzyme"
    expected_per_enzyme = len(active_res) * len(CHROMS)
    for enzyme, url in HIC_SOURCES.items():
        missing = [
            (res_name, ch)
            for res_name in active_res
            for ch in CHROMS
            if not (out_root / enzyme / res_name / f"chr{ch}.npz").exists()
        ]
        if not missing:
            print(f"  [SKIP] All {expected_per_enzyme} GM12878 {enzyme} matrices already extracted.", flush=True)
            continue

        print(f"=== Streaming GM12878 {enzyme} from NCBI GEO GSE63525 ===", flush=True)
        ver, chroms, master_idx = _read_hic_index(url)
        print(f"  .hic v{ver} index loaded ({len(chroms)} chroms, {len(master_idx)} pairs)", flush=True)

        for ch in CHROMS:
            need_res = [
                res_name
                for res_name in active_res
                if not (out_root / enzyme / res_name / f"chr{ch}.npz").exists()
            ]
            if not need_res:
                continue
            c_idx, c_len = chroms[ch]
            mat_pos, mat_sz = master_idx[f"{c_idx}_{c_idx}"]
            mbuf = _read_range(url, mat_pos, mat_sz)
            mp = 0
            _, _, n_res = struct.unpack_from("<iii", mbuf, mp)
            mp += 12
            need_bp = {active_res[rn]: rn for rn in need_res}
            written: list[str] = []
            for _ in range(n_res):
                ue = mbuf.index(b"\x00", mp)
                unit = mbuf[mp:ue].decode("utf-8")
                mp = ue + 1
                _, _, _, _, _, bin_sz, _, _, blk_cnt = struct.unpack_from("<iffffiiii", mbuf, mp)
                mp += 36
                blks = [struct.unpack_from("<iqi", mbuf, mp + 16 * k) for k in range(blk_cnt)]
                mp += 16 * blk_cnt
                if unit == "BP" and bin_sz in need_bp:
                    res_name = need_bp[bin_sz]
                    n_bins = int(np.ceil(c_len / bin_sz))
                    mat_raw = np.zeros((n_bins, n_bins), dtype=np.float64)
                    for _, bpos, bsz in blks:
                        recs = _decode_hic_block(_read_range(url, bpos, bsz), ver)
                        for bx, by, val in recs:
                            if 0 <= bx < n_bins and 0 <= by < n_bins and bx != by:
                                mat_raw[bx, by] += val
                                mat_raw[by, bx] += val
                    mat_raw = 0.5 * (mat_raw + mat_raw.T)
                    np.fill_diagonal(mat_raw, 0.0)
                    mat_ice = tm.ice_balance(mat_raw)
                    dest = out_root / enzyme / res_name / f"chr{ch}.npz"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(dest, raw=mat_raw.astype(np.float32), ice=mat_ice.astype(np.float32))
                    written.append(res_name)

            missing_after = [rn for rn in need_res if not (out_root / enzyme / rn / f"chr{ch}.npz").exists()]
            if missing_after:
                raise RuntimeError(f"Missing resolutions {missing_after} for {enzyme} chr{ch}")
            print(f"  [OK] {enzyme} chr{ch:2s} extracted {written}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Download public Hi-C and 3D-FISH datasets.")
    parser.add_argument("--resolutions", type=str, default="1000k,500k,250k,100k", help="Comma-separated resolutions from RES_MAP")
    parser.add_argument("--only-dual", action="store_true", help="Only extract GM12878 dual-enzyme matrices")
    args = parser.parse_args()

    req_res = [r.strip() for r in args.resolutions.split(",") if r.strip()]
    res_map = {r: RES_MAP[r] for r in req_res}

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"=== 1. GM12878 Dual-Enzyme (MboI vs DpnII, GSE63525, 23 chroms, res={list(res_map.keys())}) ===", flush=True)
    extract_gm12878_dual_enzyme(res_map=res_map)

    if args.only_dual:
        print("\nRequested dual-enzyme datasets ready!", flush=True)
        return

    print("\n=== 2. Bintu et al. (Science 2018) 3D-FISH Coordinates ===", flush=True)
    fish_dir = DATA_DIR / "Bintu_FISH"
    for fname in ("IMR90_chr21-28-30Mb.csv", "A549_chr21-28-30Mb.csv", "HCT116_chr21-28-30Mb_untreated.csv"):
        download_file(f"https://raw.githubusercontent.com/BogdanBintu/ChromatinImaging/master/Data/{fname}", fish_dir / fname)

    print("\n=== 3. GM12878 RAWobserved subsets (chr4, chr18, chr19 for GNN parity) ===", flush=True)
    gm_dir = DATA_DIR / "GM12878"
    gat_base = "https://raw.githubusercontent.com/beyzoskaya/GAT-HiC/main/Hi-C_Data/GM12878"
    direct_files = [
        ("1mb", f"{gat_base}/1mb/chr4_1mb_RAWobserved.txt", "chr4_1mb_RAWobserved.txt"),
        ("1mb", f"{gat_base}/1mb/chr18_1mb_RAWobserved.txt", "chr18_1mb_RAWobserved.txt"),
        ("500kb", f"{gat_base}/500kb/chr4_500kb.RAWobserved.txt", "chr4_500kb.RAWobserved.txt"),
        ("500kb", f"{gat_base}/500kb/chr18_500kb.RAWobserved.txt", "chr18_500kb.RAWobserved.txt"),
        ("250kb", f"{gat_base}/250kb/chr4_250kb.RAWobserved.txt", "chr4_250kb.RAWobserved.txt"),
        ("250kb", f"{gat_base}/250kb/chr18_250kb.RAWobserved.txt", "chr18_250kb.RAWobserved.txt"),
        ("1mb", "https://raw.githubusercontent.com/OluwadareLab/HiC-GNN/main/Data/GM12878_1mb_chr19_list.txt", "GM12878_1mb_chr19_list.txt"),
        ("500kb", "https://raw.githubusercontent.com/OluwadareLab/HiC-GNN/main/Data/GM12878_500kb_chr19_list.txt", "GM12878_500kb_chr19_list.txt"),
    ]
    for res_name, url, fname in direct_files:
        download_file(url, gm_dir / res_name / fname)

    print("\nAll datasets ready!", flush=True)


if __name__ == "__main__":
    main()
