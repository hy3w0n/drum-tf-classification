#!/usr/bin/env python3
import argparse
import csv
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from math import gcd

import numpy as np
from scipy.signal import resample_poly

SR = 22050
FILE_MS = 300.0
CTX_MS = 100.0
SINGLE_DIRS = {"cr": "0001", "hh": "0002", "sd": "0006", "ft": "0008", "mt": "0008", "ht": "0008", "kd": "0011", "cy": "0012"}
COMBO_DIRS = {"cr+sd": "0106", "cr+kd": "0111", "hh+sd": "0206", "hh+kd": "0211", "ft+sd": "0608", "kd+sd": "0611",
              "cy+sd": "0612", "ft+kd": "0811", "ht+kd": "0811", "kd+mt": "0811", "cy+kd": "1112"}

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archive import require_files
from onset_rule import detect


def _to22(y, sr0):
    if sr0 == SR:
        return y
    g = gcd(sr0, SR)
    return resample_poly(y, SR // g, sr0 // g)


def read_head(path):
    import soundfile as sf
    info = sf.info(path)
    sr0, n0 = int(info.samplerate), int(info.frames)
    need = min(n0, int(np.ceil((FILE_MS + 10.0) * sr0 / 1000.0)))
    y, _ = sf.read(path, frames=need, dtype='float64', always_2d=True)
    y = _to22(y.mean(axis=1), sr0)[:int(round(FILE_MS * SR / 1000.0))]
    return y, sr0, n0


def read_tail(path):
    import soundfile as sf
    info = sf.info(path)
    sr0, n0 = int(info.samplerate), int(info.frames)
    if n0 * 1000.0 / sr0 <= FILE_MS + 10:
        y, _ = sf.read(path, dtype='float64', always_2d=True)
    else:
        start = max(0, n0 - int(np.ceil((CTX_MS + 20.0) * sr0 / 1000.0)))
        y, _ = sf.read(path, start=start, dtype='float64', always_2d=True)
    y = _to22(y.mean(axis=1), sr0)
    return y[-int(round(CTX_MS * SR / 1000.0)):]


def code_of(rel):
    folder = rel.split('/')[-2]
    return SINGLE_DIRS.get(folder) or COMBO_DIRS.get(folder) or '?'


def predecessor(rel, zroot):
    m = re.match(r'(.*/)?([^/]+)_(\d+)\.wav$', rel)
    if not m:
        return None
    prev = f"{m.group(1) or ''}{m.group(2)}_{int(m.group(3)) - 1}.wav"
    return prev if os.path.isfile(os.path.join(zroot, prev)) else None


def one(job):
    rel, zroot = job
    path = os.path.join(zroot, rel)
    try:
        y, sr0, n0 = read_head(path)
    except Exception as e:
        return rel, dict(error=f"{type(e).__name__}: {e}")
    out = dict(sr0=sr0, n0=n0, len_ms=round(n0 * 1000.0 / sr0, 1))
    ctx, prev = None, predecessor(rel, zroot)
    if prev is not None:
        try:
            import soundfile as sf
            pi = sf.info(os.path.join(zroot, prev))
            if int(pi.frames) == n0 and int(pi.samplerate) == sr0:
                ctx = read_tail(os.path.join(zroot, prev))
        except Exception:
            ctx = None
    a = detect(y)
    out.update(kind_noctx=a['kind'], onset_noctx=a['onset_ms'], seg_noctx=a['seg_start_ms'])
    if ctx is not None:
        b = detect(y, ctx=ctx)
        out.update(ctx=1, kind_ctx=b['kind'], onset_ctx=b['onset_ms'], seg_ctx=b['seg_start_ms'], band=b.get('band', ''))
    else:
        out.update(ctx=0, kind_ctx='', onset_ctx=np.nan, seg_ctx=np.nan, band=a.get('band', ''))
    use = b if ctx is not None else a
    out.update(kind=use['kind'], onset_ms=use['onset_ms'], seg_start_ms=use['seg_start_ms'],
               seg_start_sample=(int(round(use['seg_start_ms'] * sr0 / 1000.0)) if np.isfinite(use['seg_start_ms']) else -1))
    out['prev'] = prev if ctx is not None else ''
    if use['kind'] == 'attack' and use['onset_ms'] >= 55.0:
        try:
            import soundfile as sf
            e = int((use['onset_ms'] - 5.0) * sr0 / 1000.0); s = e - int(0.05 * sr0)
            w, _ = sf.read(path, start=s, stop=e, dtype='float64', always_2d=True)
            w = w.mean(axis=1)
            out['sil_db'] = round(20 * np.log10(np.sqrt(np.mean(w * w)) + 1e-12), 2)
        except Exception:
            out['sil_db'] = np.nan
    else:
        out['sil_db'] = np.nan
    return rel, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--zenodo-root", required=True)
    ap.add_argument("--out", default="onsets")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()
    data, zroot, outdir = os.path.expanduser(a.data), os.path.expanduser(a.zenodo_root), os.path.expanduser(a.out)
    rows = list(csv.DictReader(open(os.path.join(data, "meta", "manifest.csv"), encoding="utf-8")))
    srcs = sorted({s for r in rows for s in r["sources"].split("|")})
    require_files(zroot, srcs)
    os.makedirs(outdir, exist_ok=True)
    print(f"{len(srcs)} source files", flush=True)
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (rel, o) in enumerate(ex.map(one, [(s, zroot) for s in srcs], chunksize=32)):
            res[rel] = o
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(srcs)}", flush=True)
    bad = [s for s in srcs if 'error' in res[s]]
    if bad:
        print(f"unreadable files: {len(bad)}, e.g. {bad[:3]} {res[bad[0]]['error']}", flush=True)
        if len(bad) == len(srcs):
            sys.exit("check --zenodo-root")

    fields = ["source", "code", "len_ms", "sr0", "ctx", "kind", "onset_ms", "seg_start_ms", "seg_start_sample", "band",
              "kind_noctx", "onset_noctx", "kind_ctx", "onset_ctx", "sil_db", "prev"]
    with open(os.path.join(outdir, "onsets.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(fields)
        for s in srcs:
            o = res[s]
            if 'error' in o:
                continue
            w.writerow([s, code_of(s)] + [(round(o.get(k, ''), 2) if isinstance(o.get(k, ''), float) else o.get(k, '')) for k in fields[2:]])
    print(f"done: {os.path.join(outdir, 'onsets.csv')}")


if __name__ == "__main__":
    main()
