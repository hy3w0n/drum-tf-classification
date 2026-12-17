#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from math import gcd

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archive import require_files
from onset_rule import EXT_CTX_MS, detect, detect_full

SR = 44100
N50 = 2205
PRE = int(round(2.0 * SR / 1000))
SIL_GAP = int(0.005 * SR)
SIL_DB = -45.0
NOISE_SNR = 25.0
DET_SR = 22050
FILE_MS, CTX_MS = 300.0, 100.0
ATTACK_KINDS = ("attack", "boundary", "tail", "prev")
NAN = float("nan")


def load(path):
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        try:
            import librosa
            y = librosa.resample(y, orig_sr=sr, target_sr=SR).astype(np.float32)
        except ImportError:
            from scipy.signal import resample_poly
            g = gcd(sr, SR)
            y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    return y


def crop_at(y, s):
    s = max(0, int(s))
    x = y[s:s + N50]
    if len(x) < N50:
        x = np.pad(x, (0, N50 - len(x)))
    return x.astype(np.float32)


def peak_norm(x, peak=0.99):
    m = np.abs(x).max()
    return (x / m * peak).astype(np.float32) if m > 0 else x.astype(np.float32)


def band_emphasis(x, gain_db=2.0, lo=300.0, hi=3000.0):
    from scipy.signal import butter, sosfilt
    sos = butter(2, [lo / (SR / 2), hi / (SR / 2)], btype="band", output="sos")
    return x + (10 ** (gain_db / 20) - 1) * sosfilt(sos, x)


def augment(x, op, g_db=None, noise_seed=0):
    if op == "gain":
        g = float(g_db)
        return peak_norm(x * 10 ** (g / 20), peak=min(0.99, 0.99 * 10 ** (g / 20)))
    if op == "noise":
        rng = np.random.default_rng(noise_seed)
        p = np.mean(x.astype(np.float64) ** 2)
        n = rng.standard_normal(len(x)) * np.sqrt(p / 10 ** (NOISE_SNR / 10)) if p > 0 else rng.standard_normal(len(x)) * 1e-4
        return peak_norm(x + n.astype(np.float32))
    return peak_norm(band_emphasis(x))


def mix(a, b, g, off):
    bb = np.zeros_like(b)
    bb[off:] = b[:len(b) - off] if off else b
    return peak_norm(a + bb * 10 ** (g / 20))


def silence_at(y, on):
    if on is None:
        return None
    e = on - SIL_GAP
    if e - N50 < 0:
        return None
    return y[e - N50:e].astype(np.float32)


def rms_db(x):
    return 10 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-12)


def parse_gain(p):
    m = re.match(r"([+-]?\d+(?:\.\d+)?)dB$", p.strip())
    return float(m.group(1)) if m else None


def row_seed(name):
    import zlib
    return zlib.crc32(name.encode("utf-8")) & 0xFFFFFFFF


def _to_det(y, sr0):
    if sr0 == DET_SR:
        return y
    from scipy.signal import resample_poly
    g = gcd(sr0, DET_SR)
    return resample_poly(y, DET_SR // g, sr0 // g)


def det_head(path):
    import soundfile as sf
    info = sf.info(path); sr0, n0 = int(info.samplerate), int(info.frames)
    need = min(n0, int(np.ceil((FILE_MS + 10.0) * sr0 / 1000.0)))
    y, _ = sf.read(path, frames=need, dtype="float64", always_2d=True)
    return _to_det(y.mean(axis=1), sr0)[:int(round(FILE_MS * DET_SR / 1000.0))], sr0, n0


def det_tail(path, ctx_ms=CTX_MS):
    import soundfile as sf
    info = sf.info(path); sr0, n0 = int(info.samplerate), int(info.frames)
    if n0 * 1000.0 / sr0 <= FILE_MS + 10:
        y, _ = sf.read(path, dtype="float64", always_2d=True)
    else:
        start = max(0, n0 - int(np.ceil((CTX_MS + 20.0) * sr0 / 1000.0)))
        if ctx_ms > CTX_MS:
            q = sr0 // gcd(sr0, DET_SR)
            extra = int(np.ceil((ctx_ms - CTX_MS) * sr0 / 1000.0))
            start = max(0, start - q * int(np.ceil(extra / q)))
        y, _ = sf.read(path, start=start, dtype="float64", always_2d=True)
    return _to_det(y.mean(axis=1), sr0)[-int(round(ctx_ms * DET_SR / 1000.0)):]


def predecessor(rel, zroot):
    m = re.match(r"(.*/)?([^/]+)_(\d+)\.wav$", rel)
    if not m:
        return None
    prev = f"{m.group(1) or ''}{m.group(2)}_{int(m.group(3)) - 1}.wav"
    return prev if os.path.isfile(os.path.join(zroot, prev)) else None


def same_section_prev(rel, zroot):
    import soundfile as sf
    prev = predecessor(rel, zroot)
    if prev is None:
        return None
    a, b = sf.info(os.path.join(zroot, rel)), sf.info(os.path.join(zroot, prev))
    return prev if (int(a.frames) == int(b.frames) and int(a.samplerate) == int(b.samplerate)) else None


def pack(o, prev, len_ms, src):
    return dict(kind=o["kind"], onset_ms=float(o.get("onset_ms", NAN)), base_kind=o.get("base_kind", o["kind"]),
                ext=o.get("ext", ""), ext_onset_ms=float(o.get("ext_onset_ms", NAN)), rise_db=float(o.get("rise_db", NAN)),
                band=o.get("band", ""), ctx=int(prev is not None), prev=prev or "", len_ms=float(len_ms), reverted="", src=src)


def compute_decision(args):
    rel, zroot = args
    try:
        y, sr0, n0 = det_head(os.path.join(zroot, rel))
        prev = same_section_prev(rel, zroot)
        cl = det_tail(os.path.join(zroot, prev), EXT_CTX_MS) if prev else None
        o = detect_full(y, ctx_long=cl)
        return rel, pack(o, prev, round(n0 * 1000.0 / sr0, 1), "full")
    except Exception as e:
        return rel, dict(error=f"{type(e).__name__}: {e}")


def probe_one(args):
    rel, zroot = args
    try:
        y, sr0, n0 = det_head(os.path.join(zroot, rel))
        prev = same_section_prev(rel, zroot)
        o = detect(y, ctx=det_tail(os.path.join(zroot, prev), CTX_MS) if prev else None)
        return rel, dict(kind=o["kind"], onset_ms=float(o["onset_ms"]), ctx=int(prev is not None))
    except Exception as e:
        return rel, dict(error=f"{type(e).__name__}: {e}")


def decision_from_csv(u):
    f = lambda x: float(x) if x not in ("", "nan") else NAN
    c = u["ctx"] == "1"
    kind, on = (u["kind_ctx"], f(u["onset_ctx"])) if c else (u["kind_noctx"], f(u["onset_noctx"]))
    return dict(kind=kind, onset_ms=on, base_kind=kind, ext="", ext_onset_ms=NAN, rise_db=NAN, band=u.get("band", ""),
                ctx=int(c), prev=u.get("prev", "") if c else "", len_ms=float(u["len_ms"]), reverted="", src="csv",
                csv_sil_db=f(u.get("sil_db", "")))


def seg_start_sample(d):
    if d["kind"] in ATTACK_KINDS and np.isfinite(d["onset_ms"]) and not d["reverted"]:
        s = int(round(d["onset_ms"] * SR / 1000.0)) - PRE
        return s if d["ctx"] else max(0, s)
    return 0


def onset_sample(d):
    return int(round(d["onset_ms"] * SR / 1000.0)) if (d["kind"] == "attack" and np.isfinite(d["onset_ms"])) else None


_YC = {}


def get_y(rel, zroot):
    if rel not in _YC:
        if len(_YC) > 96:
            _YC.clear()
        _YC[rel] = load(os.path.join(zroot, rel))
    return _YC[rel]


def around(src, t0, t1, zroot, dec):
    n = t1 - t0
    parts = []
    if t0 < 0:
        a, b = t0, min(t1, 0)
        prev = dec[src].get("prev", "") if src in dec else ""
        if prev:
            p = get_y(prev, zroot)
            if -a > len(p):
                raise ValueError(f"preceding file too short {prev}")
            parts.append(p[len(p) + a:len(p) + b])
        else:
            parts.append(np.zeros(b - a, np.float32))
    if t1 > 0:
        parts.append(get_y(src, zroot)[max(t0, 0):t1])
    z = np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)
    if len(z) < n:
        z = np.pad(z, (0, n - len(z)))
    return z[:n]


def crop_src(src, s0, zroot, dec):
    if s0 >= 0:
        x = crop_at(get_y(src, zroot), s0)
    else:
        if not dec[src].get("prev"):
            raise ValueError(f"negative start without a preceding file {src}")
        x = around(src, s0, s0 + N50, zroot, dec)
    if len(x) != N50:
        raise ValueError(f"segment length {len(x)} != {N50} ({src}, start {s0})")
    return x


def build_row(job):
    r, zroot, dec, out_dir, rep_src = job
    kind = r["kind"]; name = r["file"]
    res = dict(file=name)
    try:
        def stroke(src):
            return peak_norm(crop_src(src, seg_start_sample(dec[src]), zroot, dec))

        def sil(src):
            return silence_at(get_y(src, zroot), onset_sample(dec[src]))

        is_sil = kind == "silence" or (kind.startswith("aug:") and r["code"] == "0000")
        sil_src = rep_src.get(r["sources"], r["sources"]) if is_sil else r["sources"]
        if kind in ("original", "real"):
            x = stroke(r["sources"])
        elif kind == "silence":
            x = sil(sil_src)
        elif kind.startswith("aug:"):
            op = kind.split(":")[1]
            base = sil(sil_src) if r["code"] == "0000" else stroke(r["sources"])
            g = parse_gain(r["aug_param"]) if op == "gain" else None
            x = augment(base, op, g_db=g, noise_seed=row_seed(name))
        else:
            pa, pb = r["sources"].split("|")
            g = float(r["mix_gain_db"]); off = int(round(float(r["mix_offset_ms"]) * SR / 1000.0))
            x = mix(stroke(pa), stroke(pb), g, off)
        if x is None:
            raise ValueError("no silence window")
        if len(x) != N50:
            raise ValueError(f"segment length {len(x)} != {N50}")
        import soundfile as sf
        sf.write(os.path.join(out_dir, r["out_file"]), x, SR, subtype="PCM_16")
        return res
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        return res


def sil_eval(args):
    rel, zroot, d = args
    if d is None:
        rel, d = compute_decision((rel, zroot))
        if "error" in d:
            return rel, None, False, None
    if d["kind"] != "attack" or not np.isfinite(d["onset_ms"]) or d["onset_ms"] < 55.0:
        return rel, d, False, None
    try:
        x = silence_at(load(os.path.join(zroot, rel)), onset_sample(d))
    except Exception:
        return rel, d, False, None
    if x is None:
        return rel, d, False, None
    v = rms_db(x)
    return rel, d, bool(v <= SIL_DB), v


def row_segments(r, dec, replace):
    k = r["kind"]
    if k == "silence" or (k.startswith("aug:") and r["code"] == "0000"):
        src = replace.get(r["sources"]) or r["sources"]
        on = onset_sample(dec[src])
        return [(src, on - SIL_GAP - N50)] if on is not None else []
    return [(s, seg_start_sample(dec[s])) for s in r["sources"].split("|")]


def overlap_audit(plan, dec, replace, gkey, gsplit, frames):
    segs = defaultdict(set)
    row_split = defaultdict(set)
    for r in plan:
        for s, st in row_segments(r, dec, replace):
            segs[s].add(st)
            row_split[s].add(r["split"])
    by_key = defaultdict(list)
    for s in segs:
        if gkey.get(s):
            by_key[gkey[s]].append(s)
    out, info = {}, Counter()
    for s, sts in segs.items():
        for st in sts:
            if st >= 0:
                continue
            info["cross"] += 1
            pred = dec[s]["prev"]
            npred = frames[pred]
            a, b = npred + st, npred + st + N50
            why = []
            kp = gkey.get(pred, "")
            sp = gsplit.get(pred, "")
            if not kp:
                info["pred_no_key"] += 1
            if sp and sp not in row_split[s]:
                why.append(f"C prev-file-split={sp}")
            cand = list(by_key.get(kp, [])) if kp else []
            if pred in segs and pred not in cand:
                cand.append(pred)
            for m in cand:
                for stm in segs[m]:
                    if stm < b and a < stm + N50:
                        why.append(f"{'A' if m == pred else 'B'} overlaps {os.path.basename(m)}@{stm * 1000.0 / SR:.1f}ms")
            if why:
                out[s] = why
    return out, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--zenodo-root", required=True)
    ap.add_argument("--onsets", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    data, zroot, out = (os.path.expanduser(x) for x in (a.data, a.zenodo_root, a.out))
    if os.path.abspath(out) == os.path.abspath(data):
        sys.exit("--out must differ from --data")
    U = list(csv.DictReader(open(os.path.expanduser(a.onsets), encoding="utf-8")))
    if not U or "kind_ctx" not in U[0]:
        sys.exit("--onsets must be the output of onsets.py")
    require_files(zroot, [u["source"] for u in U])
    if os.path.isdir(out) and any(f.endswith(".wav") for f in os.listdir(out)):
        if not a.overwrite:
            sys.exit(f"{out} holds wav files, use --overwrite to rebuild")
        for f in os.listdir(out):
            if f.endswith(".wav"):
                os.remove(os.path.join(out, f))
    meta = os.path.join(out, "meta")
    os.makedirs(meta, exist_ok=True)

    rows = list(csv.DictReader(open(os.path.join(data, "meta", "manifest.csv"), encoding="utf-8")))
    groups = {g["source"]: g for g in csv.DictReader(open(os.path.join(data, "meta", "groups.csv"), encoding="utf-8"))}
    gkey = {s: g["key"] for s, g in groups.items()}
    gsplit = {s: g["split"] for s, g in groups.items()}
    print(f"{len(rows)} rows, {len(U)} source files", flush=True)
    dec = {u["source"]: decision_from_csv(u) for u in U}

    rng = np.random.default_rng(20261209)
    probe = [U[i]["source"] for i in rng.choice(len(U), min(60, len(U)), replace=False)]
    with ProcessPoolExecutor(a.workers) as ex:
        pr = dict(ex.map(probe_one, [(s, zroot) for s in probe]))
    perr = [s for s in probe if "error" in pr[s]]
    mism = [s for s in probe if "error" not in pr[s] and (pr[s]["kind"] != dec[s]["kind"] or pr[s]["ctx"] != dec[s]["ctx"] or
            (np.isfinite(dec[s]["onset_ms"]) and abs(pr[s]["onset_ms"] - dec[s]["onset_ms"]) > 0.02))]
    if mism or len(perr) == len(probe):
        sys.exit(f"onset file does not match the detector or the source folder: {(mism or perr)[:3]}")

    redo = sorted(s for s, d in dec.items() if d["ctx"] and d["kind"] == "none")
    with ProcessPoolExecutor(a.workers) as ex:
        for rel, d in ex.map(compute_decision, [(s, zroot) for s in redo], chunksize=16):
            if "error" in d:
                sys.exit(f"read error {rel}: {d['error']}")
            if d["base_kind"] != "none" or not d["ctx"]:
                sys.exit(f"first decision differs from the onset file: {rel}")
            dec[rel] = d

    sil_srcs = sorted({r["sources"] for r in rows if r["kind"] == "silence"})
    used_sil = set(sil_srcs)
    with ProcessPoolExecutor(a.workers) as ex:
        status = {rel: (ok, v) for rel, _, ok, v in ex.map(sil_eval, [(s_, zroot, dec.get(s_)) for s_ in sil_srcs], chunksize=16)}
    bad = [s_ for s_ in sil_srcs if not status[s_][0]]
    split_of_src = {r["sources"]: r["split"] for r in rows if r["kind"] == "silence"}
    replace = {}
    if bad:
        cand_by_split = defaultdict(list)
        for g in groups.values():
            if g["split"] in ("train", "val", "test") and g["source"] not in used_sil:
                cand_by_split[g["split"]].append(g["source"])
        for sp in cand_by_split:
            cand_by_split[sp].sort()
            rng.shuffle(cand_by_split[sp])
        need = defaultdict(list)
        for s_ in bad:
            need[split_of_src[s_]].append(s_)
        for sp, lst in need.items():
            cands = cand_by_split[sp]
            todo = [c for c in cands if not (c in dec and dec[c].get("src") == "csv" and dec[c]["kind"] == "attack"
                                             and not (dec[c].get("csv_sil_db", NAN) <= SIL_DB + 1.0))
                    and not (c in dec and dec[c]["kind"] != "attack")]
            with ProcessPoolExecutor(a.workers) as ex:
                ev = {rel: (d, ok) for rel, d, ok, _ in ex.map(sil_eval, [(c, zroot, dec.get(c)) for c in todo], chunksize=16)}
            for rel, (d, _) in ev.items():
                if d is not None and rel not in dec:
                    dec[rel] = d
            for s_ in lst:
                folder = s_.split("/")[-2]
                order = [c for c in cands if c.split("/")[-2] == folder] + [c for c in cands if c.split("/")[-2] != folder]
                pick = next((c for c in order if c not in used_sil and ev.get(c, (None, False))[1]), None)
                replace[s_] = pick
                if pick:
                    used_sil.add(pick)
    print(f"silence sources without a usable window: {len(bad)}, replaced {sum(1 for v in replace.values() if v)}", flush=True)

    def name_of(p, code, prefix):
        d = p.split("/")[-2].replace("+", "-")
        m = re.search(r"(\d+)\.wav$", p)
        return f"{code}_{prefix}_{d}_{m.group(1)}.wav"
    plan, dropped = [], []
    for r in rows:
        r = dict(r)
        k = r["kind"]
        src_change = (k == "silence" or (k.startswith("aug:") and r["code"] == "0000")) and r["sources"] in replace
        if src_change and replace[r["sources"]] is None:
            dropped.append(r["file"]); continue
        r["out_file"] = name_of(replace[r["sources"]], "0000", "zsil") if (k == "silence" and src_change) else r["file"]
        plan.append(r)
    names = Counter(r["out_file"] for r in plan)
    dup = [n for n, c in names.items() if c > 1]
    if dup:
        sys.exit(f"duplicate name {dup[:3]}")
    need_dec = {s for r in plan for s in r["sources"].split("|")} | set(v for v in replace.values() if v)
    miss_dec = sorted(s for s in need_dec if s not in dec)
    if miss_dec:
        with ProcessPoolExecutor(a.workers) as ex:
            for rel, d in ex.map(compute_decision, [(c, zroot) for c in miss_dec], chunksize=16):
                if "error" in d:
                    sys.exit(f"read error {rel}: {d['error']}")
                dec[rel] = d

    import soundfile as sf
    frames = {}
    for s in need_dec:
        p = dec[s]["prev"]
        if p and p not in frames and seg_start_sample(dec[s]) < 0:
            frames[p] = int(sf.info(os.path.join(zroot, p)).frames)
    conf, _ = overlap_audit(plan, dec, replace, gkey, gsplit, frames)
    for s, why in conf.items():
        dec[s]["reverted"] = "; ".join(why[:3])
    conf2, _ = overlap_audit(plan, dec, replace, gkey, gsplit, frames)
    if conf2:
        sys.exit(f"overlaps remain: {list(conf2.items())[:3]}")
    print(f"segments cut within the file to avoid overlaps: {len(conf)}", flush=True)

    print(f"writing {len(plan)} files to {out}", flush=True)
    jobs = []
    for r in plan:
        srcs = r["sources"].split("|") + ([replace[r["sources"]]] if r["sources"] in replace and replace[r["sources"]] else [])
        sub = {s: dec[s] for s in srcs if s in dec}
        jobs.append((r, zroot, sub, out, {k: v for k, v in replace.items() if k == r["sources"]}))
    jobs.sort(key=lambda j: j[0]["sources"])
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, o in enumerate(ex.map(build_row, jobs, chunksize=64)):
            res[o["file"]] = o
            if (i + 1) % 4000 == 0:
                print(f"  {i + 1}/{len(jobs)}", flush=True)
    errs = [o for o in res.values() if "error" in o]

    fields = ["file", "code", "split", "kind", "sources", "groups", "onset_ms", "seg_start_ms", "mix_gain_db", "mix_offset_ms"]
    fmt = lambda v: f"{v:.2f}"
    out_rows = []
    for r in plan:
        if r["file"] in res and "error" in res[r["file"]]:
            continue
        k = r["kind"]; rr = {f: r.get(f, "") for f in fields}
        rr["file"] = r["out_file"]
        if k == "silence" or (k.startswith("aug:") and r["code"] == "0000"):
            src = replace.get(r["sources"]) or r["sources"]
            d = dec[src]
            rr["sources"] = src
            if src != r["sources"]:
                rr["groups"] = groups[src]["key"]
            if k == "silence":
                rr["onset_ms"] = fmt(d["onset_ms"])
            rr["seg_start_ms"] = fmt((onset_sample(d) - SIL_GAP - N50) * 1000.0 / SR)
        else:
            ds = [dec[s] for s in r["sources"].split("|")]
            if k in ("original", "real"):
                d = ds[0]
                rr["onset_ms"] = fmt(d["onset_ms"]) if (d["kind"] in ATTACK_KINDS and np.isfinite(d["onset_ms"])) else ""
            rr["seg_start_ms"] = "|".join(fmt(seg_start_sample(d) * 1000.0 / SR) for d in ds)
        out_rows.append(rr)
    with open(os.path.join(meta, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(out_rows)
    sj = json.load(open(os.path.join(data, "meta", "split.json"), encoding="utf-8"))
    m2 = dict(sj.get("meta", {}))
    m2.update(n_files=len(out_rows),
              dropped=dropped + [r["file"] for r in plan if r["file"] in res and "error" in res[r["file"]]])
    with open(os.path.join(meta, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": m2, "split": {r["file"]: r["split"] for r in out_rows}}, f, ensure_ascii=False)
    print(f"done: {len(out_rows)} wav files, meta/manifest.csv, meta/split.json")
    if errs:
        sys.exit(f"{len(errs)} rows failed, e.g. {errs[:2]}")


if __name__ == "__main__":
    main()
