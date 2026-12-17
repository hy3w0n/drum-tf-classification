#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from archive import stop

SR = 44100
N50 = 2205
SINGLE_DIRS = {"cr": "0001", "hh": "0002", "sd": "0006", "ft": "0008", "mt": "0008", "ht": "0008",
               "kd": "0011", "cy": "0012"}
COMBO_DIRS = {"cr+sd": "0106", "cr+kd": "0111", "hh+sd": "0206", "hh+kd": "0211", "ft+sd": "0608",
              "kd+sd": "0611", "cy+sd": "0612", "ft+kd": "0811", "ht+kd": "0811", "kd+mt": "0811",
              "cy+kd": "1112"}
COMBO_PARTS = {"0106": ("0001", "0006"), "0108": ("0001", "0008"), "0111": ("0001", "0011"),
               "0206": ("0002", "0006"), "0208": ("0002", "0008"), "0211": ("0002", "0011"),
               "0608": ("0006", "0008"), "0611": ("0006", "0011"), "0612": ("0012", "0006"),
               "0811": ("0008", "0011"), "0812": ("0012", "0008"), "1112": ("0012", "0011")}
SPLITS = ("train", "val", "test")
FEATURE_VERSION = "1"


def load(path):
    import soundfile as sf
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=SR).astype(np.float32)
    return y


ATTACK_WINDOW_MS = 200.0
_HP = None


def attack_index(y, window_ms=None, rise_ms=5.0, start_ms=1.0):
    window_ms = ATTACK_WINDOW_MS if window_ms is None else window_ms
    y = np.asarray(y, np.float64)
    if not len(y) or np.abs(y).max() <= 0:
        return 0
    global _HP
    if _HP is None:
        from scipy.signal import butter
        _HP = butter(2, 1000 / (SR / 2), btype="high", output="sos")
    from scipy.signal import sosfiltfilt
    lim0 = min(len(y), int((window_ms + 20) * SR / 1000))
    y = sosfiltfilt(_HP, y[:lim0]) if lim0 > 15 else y[:lim0]
    w = 88
    c = np.cumsum(np.r_[0.0, y * y])
    r = np.sqrt(np.maximum((c[w:] - c[:-w]) / w, 0))
    lim = max(4, min(len(r), int(window_ms * SR / 1000)))
    r = r[:lim]
    L = 20 * np.log10(r + 1e-9)
    p = int(np.argmax(r))
    s0 = max(1, int(start_ms * SR / 1000))
    if L[p] - L[:s0].mean() < 3.0 or p <= s0:
        return int(np.argmax(r >= 0.1 * r[p]))
    k = max(1, int(rise_ms * SR / 1000))
    from scipy.ndimage import minimum_filter1d
    mn = minimum_filter1d(L[:p + 1], size=k + 1, origin=k // 2, mode="nearest")
    rise = L[:p + 1] - mn
    rise[:s0] = 0.0
    t = int(np.argmax(rise >= 0.5 * rise.max()))
    lo = max(0, t - k)
    seg = L[lo:t + 1]
    m = int(np.argmin(seg))
    up = np.nonzero(seg[m:] >= seg[m] + 3.0)[0]
    return int(lo + m + (max(0, int(up[0]) - 1) if len(up) else 0)) + w // 2


def features(path):
    try:
        y = load(path)
    except Exception as ex:
        return path, None, str(ex)
    on = attack_index(y)
    e = on - int(0.005 * SR)
    pre = y[e - N50:e] if e - N50 >= 0 else np.zeros(0, np.float32)
    sil_db = 10 * np.log10(np.mean(pre.astype(np.float64) ** 2) + 1e-12) if len(pre) == N50 else np.nan
    return path, dict(n=len(y), onset=on, sil_db=float(sil_db)), None


def _nw(x, y, delta, gap=30.0, cap=15.0):
    n, m = len(x), len(y)
    D = np.zeros((n + 1, m + 1)); P = np.zeros((n + 1, m + 1), np.int8)
    D[:, 0] = np.arange(n + 1) * gap; D[0, :] = np.arange(m + 1) * gap; P[1:, 0] = 1; P[0, 1:] = 2
    for i in range(1, n + 1):
        xi = x[i - 1]
        for j in range(1, m + 1):
            b = y[j - 1]
            c = cap / 2 if (np.isnan(xi) or np.isnan(b)) else min(abs(xi - b - delta), cap)
            v0, v1, v2 = D[i - 1, j - 1] + c, D[i - 1, j] + gap, D[i, j - 1] + gap
            if v0 <= v1 and v0 <= v2: D[i, j], P[i, j] = v0, 0
            elif v1 <= v2: D[i, j], P[i, j] = v1, 1
            else: D[i, j], P[i, j] = v2, 2
    i, j, out = n, m, []
    while i > 0 or j > 0:
        p = P[i, j]
        if p == 0: out.append((i - 1, j - 1)); i -= 1; j -= 1
        elif p == 1: out.append((i - 1, None)); i -= 1
        else: out.append((None, j - 1)); j -= 1
    return out[::-1]

def _align(ref, y):
    k = min(len(ref), len(y)); ok = ~np.isnan(ref[:k]) & ~np.isnan(y[:k])
    delta = float(np.median(ref[:k][ok] - y[:k][ok])) if ok.sum() >= 3 else 0.0
    for _ in range(2):
        path = _nw(ref, y, delta)
        dd = [ref[a] - y[b] for a, b in path if a is not None and b is not None and not (np.isnan(ref[a]) or np.isnan(y[b]))]
        if dd: delta = float(np.median(dd))
    res = [abs(ref[a] - y[b] - delta) for a, b in path if a is not None and b is not None and not (np.isnan(ref[a]) or np.isnan(y[b]))]
    return path, (float(np.median(res)) if res else np.nan)

def _columns(runs, A):
    ref_b = max(runs, key=lambda b: len(runs[b])); ref_idx = runs[ref_b]; ref = A[ref_idx]
    cols = {('r', j): [ref_idx[j]] for j in range(len(ref_idx))}; order = [('r', j) for j in range(len(ref_idx))]
    med = {}
    for b, idx in runs.items():
        if b == ref_b: continue
        path, m = _align(ref, A[idx]); med[b] = m
        last_r, k = -1, 0
        for a, yb in path:
            if a is not None:
                last_r, k = a, 0
                if yb is not None: cols[('r', a)].append(idx[yb])
            else:
                key = ('i', last_r, k); k += 1
                if key not in cols:
                    cols[key] = []
                    pos = order.index(('r', last_r)) + 1 if last_r >= 0 else 0
                    while pos < len(order) and order[pos][0] == 'i' and order[pos][1] == last_r: pos += 1
                    order.insert(pos, key)
                cols[key].append(idx[yb])
    return [cols[k] for k in order], med

def _split_fn(n, g, ratios):
    P1, P2 = ratios[0] * n, (ratios[0] + ratios[1]) * n
    def f(p):
        if p < P1 - g: return 'train'
        if P1 + g <= p < P2 - g: return 'val'
        if p >= P2 + g: return 'test'
        return None
    return f

def _opt_positional(runs, N, nomL, max_deficit, ratios):
    Nn = max(N, nomL)
    keep = {b: r for b, r in runs.items() if len(r) >= N - max_deficit}
    if not keep:
        return None
    D = Nn - min(len(r) for r in keep.values())
    g = D // 2 + 1 if D > 0 else 0
    f = _split_fn(Nn, g, ratios)
    out, dropped = {}, 0
    for b, r in runs.items():
        for p, i in enumerate(r):
            if b in keep:
                out[i] = (f(p), f'p{p}')
            else:
                out[i] = (None, None)
                dropped += 1
    return dict(method='positional', g=g, assign=out, dropped_blocks=dropped)


def _opt_attack(runs, A, rel_thr, ratios):
    if len(runs) < 2:
        return None
    ref_b = max(runs, key=lambda b: len(runs[b]))
    ref = A[runs[ref_b]]
    if np.sum(~np.isnan(ref)) < 5:
        return None
    med = {b: _align(ref, A[r])[1] for b, r in runs.items() if b != ref_b}
    good = [ref_b] + [b for b, m in med.items() if np.isfinite(m) and m <= rel_thr]
    if len(good) < 2:
        return None
    cols, _ = _columns({b: runs[b] for b in good}, A)
    ncol = len(cols)
    f = _split_fn(ncol, 2, ratios)
    P1, P2 = ratios[0] * ncol, (ratios[0] + ratios[1]) * ncol
    out = {i: (None, None) for b, r in runs.items() if b not in good for i in r}
    dropped = len(out)
    for c, files in enumerate(cols):
        vals = [A[j] for j in files if not np.isnan(A[j])]
        ref_a = A[files[0]] if files else np.nan
        off = np.nanmedian([v - ref_a for v in vals]) if vals and not np.isnan(ref_a) else 0.0
        for i in files:
            sp = f(c)
            if sp is not None and min(abs(c - P1), abs(c - P2)) <= 3:
                if np.isnan(A[i]) or np.isnan(ref_a) or abs(A[i] - ref_a - off) > 2 * rel_thr:
                    sp = None
            out[i] = (sp, f'c{c}')
    return dict(method='aligned', g=2, assign=out, dropped_blocks=dropped)


def assign_folder(recs, nominal, ratios=(0.6, 0.2, 0.2), max_deficit=2, rel_thr=3.0, early_ms=200.0):
    recs = sorted(recs); n = len(recs)
    Lz = np.array([r[1] for r in recs]); A = np.array([r[2] for r in recs], float)
    A[(A >= early_ms) | (A > Lz - 40)] = np.nan
    starts = [0] + [i for i in range(1, n) if Lz[i] > Lz[i - 1]]; ends = starts[1:] + [n]
    split = [None] * n; key = [None] * n; info = {}
    for L in sorted(set(Lz.tolist())):
        runs = {b: [i for i in range(s, e) if Lz[i] == L] for b, (s, e) in enumerate(zip(starts, ends))}
        runs = {b: r for b, r in runs.items() if r}
        N = max(len(r) for r in runs.values())
        if L not in nominal or nominal.get(L, 0) == 0 or N < 5:
            info[L] = ('dropped', 0, 0, sum(len(r) for r in runs.values())); continue
        opts = [o for o in (_opt_positional(runs, N, nominal[L], max_deficit, ratios), _opt_attack(runs, A, rel_thr, ratios)) if o]
        if not opts:
            info[L] = ('dropped', 0, 0, sum(len(r) for r in runs.values())); continue
        for o in opts:
            o['kept'] = sum(1 for sp, _ in o['assign'].values() if sp)
        best = max(opts, key=lambda o: (o['kept'], o['method'] == 'positional'))
        for i, (sp, k) in best['assign'].items():
            split[i] = sp
            key[i] = f'{L:g}:{k}' if k else None
        info[L] = (best['method'], best['g'], best['kept'], best['dropped_blocks'])
    return recs, split, key, info, len(starts)


def nominal_lengths(folders):
    from collections import Counter as _C
    modes = {}
    for d, recs in folders.items():
        recs = sorted(recs); Lz = np.array([r[1] for r in recs]); n = len(recs)
        starts = [0] + [i for i in range(1, n) if Lz[i] > Lz[i - 1]]
        cnt = defaultdict(list)
        for s, e in zip(starts, starts[1:] + [n]):
            for L in (250.0, 500.0, 1000.0):
                v = int(np.sum(Lz[s:e] == L))
                if v:
                    cnt[L].append(v)
        modes[d] = {L: _C(v).most_common(1)[0][0] for L, v in cnt.items()}
    fam_of = {d: m.get(1000.0, 0) for d, m in modes.items()}
    nom = {}
    for d in folders:
        same = [x for x in folders if fam_of[x] == fam_of[d]]
        nom[d] = {L: max(modes[x].get(L, 0) for x in same) for L in (250.0, 500.0, 1000.0)}
    return nom


def crop50(y, onset, preroll):
    s = max(0, onset - preroll)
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


def augment(x, op, rng, snr_db):
    if op == "gain":
        g = rng.uniform(-3, 3)
        return peak_norm(x * 10 ** (g / 20), peak=min(0.99, 0.99 * 10 ** (g / 20))), f"{g:+.2f}dB"
    if op == "noise":
        p = np.mean(x.astype(np.float64) ** 2)
        n = rng.standard_normal(len(x)) * np.sqrt(p / 10 ** (snr_db / 10)) if p > 0 else rng.standard_normal(len(x)) * 1e-4
        return peak_norm(x + n.astype(np.float32)), f"snr{snr_db:g}dB"
    return peak_norm(band_emphasis(x)), "band300-3000+2dB"


def mix(a, b, rng):
    g = rng.uniform(-6, 6)
    off = int(rng.uniform(0, 3) * SR / 1000)
    bb = np.zeros_like(b)
    bb[off:] = b[:len(b) - off] if off else b
    return peak_norm(a + bb * 10 ** (g / 20)), g, off * 1000 / SR


def pick(pool, k, rng):
    if len(pool) <= k:
        return list(pool)
    by = defaultdict(list)
    for p in pool:
        by[os.path.basename(os.path.dirname(p))].append(p)
    for d in by:
        by[d] = rng.permutation(by[d]).tolist()
    out = []
    while len(out) < k:
        for d in sorted(by):
            if by[d] and len(out) < k:
                out.append(by[d].pop())
    return out


def main():
    global ATTACK_WINDOW_MS
    ap = argparse.ArgumentParser()
    ap.add_argument("--zenodo-root", required=True)
    ap.add_argument("--out", default="partition")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--per-class", type=int, default=2000)
    ap.add_argument("--ratios", type=float, nargs=3, default=[0.6, 0.2, 0.2])
    ap.add_argument("--preroll-ms", type=float, default=2.0)
    ap.add_argument("--attack-window-ms", type=float, default=200.0)
    ap.add_argument("--silence-db", type=float, default=-45.0)
    ap.add_argument("--max-deficit", type=int, default=2)
    ap.add_argument("--rel-thr", type=float, default=3.0)
    ap.add_argument("--noise-snr", type=float, default=25.0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    ATTACK_WINDOW_MS = a.attack_window_ms
    root = os.path.expanduser(a.zenodo_root)
    dirs = {}
    for dp, ds, fs in os.walk(root):
        if any(f.lower().endswith(".wav") for f in fs):
            dirs[os.path.basename(dp)] = dp
    used = {d: p for d, p in dirs.items() if d in SINGLE_DIRS or d in COMBO_DIRS}
    missing = sorted((set(SINGLE_DIRS) | set(COMBO_DIRS)) - set(dirs))
    if missing:
        stop(f"folders not found under {root}: {', '.join(missing)}")
    if not a.dry_run and os.path.isdir(a.out):
        old = [f for f in os.listdir(a.out) if f.lower().endswith(".wav")]
        if old and not a.overwrite:
            sys.exit(f"{a.out} holds wav files, use --overwrite to rebuild")
        if old:
            for f in old:
                os.remove(os.path.join(a.out, f))
            for f in ("manifest.csv", "split.json"):
                q = os.path.join(a.out, "meta", f)
                if os.path.exists(q):
                    os.remove(q)
    rng = np.random.default_rng(a.seed)
    meta_dir = os.path.join(a.out, "meta")
    os.makedirs(meta_dir, exist_ok=True)
    files = []
    for d, p in sorted(used.items()):
        for f in os.listdir(p):
            if f.lower().endswith(".wav"):
                m = re.search(r"(\d+)\.wav$", f, re.I)
                files.append((d, int(m.group(1)) if m else -1, os.path.join(p, f)))
    print(f"{len(files)} files in {len(used)} folders", flush=True)

    cache = os.path.join(meta_dir, "features_cache.npz")
    ver = f"{FEATURE_VERSION}-w{a.attack_window_ms:g}"
    feats = {}
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        if "version" in z.files and str(z["version"]) == ver:
            feats = z["feats"].item()
    todo = [f for f in files if f[2] not in feats]
    if todo:
        from multiprocessing import Pool
        t0 = time.time()
        with Pool(a.workers) as pool:
            for i, (p, ft, err) in enumerate(pool.imap_unordered(features, [f[2] for f in todo], chunksize=32)):
                if ft is not None:
                    feats[p] = ft
                else:
                    print(f"read error {p}: {err}", flush=True)
                if (i + 1) % 2000 == 0:
                    print(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        np.savez(cache, feats=np.array(feats, dtype=object), version=ver)
    files = [f for f in files if f[2] in feats]

    recs_by = defaultdict(list)
    path_of = {}
    for d, idx, p in files:
        recs_by[d].append((idx, feats[p]["n"] * 1000.0 / SR, feats[p]["onset"] * 1000.0 / SR))
        path_of[(d, idx)] = p
    nominal = nominal_lengths(recs_by)
    split_of, key_of = {}, {}
    tot = Counter()
    for d in sorted(recs_by):
        recs, split, key, _, _ = assign_folder(recs_by[d], nominal[d], tuple(a.ratios), a.max_deficit,
                                               a.rel_thr, a.attack_window_ms)
        tot.update(split)
        for (idx, _, _), s, k in zip(recs, split, key):
            p = path_of[(d, idx)]
            split_of[p] = s
            key_of[p] = f"{d}:{k}" if k else None
    print(f"partition: train {tot['train']}, val {tot['val']}, test {tot['test']}, dropped {tot[None]}", flush=True)

    single_pool = defaultdict(lambda: defaultdict(list))
    combo_pool = defaultdict(lambda: defaultdict(list))
    sil_pool = defaultdict(list)
    for d, idx, p in files:
        s = split_of.get(p)
        if s is None:
            continue
        if d in SINGLE_DIRS:
            single_pool[SINGLE_DIRS[d]][s].append(p)
        else:
            combo_pool[COMBO_DIRS[d]][s].append(p)
        v = feats[p]["sil_db"]
        if np.isfinite(v) and v <= a.silence_db:
            sil_pool[s].append(p)

    quota = {s: int(round(r * a.per_class)) for s, r in zip(SPLITS, a.ratios)}
    rows = []

    def add(file, task, code, s, kind, sources, groups):
        rows.append(dict(file=file, task=task, code=code, split=s, kind=kind, sources=sources, groups=groups))

    def name_of(p, code, prefix="zen"):
        d = os.path.basename(os.path.dirname(p)).replace("+", "-")
        m = re.search(r"(\d+)\.wav$", p, re.I)
        return f"{code}_{prefix}_{d}_{m.group(1) if m else abs(hash(p)) % 10**8}.wav"

    def choose(pool):
        ch = {s: pick(pool.get(s, []), quota[s], rng) for s in ("val", "test")}
        ch["train"] = pick(pool.get("train", []), a.per_class - len(ch["val"]) - len(ch["test"]), rng)
        return ch

    aug_n = 0
    ops = ("gain", "noise", "band")
    for code in sorted(set(SINGLE_DIRS.values()) | {"0000"}):
        pool = single_pool[code] if code != "0000" else sil_pool
        ch = choose(pool)
        kind = "original" if code != "0000" else "silence"
        prefix = "zen" if code != "0000" else "zsil"
        for s in SPLITS:
            for p in ch[s]:
                add(name_of(p, code, prefix), "single", code, s, kind, p, key_of[p])
        need = a.per_class - sum(len(v) for v in ch.values())
        src = ch["train"]
        for k in range(max(0, need)):
            if not src:
                print(f"{code}: no training recordings to augment", flush=True)
                break
            p = src[k % len(src)]
            op = ops[k % 3]
            add(f"{code}_zaug_{aug_n:05d}_{op}.wav", "single", code, "train", f"aug:{op}", p, key_of[p])
            aug_n += 1
    syn_n = 0
    for code in sorted(COMBO_PARTS):
        pool = combo_pool.get(code, {})
        n_real = sum(len(v) for v in pool.values())
        if n_real:
            ch = choose(pool)
            for s in SPLITS:
                for p in ch[s]:
                    add(name_of(p, code), "multi", code, s, "real", p, key_of[p])
            want = {"train": a.per_class - sum(len(v) for v in ch.values()), "val": 0, "test": 0}
        else:
            want = {"train": a.per_class - quota["val"] - quota["test"], "val": quota["val"], "test": quota["test"]}
        ca, cb = COMBO_PARTS[code]
        for s in SPLITS:
            A_, B_ = single_pool[ca][s], single_pool[cb][s]
            if want[s] and (not A_ or not B_):
                print(f"{code} {s}: no recordings to mix ({ca}: {len(A_)}, {cb}: {len(B_)})", flush=True)
                continue
            for k in range(max(0, want[s])):
                pa, pb = A_[rng.integers(len(A_))], B_[rng.integers(len(B_))]
                add(f"{code}_zsyn_{s}_{syn_n:05d}.wav", "multi", code, s, "synth", f"{pa}|{pb}",
                    f"{key_of[pa]}|{key_of[pb]}")
                syn_n += 1

    gsplit = defaultdict(set)
    for r in rows:
        for g in r["groups"].split("|"):
            gsplit[g].add(r["split"])
    leak = {g: s for g, s in gsplit.items() if len(s) > 1}
    names = Counter(r["file"] for r in rows)
    dup = [n for n, c in names.items() if c > 1]

    with open(os.path.join(meta_dir, "groups.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "key", "onset_ms", "length_ms", "split"])
        for d, idx, p in files:
            w.writerow([os.path.relpath(p, root), key_of.get(p) or "", f"{feats[p]['onset'] * 1000 / SR:.2f}",
                        f"{feats[p]['n'] * 1000 / SR:.1f}", split_of.get(p) or ""])
    if leak or dup:
        sys.exit(f"position keys in two partitions: {len(leak)}, duplicate names: {len(dup)}")
    if a.dry_run:
        print(f"{len(rows)} rows planned, no audio written")
        return

    import soundfile as sf
    pre = int(round(a.preroll_ms * SR / 1000))
    print(f"writing {len(rows)} files to {a.out}", flush=True)
    cache_y = {}

    def get(p):
        if p not in cache_y:
            y = load(p)
            cache_y[p] = (y, attack_index(y))
        return cache_y[p]

    def silence_window(y, on):
        e = max(0, on - int(0.005 * SR))
        x = y[max(0, e - N50):e].astype(np.float32)
        return np.pad(x, (N50 - len(x), 0)) if len(x) < N50 else x

    out_rows = []
    for i, r in enumerate(rows):
        kind = r["kind"]
        extra = {}
        if kind in ("original", "real"):
            y, on = get(r["sources"])
            x = peak_norm(crop50(y, on, pre))
            extra = dict(onset_ms=f"{on * 1000 / SR:.2f}")
        elif kind == "silence":
            y, on = get(r["sources"])
            x = silence_window(y, on)
            extra = dict(onset_ms=f"{on * 1000 / SR:.2f}", window="50 ms ending 5 ms before the attack")
        elif kind.startswith("aug:"):
            y, on = get(r["sources"])
            base = peak_norm(crop50(y, on, pre)) if r["code"] != "0000" else silence_window(y, on)
            x, prm = augment(base, kind.split(":")[1], rng, a.noise_snr)
            extra = dict(aug_param=prm)
        else:
            pa, pb = r["sources"].split("|")
            ya, oa = get(pa)
            yb, ob = get(pb)
            x, g, off = mix(peak_norm(crop50(ya, oa, pre)), peak_norm(crop50(yb, ob, pre)), rng)
            extra = dict(mix_gain_db=f"{g:+.2f}", mix_offset_ms=f"{off:.2f}")
        sf.write(os.path.join(a.out, r["file"]), x, SR, subtype="PCM_16")
        rr = dict(r)
        rr["sources"] = "|".join(os.path.relpath(p, root) for p in r["sources"].split("|"))
        rr.update(extra)
        out_rows.append(rr)
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(rows)}", flush=True)
            cache_y.clear()

    fields = ["file", "task", "code", "split", "kind", "sources", "groups", "onset_ms", "window",
              "aug_param", "mix_gain_db", "mix_offset_ms"]
    with open(os.path.join(meta_dir, "manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(out_rows)
    split = {r["file"]: r["split"] for r in out_rows}
    with open(os.path.join(meta_dir, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": {"seed": a.seed, "ratios": a.ratios, "per_class": a.per_class,
                            "preroll_ms": a.preroll_ms, "attack_window_ms": a.attack_window_ms,
                            "silence_db": a.silence_db, "max_deficit": a.max_deficit, "rel_thr": a.rel_thr,
                            "source": "Zenodo 29kSamplesDrumsDataset (10.5281/zenodo.4958592, CC BY 4.0)",
                            "n_files": len(split)},
                   "split": split}, f, ensure_ascii=False)
    print(f"done: {len(out_rows)} wav files, meta/manifest.csv, meta/groups.csv, meta/split.json")


if __name__ == "__main__":
    main()
