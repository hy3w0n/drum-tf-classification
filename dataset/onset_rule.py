import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt

SR = 22050

BANDS = {'LF': (25, 150), 'LM': (150, 800), 'HM': (800, 4000), 'HF': (4000, 10500)}
NB = ['BB', 'LF', 'LM', 'HM', 'HF']
LAT_MS = {'BB': 0.0, 'LF': 2.5, 'LM': 0.5, 'HM': 0.0, 'HF': 0.0}
_SOS = {}


def _sos(b, sr):
    if (b, sr) not in _SOS:
        lo, hi = BANDS[b]
        hi = min(hi, 0.45 * sr)
        _SOS[(b, sr)] = butter(4, [lo / (sr / 2), hi / (sr / 2)], btype='band', output='sos')
    return _SOS[(b, sr)]


def _mean(c, a, e, n):
    a = np.clip(a, 0, n); e = np.clip(e, 0, n)
    return (c[e] - c[a]) / np.maximum(e - a, 1)


def prepare(y, sr, ctx=None):
    y = np.asarray(y, np.float64)
    nc = 0 if ctx is None else len(ctx)
    z = y if ctx is None else np.r_[np.asarray(ctx, np.float64), y]
    sig = {'BB': z}
    for b in BANDS:
        sig[b] = sosfilt(_sos(b, sr), z)
    return z, nc, sig


def steps(sig, sr, F_ms=10.0, P_ms=15.0, g_ms=1.0, min_hist_ms=2.0, warm_ms=12.0, nc=0):
    ms = sr / 1000.0
    F, P, g, mh = int(F_ms * ms), int(P_ms * ms), int(g_ms * ms), int(min_hist_ms * ms)
    n = len(sig['BB']); i = np.arange(n)
    S, share, post = {}, {}, {}
    for b in NB:
        c = np.cumsum(np.r_[0.0, sig[b] ** 2])
        f = _mean(c, i + g, i + g + F, n)
        a = np.maximum(i - g - P, 0); e = i - g
        p = _mean(c, a, e, n)
        s = 10 * np.log10((f + 1e-14) / (p + 1e-14))
        s[(e - a) < mh] = np.nan
        if b != 'BB' and nc == 0:
            s[:int(warm_ms * ms)] = np.nan
        S[b] = s; post[b] = f
    for b in NB:
        share[b] = 10 * np.log10((post[b] + 1e-14) / (post['BB'] + 1e-14))
    return S, share, post


def env1(x, sr):
    return 10 * np.log10(uniform_filter1d(x * x, size=max(1, int(sr / 1000)), mode='constant') + 1e-14)


def band_start(x, c, sr, smooth_ms=3.0):
    ms = sr / 1000.0
    L = env1(x, sr); n = len(L)
    Ls = 10 * np.log10(uniform_filter1d(x * x, size=max(1, int(smooth_ms * sr / 1000)), mode='constant') + 1e-14)
    a, e = max(0, c - int(30 * ms)), max(0, c - int(8 * ms))
    if e - a < int(3 * ms):
        a, e = 0, max(0, c - int(1 * ms))
    Bm = float(np.percentile(L[a:e], 75) + 3.0) if e - a >= int(1 * ms) else -140.0
    p0, p1 = max(0, c - int(4 * ms)), min(n, c + int(15 * ms))
    if p1 <= p0:
        return None
    tp = p0 + int(np.argmax(L[p0:p1])); Lp = float(L[tp])
    thr = max(Bm, Lp - 30.0)
    if Lp < thr + 3.0:
        return None
    t, lo = tp, max(0, c - int(15 * ms))
    while t > lo and Ls[t - 1] > thr:
        t -= 1
    return t


def extend_back(sig, share, on_i, sr, bands=('HF', 'HM'), max_ms=15.0, min_rise=3.0, sustain=2.0, share_db=-20.0, peak_rel=-20.0):
    ms = sr / 1000.0
    best = on_i
    d3, s3 = int(3 * ms), int(3 * ms)
    for b in bands:
        if share[b][on_i] < share_db:
            continue
        x = sig[b]
        Ls = 10 * np.log10(uniform_filter1d(x * x, size=s3, mode='constant') + 1e-14)
        pk = float(Ls[on_i:on_i + int(15 * ms)].max()) if on_i < len(Ls) else -140.0
        lo = max(int(10 * ms), on_i - int(max_ms * ms))
        for t in range(lo, max(lo, on_i - int(2 * ms))):
            pre = float(np.median(Ls[t - int(10 * ms):t - int(1 * ms)]))
            if Ls[t + d3] - Ls[t] < min_rise or Ls[t + d3] < pk + peak_rel:
                continue
            if np.all(Ls[t + int(2 * ms):on_i] >= pre + sustain):
                best = min(best, t)
                break
    return best


def _detect_core(y, sr=SR, ctx=None, search_ms=200.0, min_step=5.0, share_db=-20.0, gate_bb=3.0, lf_step=15.0, lf_share=-16.0,
                 lm_step=12.0, lm_share=-8.0, min_score=15.0, sig_db=-15.0, main_db=8.0, tie_db=3.0, cap_db=25.0, coin_share_db=-30.0,
                 guard_ms=30.0, pre_ms=10.0, pre_rel_db=-15.0, start_db=-3.0, decay_db=-4.0, lm_decay_db=-8.0, vis_db=6.0):
    ms = sr / 1000.0
    z, nc, sig = prepare(y, sr, ctx)
    S, share, post = steps(sig, sr, nc=nc)
    lim = nc + min(len(y), int(search_ms * ms))
    s0 = max(0, nc - int(pre_ms * ms)) if ctx is not None else 0
    M = np.full(len(z), -99.0)
    Mb = {}
    for b in NB:
        s = np.nan_to_num(S[b], nan=-99.0)
        if b != 'BB':
            s = np.where(share[b] >= share_db, s, -99.0)
        Mb[b] = s
        M = np.maximum(M, s)
    seg = M[s0:lim]
    k = int(4 * ms)
    peak_pos = set()
    for arr in [seg] + [Mb[b][s0:lim] for b in NB]:
        mxb = maximum_filter1d(arr, size=2 * k + 1, mode='nearest')
        peak_pos.update(np.nonzero((arr == mxb) & (arr >= min_step))[0].tolist())
    keep = []
    for p in sorted(peak_pos):
        if not keep or p - keep[-1] > k:
            keep.append(p)
    cands = []
    for p in keep:
        c = s0 + p; w0, w1 = max(0, c - k), c + k + 1
        f = {b: float(np.max(np.nan_to_num(S[b][w0:w1], nan=-99))) for b in NB}
        sh = {b: float(share[b][c]) for b in NB}
        coin = sum(min(cap_db, max(0.0, f[b])) for b in NB if b == 'BB' or sh[b] >= coin_share_db)
        valid = ((f['BB'] >= gate_bb) or (f['LF'] >= 12.0 and sh['LF'] >= -10.0)
                 or (f['LF'] >= lf_step and sh['LF'] >= lf_share) or (f['LM'] >= lm_step and sh['LM'] >= lm_share))
        cands.append(dict(i=c, t=(c - nc) / ms, m=float(seg[p]), valid=valid, f=f, sh=sh, coin=float(coin)))
    e2 = uniform_filter1d(z ** 2, size=int(2 * ms), mode='constant')
    start_rel = 10 * np.log10((e2[nc:nc + int(12 * ms)].max() + 1e-14) / (e2[nc:lim].max() + 1e-14))
    decay = 10 * np.log10((e2[nc + int(80 * ms):nc + int(120 * ms)].mean() + 1e-14) / (e2[nc:nc + int(5 * ms)].mean() + 1e-14))
    lm2 = uniform_filter1d(sig['LM'] ** 2, size=int(2 * ms), mode='constant')
    lm_decay = 10 * np.log10((lm2[nc + int(80 * ms):nc + int(120 * ms)].mean() + 1e-14) /
                             (lm2[nc + int(3 * ms):nc + int(12 * ms)].mean() + 1e-14))
    LBB2 = 10 * np.log10(e2 + 1e-14)
    end_i = min(len(z), lim + int(15 * ms))
    Lmax = float(LBB2[nc:end_i].max()); t_max = (int(np.argmax(LBB2[nc:end_i]))) / ms
    for c in cands:
        c['pk'] = float(LBB2[c['i']:min(len(z), c['i'] + int(15 * ms))].max()) - Lmax
    val = [c for c in cands if c['valid'] and c['pk'] >= sig_db]
    starts_here = (ctx is None) and (start_rel >= start_db) and (decay <= decay_db or lm_decay <= lm_decay_db)
    info = dict(n_cand=len(cands))
    if not val:
        early_peak = (ctx is None) and (t_max <= 25.0) and (decay <= decay_db or lm_decay <= lm_decay_db)
        st = starts_here or early_peak
        return dict(onset_ms=0.0 if st else np.nan, kind='start' if st else 'none', **info)
    pk_max = max(c['pk'] for c in val)
    main = [c for c in val if c['pk'] >= pk_max - main_db]
    best = max(c['coin'] for c in main)
    near = [c for c in main if c['coin'] >= best - tie_db]
    top = max(near, key=lambda c: (c['pk'], c['coin']))
    if top['coin'] < min_score:
        return dict(onset_ms=0.0 if starts_here else np.nan, kind='start' if starts_here else 'none', **info)
    if starts_here and top['f']['BB'] < 10.0:
        return dict(onset_ms=0.0, kind='start', **info)
    LBB = env1(sig['BB'], sr)
    top_pk = float(LBB[top['i']:top['i'] + int(15 * ms)].max())

    def own_level(c):
        e = max(c['i'] + 1, top['i'] - int(1 * ms))
        return float(LBB[c['i']:e].max()) if e > c['i'] else -140.0
    pre = [c for c in val if c['i'] < top['i'] and (top['i'] - c['i']) <= int(guard_ms * ms)
           and c['f']['BB'] >= gate_bb and own_level(c) >= top_pk + pre_rel_db]
    ch = min(pre, key=lambda c: c['i']) if pre else top
    bands = [b for b in ['BB', 'HF', 'HM', 'LM', 'LF'] if ch['f'][b] >= vis_db and (b == 'BB' or ch['sh'][b] >= share_db)]
    if ch['f']['LF'] >= vis_db and ch['sh']['LF'] >= lf_share and 'LF' not in bands:
        bands.append('LF')
    if not bands:
        bands = [max(['BB', 'HF', 'HM', 'LM', 'LF'], key=lambda b: ch['f'][b])]
    starts = {}
    for b in bands:
        t = band_start(sig[b], ch['i'], sr)
        if t is not None:
            starts[b] = (t - nc) / ms - 0.5 - LAT_MS[b]
    if not starts:
        on, tb = ch['t'], ''
    else:
        tb = min(starts, key=lambda b: starts[b]); on = starts[tb]
        on = max(on, ch['t'] - 15.0)
    on_i = int(round(nc + on * ms))
    if 0 < on_i < len(z):
        e_i = extend_back(sig, share, on_i, sr)
        if e_i < on_i:
            on, tb = (e_i - nc) / ms, tb + '+ext'
    return dict(onset_ms=max(on, -nc / ms), kind='attack', band=tb, **info)


def detect(y, sr=SR, ctx=None, tail_ms=10.0, preroll_ms=2.0):
    o = _detect_core(y, sr=sr, ctx=ctx)
    if o['kind'] == 'attack' and o['onset_ms'] < 0:
        o['kind'] = 'boundary' if o['onset_ms'] >= -tail_ms else 'tail'
    if o['kind'] == 'attack':
        o['seg_start_ms'] = max(0.0, o['onset_ms'] - preroll_ms)
    elif o['kind'] in ('boundary', 'start'):
        o['seg_start_ms'] = 0.0
    else:
        o['seg_start_ms'] = float('nan')
    return o


BASE_CTX_MS = 100.0
EXT_CTX_MS = 150.0
EXT_PRE_MS = 95.0
RISE_MIN_DB = 12.0


def rise_db(z, i, sr=SR):
    ms = sr / 1000.0
    a, b, e = i - int(25 * ms), i - int(3 * ms), i + int(15 * ms)
    if a < 0 or e > len(z):
        return float('nan')
    L = env1(np.asarray(z, np.float64), sr)
    return float(L[i:e].max() - np.median(L[a:b]))


def detect_full(y, sr=SR, ctx_long=None, preroll_ms=2.0):
    ms = sr / 1000.0
    nan = float('nan')
    if ctx_long is None:
        o = detect(y, sr=sr, ctx=None, preroll_ms=preroll_ms)
        out = dict(o, base_kind=o['kind'], ext='', ext_onset_ms=nan, rise_db=nan)
        out['seg_start_ms'] = max(0.0, o['onset_ms'] - preroll_ms) if o['kind'] == 'attack' else 0.0
        return out
    ctx_long = np.asarray(ctx_long, np.float64)
    base = detect(y, sr=sr, ctx=ctx_long[-int(round(BASE_CTX_MS * ms)):], preroll_ms=preroll_ms)
    out = dict(base, base_kind=base['kind'], ext='', ext_onset_ms=nan, rise_db=nan)
    if base['kind'] in ('attack', 'boundary', 'tail'):
        out['seg_start_ms'] = base['onset_ms'] - preroll_ms
        return out
    out['seg_start_ms'] = 0.0
    if base['kind'] != 'none':
        return out
    e = _detect_core(y, sr=sr, ctx=ctx_long, pre_ms=EXT_PRE_MS)
    on = float(e.get('onset_ms', nan))
    if e['kind'] != 'attack' or not (on < 0.0) or on < -(len(ctx_long) / ms) + 26.0:
        out['ext'] = 'nothing'
        return out
    nc = len(ctx_long)
    r = rise_db(np.r_[ctx_long, np.asarray(y, np.float64)], int(round(nc + on * ms)), sr)
    out.update(ext_onset_ms=on, rise_db=r)
    if not (r >= RISE_MIN_DB):
        out['ext'] = 'weak'
        return out
    out.update(kind='prev', onset_ms=on, seg_start_ms=on - preroll_ms, band=e.get('band', ''), ext='found')
    return out
