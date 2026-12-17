import numpy as np
import librosa
import pywt
import cv2

NATIVE_SR = 22050
NATIVE_SHAPE = (128, 1024)
CROP_MS = 50.0

CQT_FMIN = 60.0
CQT_BINS_PER_OCTAVE = 16
CQT_N_BINS = 128


def cqt_band(sr, fmin=CQT_FMIN, bins_per_octave=CQT_BINS_PER_OCTAVE, n_bins=CQT_N_BINS):
    import math
    fmax = fmin * 2 ** ((n_bins - 1) / bins_per_octave)
    if fmax >= sr / 2 * 0.98:
        bins_per_octave = math.ceil((n_bins - 1) / math.log2(sr / 2 * 0.97 / fmin))
        fmax = fmin * 2 ** ((n_bins - 1) / bins_per_octave)
    return fmin, fmax, bins_per_octave


def _to_unit(spec):
    spec = spec.astype(np.float32)
    lo, hi = spec.min(), spec.max()
    return (spec - lo) / (hi - lo) if hi > lo else np.zeros_like(spec)


def _fit_native(spec, shape=NATIVE_SHAPE):
    F, T = shape
    spec = spec[:F, :T]
    if spec.shape[0] < F:
        spec = np.pad(spec, ((0, F - spec.shape[0]), (0, 0)), mode="edge")
    if spec.shape[1] < T:
        spec = np.pad(spec, ((0, 0), (0, T - spec.shape[1])), mode="edge")
    return spec


def native_stft(y, sr=NATIVE_SR, n_fft=256, hop_length=1):
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
                            window="hann", center=True))
    return _to_unit(librosa.amplitude_to_db(_fit_native(S), ref=np.max))


def native_cwt(y, sr=NATIVE_SR, scales=128, wavelet="morl"):
    coef, _ = pywt.cwt(y, np.arange(1, scales + 1), wavelet)
    return _to_unit(librosa.amplitude_to_db(_fit_native(np.abs(coef)), ref=np.max))


def native_cqt(y, sr=NATIVE_SR, fmin=CQT_FMIN, n_bins=128, hop_length=1):
    fmin, fmax, bpo = cqt_band(sr, fmin=fmin, bins_per_octave=CQT_BINS_PER_OCTAVE, n_bins=n_bins)
    C = np.abs(librosa.pseudo_cqt(y, sr=sr, hop_length=hop_length, fmin=fmin,
                                  bins_per_octave=bpo, n_bins=n_bins))
    return _to_unit(librosa.amplitude_to_db(_fit_native(C), ref=np.max))


MEL_WIN = 512
MEL_NFFT = 1024
CWTLOG_SCALES = (2.0, 128.0)
HIPOOL_EDGE_HZ = 5000.0
HIPOOL_BANDS = 2


def native_mel(y, sr=NATIVE_SR, n_mels=128, win_length=MEL_WIN, n_fft=MEL_NFFT, hop_length=1,
               fmin=0.0, fmax=None):
    P = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                            window="hann", center=True)) ** 2
    M = librosa.feature.melspectrogram(S=P, sr=sr, n_fft=n_fft, n_mels=n_mels,
                                       fmin=fmin, fmax=fmax or sr / 2.0)
    return _to_unit(librosa.power_to_db(_fit_native(M), ref=np.max))


def cwtlog_scales(n=128, smin=CWTLOG_SCALES[0], smax=CWTLOG_SCALES[1]):
    return np.geomspace(smin, smax, n)


def native_cwtlog(y, sr=NATIVE_SR, n_scales=128, wavelet="morl"):
    coef, _ = pywt.cwt(y, cwtlog_scales(n_scales), wavelet)
    return _to_unit(librosa.amplitude_to_db(_fit_native(np.abs(coef)), ref=np.max))


def hipool_bands(sr=NATIVE_SR, n_fft=256, n_rows=128, edge_hz=HIPOOL_EDGE_HZ, n_bands=HIPOOL_BANDS):
    freqs = np.arange(n_rows) * sr / n_fft
    edges = np.geomspace(edge_hz, sr / 2.0, n_bands + 1)
    groups = []
    for b in range(n_bands):
        hi = edges[b + 1] if b < n_bands - 1 else np.inf
        groups.append(np.where((freqs >= edges[b]) & (freqs < hi))[0])
    return groups


def native_stft_hipool(y, sr=NATIVE_SR, n_fft=256, hop_length=1):
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
                            window="hann", center=True))
    S = np.array(_fit_native(S))
    for rows in hipool_bands(sr, n_fft, S.shape[0]):
        if len(rows):
            S[rows] = S[rows].mean(axis=0, keepdims=True)
    return _to_unit(librosa.amplitude_to_db(S, ref=np.max))


CQT_SHORT_MAX_FILTER_S = 0.05


def cqt_short_band(sr=NATIVE_SR, bins_per_octave=CQT_BINS_PER_OCTAVE, max_filter_s=CQT_SHORT_MAX_FILTER_S):
    Q = 1.0 / (2.0 ** (1.0 / bins_per_octave) - 1.0)
    fmin = Q / max_filter_s
    n_bins = int(np.floor(bins_per_octave * np.log2(0.97 * sr / 2.0 / fmin))) + 1
    fmax = fmin * 2.0 ** ((n_bins - 1) / bins_per_octave)
    return fmin, fmax, n_bins, Q


def native_cqt_short(y, sr=NATIVE_SR, hop_length=1, bins_per_octave=CQT_BINS_PER_OCTAVE,
                     max_filter_s=CQT_SHORT_MAX_FILTER_S, n_rows=NATIVE_SHAPE[0]):
    fmin, fmax, n_bins, Q = cqt_short_band(sr, bins_per_octave, max_filter_s)
    C = np.abs(librosa.pseudo_cqt(y, sr=sr, hop_length=hop_length, fmin=fmin,
                                  bins_per_octave=bins_per_octave, n_bins=n_bins))
    C = cv2.resize(C.astype(np.float32), (C.shape[1], n_rows), interpolation=cv2.INTER_LINEAR)
    return _to_unit(librosa.amplitude_to_db(_fit_native(C), ref=np.max))


def native_stft512(y, sr=NATIVE_SR, n_fft=MEL_NFFT, win_length=MEL_WIN, hop_length=1, n_rows=NATIVE_SHAPE[0]):
    P = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=win_length,
                            window="hann", center=True)) ** 2
    rows = np.array_split(np.arange(P.shape[0]), n_rows)
    B = np.stack([P[r].mean(axis=0) for r in rows])
    return _to_unit(librosa.power_to_db(_fit_native(B), ref=np.max))


CWT_MORLET_FC = 0.8125
CWT_BAND_SCALES = (2, 128)


def cwt_band_hz(sr=NATIVE_SR, scales=CWT_BAND_SCALES, fc=CWT_MORLET_FC):
    return fc * sr / max(scales), fc * sr / min(scales)


def stft_band_rows(sr=NATIVE_SR, n_fft=256, n_rows=NATIVE_SHAPE[0], band=None):
    lo, hi = cwt_band_hz(sr) if band is None else band
    f = np.arange(n_rows) * sr / n_fft
    return np.nonzero((f >= lo - 1e-6) & (f <= hi + 1e-6))[0]


def native_stft_band(y, sr=NATIVE_SR, n_fft=256, hop_length=1):
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
                            window="hann", center=True))
    S = np.asarray(_fit_native(S))
    rows = stft_band_rows(sr, n_fft, S.shape[0])
    out = np.zeros(S.shape, np.float32)
    out[rows] = _to_unit(librosa.amplitude_to_db(S[rows], ref=np.max))
    return out


def native_stft_reflect(y, sr=NATIVE_SR, n_fft=256, hop_length=1):
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length, win_length=n_fft,
                            window="hann", center=True, pad_mode="reflect"))
    return _to_unit(librosa.amplitude_to_db(_fit_native(S), ref=np.max))


NATIVE_TRANSFORMS = {"stft": native_stft, "cwt": native_cwt, "cqt": native_cqt,
                     "mel": native_mel, "cwtlog": native_cwtlog, "stft_hipool": native_stft_hipool,
                     "cqt_short": native_cqt_short, "stft512": native_stft512,
                     "stft_band": native_stft_band, "stft_reflect": native_stft_reflect}


def load_image(path, transform_name):
    y, _ = librosa.load(path, sr=NATIVE_SR)
    n = int(CROP_MS / 1000.0 * NATIVE_SR)
    y = y[:n]
    if len(y) < n:
        y = np.pad(y, (0, n - len(y)), mode="constant")
    m = NATIVE_TRANSFORMS[transform_name](y, sr=NATIVE_SR)
    return np.clip(np.rint(m * 255.0), 0, 255).astype(np.uint8)
