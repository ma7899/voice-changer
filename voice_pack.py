"""Offline character voice-pack preparation (numpy/scipy only).

A voice pack holds everything the live engines need for one character so that
nothing expensive is computed while you talk:

    voice_packs/<game>/<character_id>/
        manifest.json          sources (content hashes), versions, segments, analysis
        reference.wav          cleaned, loudness-normalised 16 kHz reference speech
        preview.wav            short original-voice excerpt for A/B previews
        effects.json           hybrid post-neural DSP profile (+ reasons)
        speaker_meanvc2.npy    256-d MeanVC2 speaker embedding (written by meanvc_worker)
        validation.json        checks and their results

Everything here is deterministic; any change to the source audio, PACK_VERSION
or the speaker-model hash makes `is_current()` return False.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.signal import lfilter, resample_poly

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("VOICE_MORPH_PACKS") or HERE / "voice_packs")
PACK_VERSION = 3
SR = 16000
TARGET_LUFS = -20.0
MIN_SPEECH_S = 2.0
TARGET_SPEECH_S = 10.0


def pack_dir(game: str, character_id: str) -> Path:
    return ROOT / game / character_id


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ----------------------------------------------------------------------------- audio basics
def to_mono16k(data: np.ndarray, rate: int) -> np.ndarray:
    x = np.asarray(data, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if rate != SR:
        g = math.gcd(int(rate), SR)
        x = resample_poly(x, SR // g, int(rate) // g)
    x = x - np.mean(x) if x.size else x
    return x.astype(np.float32)


def frames_db(x: np.ndarray, frame: int = 320, hop: int = 160) -> np.ndarray:
    if len(x) < frame:
        return np.array([20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)]) if len(x) else np.zeros(0)
    idx = np.arange(0, len(x) - frame + 1, hop)[:, None] + np.arange(frame)[None, :]
    rms = np.sqrt(np.mean(x[idx].astype(np.float64) ** 2, axis=1))
    return 20 * np.log10(rms + 1e-9)


def speech_segments(x: np.ndarray, min_dur: float = 0.3, gap: float = 0.15, pad: float = 0.05):
    """Energy-based speech activity: [(start, end)] in samples."""
    db = frames_db(x)
    if not db.size:
        return []
    floor = np.percentile(db, 10)
    thresh = max(db.max() - 35.0, floor + 8.0, -60.0)
    active = db > thresh
    segs, start = [], None
    for i, a in enumerate(np.append(active, False)):
        if a and start is None:
            start = i
        elif not a and start is not None:
            segs.append([start * 160, i * 160 + 320])
            start = None
    merged = []
    for s, e in segs:
        if merged and s - merged[-1][1] < gap * SR:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    p = int(pad * SR)
    return [(max(0, s - p), min(len(x), e + p)) for s, e in merged if e - s >= min_dur * SR]


def clipping_ratio(x: np.ndarray) -> float:
    """Fraction of samples sitting in flat runs (>= 3) at the waveform's extreme."""
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak < 0.5:
        return 0.0
    hot = np.abs(x) >= 0.995 * peak
    runs = np.convolve(hot.astype(np.int8), np.ones(3, dtype=np.int8), "same") >= 3
    return float(np.mean(runs))


SNR_CAP = 60.0


def snr_db(x: np.ndarray, segs) -> float:
    """Speech level over the background between lines. Digital silence (game assets) is
    ignored; with no measurable background the result is capped at SNR_CAP."""
    db = frames_db(x)
    if not db.size:
        return 0.0
    mask = np.zeros(len(db), bool)
    for s, e in segs:
        mask[s // 160:max(s // 160 + 1, (e - 320) // 160)] = True
    speech = db[mask] if mask.any() else db
    noise = db[~mask & (db > -90)]
    if len(noise) < 5:
        return SNR_CAP
    return float(min(SNR_CAP, np.median(speech) - np.median(noise)))


def tail_levels(x: np.ndarray, segs) -> list[float]:
    """Reverb proxy: level 50-250 ms after a line relative to its last 150 ms, only for
    lines followed by at least 350 ms without speech."""
    out = []
    for i, (s, e) in enumerate(segs):
        nxt = segs[i + 1][0] if i + 1 < len(segs) else len(x)
        if nxt - e < 0.35 * SR or e - s < 0.3 * SR:
            continue
        end = x[e - int(0.15 * SR):e]
        tail = x[e + int(0.05 * SR):min(nxt, e + int(0.25 * SR))]
        if len(tail) >= 0.15 * SR:
            out.append(float(20 * np.log10((np.sqrt(np.mean(tail ** 2)) + 1e-9) /
                                           (np.sqrt(np.mean(end ** 2)) + 1e-9))))
    return out


# ----------------------------------------------------------------------------- loudness
def _biquad(kind, f0, gain_db, q, fs):
    a_ = 10 ** (gain_db / 40)
    w0 = 2 * math.pi * f0 / fs
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2 * q)
    if kind == "highshelf":
        sa = math.sqrt(a_)
        b = [a_ * ((a_ + 1) + (a_ - 1) * cw + 2 * sa * alpha), -2 * a_ * ((a_ - 1) + (a_ + 1) * cw),
             a_ * ((a_ + 1) + (a_ - 1) * cw - 2 * sa * alpha)]
        a = [(a_ + 1) - (a_ - 1) * cw + 2 * sa * alpha, 2 * ((a_ - 1) - (a_ + 1) * cw),
             (a_ + 1) - (a_ - 1) * cw - 2 * sa * alpha]
    else:  # highpass
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        a = [1 + alpha, -2 * cw, 1 - alpha]
    return np.array(b) / a[0], np.array(a) / a[0]


def loudness_lufs(x: np.ndarray, fs: int = SR) -> float:
    """ITU-R BS.1770-4 integrated loudness (mono): K-weighting + absolute/relative gating."""
    if len(x) < int(0.4 * fs):
        return -70.0
    y = lfilter(*_biquad("highshelf", 1681.97, 4.0, 0.7072, fs), x.astype(np.float64))
    y = lfilter(*_biquad("highpass", 38.135, 0.0, 0.5003, fs), y)
    block, hop = int(0.4 * fs), int(0.1 * fs)
    idx = np.arange(0, len(y) - block + 1, hop)[:, None] + np.arange(block)[None, :]
    ms = np.mean(y[idx] ** 2, axis=1)
    lk = -0.691 + 10 * np.log10(ms + 1e-12)
    gated = ms[lk > -70]
    if not gated.size:
        return -70.0
    rel = -0.691 + 10 * np.log10(np.mean(gated)) - 10
    gated = ms[(lk > -70) & (lk > rel)]
    return float(-0.691 + 10 * np.log10(np.mean(gated) + 1e-12)) if gated.size else -70.0


def normalize_loudness(x: np.ndarray, target: float = TARGET_LUFS, peak: float = 0.97) -> np.ndarray:
    gain = 10 ** ((target - loudness_lufs(x)) / 20)
    y = x * gain
    m = float(np.max(np.abs(y))) if y.size else 0.0
    return (y * (peak / m) if m > peak else y).astype(np.float32)


# ----------------------------------------------------------------------------- pitch (YIN)
def yin(x: np.ndarray, fs: int = SR, fmin: float = 60.0, fmax: float = 700.0,
        window: int = 1024, hop: int = 160, threshold: float = 0.25):
    """Vectorised YIN. Returns (f0 Hz with nan for unvoiced, aperiodicity per frame)."""
    tmax = int(fs / fmin)
    tmin = max(2, int(fs / fmax))
    span = window + tmax
    if len(x) < span:
        return np.full(0, np.nan), np.zeros(0)
    idx = np.arange(0, len(x) - span + 1, hop)[:, None] + np.arange(span)[None, :]
    fr = x[idx].astype(np.float64)
    n = 1 << int(math.ceil(math.log2(span + window)))
    a = np.fft.rfft(fr[:, :window], n)
    b = np.fft.rfft(fr, n)
    r = np.fft.irfft(np.conj(a) * b, n)[:, :tmax + 1]  # r[tau] = sum_j x[j] x[j+tau]
    c = np.concatenate([np.zeros((len(fr), 1)), np.cumsum(fr ** 2, axis=1)], axis=1)
    taus = np.arange(tmax + 1)
    e_tau = c[:, taus + window] - c[:, taus]
    d = e_tau[:, :1] + e_tau - 2 * r
    d[:, 0] = 0
    cum = np.cumsum(d[:, 1:], axis=1)
    cmnd = np.ones_like(d)
    cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(cum, 1e-12)
    f0 = np.full(len(fr), np.nan)
    aper = np.ones(len(fr))
    seg = cmnd[:, tmin:tmax]
    # Smooth (low-passed) speech starts below threshold at tiny lags; only accept
    # dips that come after the curve has risen above the threshold once.
    risen = np.maximum.accumulate(seg >= threshold, axis=1)
    below = (seg < threshold) & risen
    for i in np.flatnonzero(below.any(axis=1)):
        t = int(np.argmax(below[i]))
        while t + 1 < seg.shape[1] and seg[i, t + 1] < seg[i, t]:
            t += 1
        tau = t + tmin
        y0, y1, y2 = cmnd[i, tau - 1], cmnd[i, tau], cmnd[i, min(tau + 1, tmax)]
        den = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / den if abs(den) > 1e-12 else 0.0
        f0[i] = fs / (tau + max(-1.0, min(1.0, shift)))
        aper[i] = max(1e-4, float(y1))
    energy = frames_db(x, window, hop)[:len(f0)]
    f0[energy < energy.max() - 40] = np.nan
    return f0, aper


# ----------------------------------------------------------------------------- analysis
def analyze(x: np.ndarray, segs, tails: list[float] | None = None) -> dict:
    """Character voice description used for DSP suggestions and the UI.

    Many game characters are deliberately unpitched (whispers, demons, ice), so a
    low voiced ratio is reported, never treated as an error.
    """
    f0, aper = yin(x)
    voiced = np.isfinite(f0)
    out = {"duration_s": round(len(x) / SR, 2), "loudness_lufs": round(loudness_lufs(x), 1),
           "snr_db": round(snr_db(x, segs), 1), "clipping": round(clipping_ratio(x), 5),
           "voiced_ratio": round(float(voiced.mean()) if voiced.size else 0.0, 3)}
    if voiced.sum() >= 10:
        v = f0[voiced]
        out.update(f0_median_hz=round(float(np.median(v)), 1), f0_p10_hz=round(float(np.percentile(v, 10)), 1),
                   f0_p90_hz=round(float(np.percentile(v, 90)), 1))
        ap = np.clip(aper[voiced], 1e-4, 0.9999)
        out["hnr_db"] = round(float(np.median(10 * np.log10((1 - ap) / ap))), 1)
        pairs = voiced[1:] & voiced[:-1]
        if pairs.any():
            jump = np.abs(np.diff(np.log2(f0)))[pairs]
            out["jitter_semitones"] = round(float(np.median(jump) * 12), 3)
    # spectrum over speech frames
    spec = np.abs(np.fft.rfft(x[:len(x) // 512 * 512].reshape(-1, 512) * np.hanning(512), axis=1)) ** 2
    if spec.size:
        db = 10 * np.log10(spec.mean(axis=1) + 1e-12)
        spec = spec[db > db.max() - 30]
        freqs = np.fft.rfftfreq(512, 1 / SR)
        p = spec.mean(axis=0) + 1e-12
        out["spectral_centroid_hz"] = round(float((p * freqs).sum() / p.sum()), 0)
        band = (freqs >= 100) & (freqs <= 7000)
        slope = np.polyfit(np.log2(freqs[band]), 10 * np.log10(p[band]), 1)[0]
        out["spectral_tilt_db_per_oct"] = round(float(slope), 2)
        flat = np.exp(np.mean(np.log(spec[:, band] + 1e-12), axis=1)) / (spec[:, band].mean(axis=1) + 1e-12)
        out["spectral_flatness"] = round(float(np.median(flat)), 4)
    tails = tail_levels(x, segs) if tails is None else tails
    if tails:
        out["tail_db"] = round(float(np.median(tails)), 1)
        out["tail_lines"] = len(tails)
    return out


def suggest_effects(base: dict, analysis: dict) -> tuple[dict, list[str]]:
    """Adjust a hybrid post-neural profile from measured characteristics (heuristic)."""
    params, reasons = dict(base), []
    if analysis.get("tail_db", -99) > -24 and analysis.get("tail_lines", 0) >= 3 \
            and params.get("reverb_mix", 0) < 0.15:
        params["reverb_mix"], params["reverb_size"] = 0.15, max(params.get("reverb_size", 0.5), 0.6)
        reasons.append(f"original lines carry a reverb tail ({analysis['tail_db']} dB)")
    if analysis.get("hnr_db", 99) < 5 and params.get("growl_depth", 0) < 0.12:
        params["growl_depth"], params["growl_rate"] = 0.12, params.get("growl_rate", 30)
        reasons.append(f"rough, gravelly source (HNR {analysis['hnr_db']} dB)")
    if analysis.get("spectral_flatness", 0) > 0.25 and params.get("ring_mix", 0) < 0.1:
        reasons.append("noisy/whispery spectrum: neural similarity may be weaker")
    return params, reasons


# ----------------------------------------------------------------------------- selection
def score_segment(seg: np.ndarray, clip: np.ndarray | None = None, segs=None) -> tuple[float, dict]:
    """Quality score for one candidate line. Noise is judged against the whole source clip
    (the gaps between lines), clipping on the line itself. Voicing is informational only."""
    if clip is None:
        clip, segs = seg, speech_segments(seg, min_dur=0.1)
    info = {"clipping": clipping_ratio(seg), "snr_db": snr_db(clip, segs) if segs else 0.0}
    f0, _ = yin(seg)
    info["voiced_ratio"] = float(np.isfinite(f0).mean()) if f0.size else 0.0
    ok = info["clipping"] < 0.002 and info["snr_db"] >= 15
    score = (len(seg) / SR) * min(1.0, info["snr_db"] / 40) if ok else 0.0
    return score, info


def build_reference(clips: list[tuple[str, np.ndarray]], strict: bool = True):
    """clips: [(source_name, mono16k)] -> (reference, segment list, warnings, tail levels)."""
    candidates, warnings, tails = [], [], []
    for name, audio in clips:
        if not audio.size or not np.isfinite(audio).all():
            warnings.append(f"{name}: unreadable audio")
            continue
        segs = speech_segments(audio)
        tails += tail_levels(audio, segs)
        for s, e in segs:
            seg = audio[s:e]
            score, info = score_segment(seg, audio, segs)
            candidates.append((score, name, s, e, seg, info))
    usable = [c for c in candidates if c[0] > 0]
    if sum(len(c[4]) for c in usable) < MIN_SPEECH_S * SR and not strict:
        warnings.append("not enough clean speech; using lower-quality segments")
        usable = sorted(candidates, key=lambda c: -len(c[4]))
    usable.sort(key=lambda c: -c[0])
    chosen, total = [], 0
    for c in usable:
        if total >= TARGET_SPEECH_S * SR:
            break
        chosen.append(c)
        total += len(c[4])
    gap = np.zeros(int(0.1 * SR), np.float32)
    parts, layout, pos = [], [], 0
    for _, name, s, e, seg, info in chosen:
        seg = normalize_loudness(seg)  # per segment so loud and quiet lines match
        parts += [seg, gap]
        layout.append({"source": name, "start": s, "end": e, "ref_start": pos, "ref_end": pos + len(seg),
                       **{k: round(v, 4) for k, v in info.items()}})
        pos += len(seg) + len(gap)
    ref = np.concatenate(parts) if parts else np.zeros(0, np.float32)
    return (normalize_loudness(ref) if ref.size else ref), layout, warnings, tails


# ----------------------------------------------------------------------------- manifest
def write_wav(path: Path, audio: np.ndarray, rate: int = SR):
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(tmp, np.clip(audio, -1, 1), rate, subtype="PCM_16")
    os.replace(tmp, path)


def write_json(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def source_key(sources: list[dict]) -> str:
    return sha256_bytes(json.dumps([[s["name"], s["sha256"]] for s in sources]).encode())[:16]


def is_current(directory: Path, sources: list[dict]) -> bool:
    """Audio-side assets are up to date for these sources and this pipeline version."""
    m = read_json(directory / "manifest.json")
    return bool(m) and m.get("version") == PACK_VERSION and m.get("source_key") == source_key(sources) \
        and (directory / "reference.wav").is_file() and (directory / "effects.json").is_file()


def reference_key(directory: Path) -> str:
    """Content hash of reference.wav: speaker features are only valid for these exact samples."""
    try:
        return sha256_bytes((directory / "reference.wav").read_bytes())[:16]
    except OSError:
        return ""


def speaker_current(directory: Path, engine: str, model_hash: str) -> bool:
    m = read_json(directory / "manifest.json") or {}
    s = m.get("speaker", {}).get(engine, {})
    return s.get("model_sha") == model_hash and bool(s.get("reference_key")) \
        and s.get("reference_key") == reference_key(directory) and (directory / s.get("file", "-")).is_file()


def prepare_audio(directory: Path, meta: dict, clips: list[tuple[str, bytes]], base_effects: dict) -> dict:
    """Clean/select/normalise references, analyse, and write the audio-side pack."""
    import io

    import soundfile as sf

    sources, decoded = [], []
    for name, data in clips:
        sources.append({"name": name, "sha256": sha256_bytes(data)})
        try:
            audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            decoded.append((name, to_mono16k(audio, rate)))
        except Exception as error:  # corrupt/unsupported clip: recorded, not fatal
            sources[-1]["error"] = str(error)[:200]
    if is_current(directory, sources):
        return read_json(directory / "manifest.json")
    ref, layout, warnings, tails = build_reference(decoded, strict=True)
    if sum(r["ref_end"] - r["ref_start"] for r in layout) < MIN_SPEECH_S * SR:
        ref, layout, warnings, tails = build_reference(decoded, strict=False)
    if not ref.size:
        raise ValueError("no usable speech in the reference clips")
    analysis = analyze(ref, [(r["ref_start"], r["ref_end"]) for r in layout], tails)
    # SNR of the reference itself is meaningless (silence was inserted); report the sources'
    analysis["snr_db"] = round(float(np.median([r["snr_db"] for r in layout])), 1)
    effects, reasons = suggest_effects(base_effects, analysis)
    write_wav(directory / "reference.wav", ref)
    longest = max(layout, key=lambda r: r["ref_end"] - r["ref_start"])
    write_wav(directory / "preview.wav", ref[longest["ref_start"]:longest["ref_end"]])
    write_json(directory / "effects.json", {"hybrid": effects, "reasons": reasons})
    old = read_json(directory / "manifest.json") or {}
    ref_key = reference_key(directory)
    speaker = {k: v for k, v in old.get("speaker", {}).items() if v.get("reference_key") == ref_key}
    manifest = {"version": PACK_VERSION, **meta, "source_key": source_key(sources), "reference_key": ref_key,
                "sources": sources, "segments": layout, "analysis": analysis, "warnings": warnings,
                "speaker": speaker, "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    write_json(directory / "manifest.json", manifest)
    return manifest


def validate(directory: Path) -> dict:
    """Check a pack and write validation.json. Returns the report."""
    import soundfile as sf

    checks = {}
    m = read_json(directory / "manifest.json")
    checks["manifest"] = bool(m) and m.get("version") == PACK_VERSION
    try:
        ref, rate = sf.read(directory / "reference.wav", dtype="float32")
        speech = sum(r["ref_end"] - r["ref_start"] for r in (m or {}).get("segments", [])) / SR
        checks["reference_audio"] = rate == SR and bool(np.isfinite(ref).all()) and speech >= MIN_SPEECH_S
        checks["speech_seconds"] = round(speech, 2)
    except Exception:
        checks["reference_audio"] = False
    spk = (m or {}).get("speaker", {}).get("meanvc2")
    if spk:
        try:
            emb = np.load(directory / spk["file"])
            checks["meanvc2_embedding"] = emb.shape == (256,) and bool(np.isfinite(emb).all())
            checks["meanvc2_consistency"] = spk.get("consistency")
            checks["meanvc2_consistent"] = (spk.get("consistency") or 0) >= 0.5
        except Exception:
            checks["meanvc2_embedding"] = False
    ok = all(v for k, v in checks.items() if isinstance(v, bool))
    report = {"ok": ok, "checks": checks, "neural_ready": bool(spk) and checks.get("meanvc2_embedding", False),
              "checked": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    write_json(directory / "validation.json", report)
    return report


def status(game: str, character_id: str) -> str:
    """'neural' | 'audio' | 'missing' | 'invalid' for the UI."""
    d = pack_dir(game, character_id)
    v = read_json(d / "validation.json")
    if not v:
        return "missing" if not (d / "manifest.json").exists() else "invalid"
    if not v.get("ok"):
        return "invalid"
    return "neural" if v.get("neural_ready") else "audio"


def hybrid_effects(game: str, character_id: str) -> dict | None:
    data = read_json(pack_dir(game, character_id) / "effects.json")
    return data.get("hybrid") if data else None
