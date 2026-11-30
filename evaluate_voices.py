"""Objective comparison of voice engines per character (runs in the MeanVC2 environment).

    python evaluate_voices.py SOURCE.wav [SOURCE2.wav ...] --heroes pudge axe ... [--out eval_out]

For every source recording and character it renders
    source     the unprocessed input
    classic    the character's classic DSP preset
    mv40-1     MeanVC2 40 ms model, 1 sampling step (Low Latency profile)
    mv40-2     MeanVC2 40 ms model, 2 steps        (Balanced profile)
    mv120-2    MeanVC2 120 ms model, 2 steps       (Maximum Quality profile)
    hybrid     mv40-2 followed by the character's hybrid effects
and measures
    similarity  cosine(ECAPA speaker embedding of the output, character embedding)
    content     DTW-aligned cosine of Fast-U2++ content features vs. the source (intelligibility proxy)
    pitch_corr  correlation of the semitone pitch contour vs. the source (intonation kept)
    voiced      voiced-frame ratio of the output
Listening tests are still needed: speaker similarity alone rewards over-processed audio
and says nothing about naturalness, especially for non-human characters.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import engine as dsp  # noqa: E402
from hero_effects import _HERO_PARAMS, hybrid_effect  # noqa: E402
import voice_pack  # noqa: E402

VARIANTS = {"mv40-1": ("40ms", 1280, 1), "mv40-2": ("40ms", 1280, 2), "mv120-2": ("120ms", 2560, 2)}


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def content_features(asr, x):
    """Fast-U2++ encoder features for a whole utterance via the streaming converter's encoder."""
    import torch

    asr.reset()
    feats = []
    with torch.inference_mode():
        for i in range(0, len(x), asr.block):
            bn = asr._encode(np.ascontiguousarray(x[i:i + asr.block], dtype=np.float32))
            if bn is not None:
                feats.append(bn[0, ::4].numpy())  # one row per Fast-U2++ frame (40 ms)
    return np.concatenate(feats) if feats else np.zeros((0, 256))


def dtw_cosine(a, b):
    """Mean cosine similarity along the best monotonic alignment (band-limited DTW)."""
    if not len(a) or not len(b):
        return 0.0
    an = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    bn = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-9)
    cost = 1 - an @ bn.T
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    steps = np.zeros((n + 1, m + 1), int)
    acc[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(max(1, i - 25), min(m, i + 25) + 1):
            k = int(np.argmin((acc[i - 1, j - 1], acc[i - 1, j], acc[i, j - 1])))
            prev = ((i - 1, j - 1), (i - 1, j), (i, j - 1))[k]
            acc[i, j] = cost[i - 1, j - 1] + acc[prev]
            steps[i, j] = steps[prev] + 1
    return float(1 - acc[n, m] / max(1, steps[n, m]))


def pitch_corr(src, out):
    f_src, _ = voice_pack.yin(src)
    f_out, _ = voice_pack.yin(out)
    # align by the lag that best matches the energy envelopes (conversion adds latency)
    e_src, e_out = voice_pack.frames_db(src), voice_pack.frames_db(out)
    n = min(len(e_src), len(e_out))
    lags = range(0, 40)
    lag = max(lags, key=lambda d: np.corrcoef(e_src[:n - d], e_out[d:n])[0, 1] if n - d > 10 else -1)
    a, b = f_src[:len(f_src) - lag], f_out[lag:]
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    both = np.isfinite(a) & np.isfinite(b)
    if both.sum() < 10:
        return None, lag * 10
    return float(np.corrcoef(np.log2(a[both]), np.log2(b[both]))[0, 1]), lag * 10


def main():
    from meanvc_runtime import SpeakerEncoder, StreamingConverter

    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+")
    parser.add_argument("--heroes", nargs="+", required=True)
    parser.add_argument("--out", default="eval_out")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    encoder = SpeakerEncoder()
    convs = {name: StreamingConverter(m, block=b, steps=s) for name, (m, b, s) in VARIANTS.items()}
    asr = convs["mv40-2"]
    rows = []
    for src_path in args.sources:
        data, rate = sf.read(src_path, dtype="float32", always_2d=True)
        src = voice_pack.to_mono16k(data, rate)
        src_name = Path(src_path).stem
        src_content = content_features(asr, src)
        src_emb = encoder.embed(src)
        for hero in args.heroes:
            pack = voice_pack.pack_dir("dota2", hero)
            target = np.load(pack / "speaker_meanvc2.npy")
            outputs = {"source": src,
                       "classic": dsp.VoiceChain(16000, _HERO_PARAMS[hero]).process(src).astype(np.float32)}
            timing = {}
            for name, conv in convs.items():
                conv.set_speaker(target)
                t0 = time.perf_counter()
                outputs[name] = conv.convert(src)
                timing[name] = round((time.perf_counter() - t0) / (len(src) / 16000), 3)
            outputs["hybrid"] = dsp.VoiceChain(16000, hybrid_effect(hero)).process(outputs["mv40-2"]).astype(np.float32)
            for variant, y in outputs.items():
                sf.write(out_dir / f"{src_name}__{hero}__{variant}.wav", np.clip(y, -1, 1), 16000)
                emb = src_emb if variant == "source" else encoder.embed(y)
                pc, lag = pitch_corr(src, y)
                f0, _ = voice_pack.yin(y)
                row = {"source": src_name, "hero": hero, "variant": variant,
                       "similarity": round(cosine(emb, target), 3),
                       "content": round(dtw_cosine(src_content, content_features(asr, y)), 3),
                       "pitch_corr": None if pc is None else round(pc, 3), "lag_ms": lag,
                       "voiced": round(float(np.isfinite(f0).mean()), 3), "rtf_offline": timing.get(variant)}
                rows.append(row)
                print(json.dumps(row), flush=True)
    (out_dir / "metrics.json").write_text(json.dumps(rows, indent=2))
    summarize(rows, out_dir / "summary.md")


def summarize(rows, path):
    variants = list(dict.fromkeys(r["variant"] for r in rows))
    heroes = list(dict.fromkeys(r["hero"] for r in rows))
    lines = ["# Voice engine comparison", "", "Mean over source recordings. similarity: speaker-embedding cosine to "
             "the character (higher = closer timbre). content: DTW cosine of content features vs. the source "
             "(higher = words better preserved). pitch: intonation correlation vs. the source.", ""]
    lines += ["| hero | " + " | ".join(variants) + " |", "|---" * (len(variants) + 1) + "|"]
    for hero in heroes:
        cells = []
        for v in variants:
            rs = [r for r in rows if r["hero"] == hero and r["variant"] == v]
            sim = np.mean([r["similarity"] for r in rs])
            con = np.mean([r["content"] for r in rs])
            cells.append(f"{sim:.2f} / {con:.2f}")
        lines.append(f"| {hero} | " + " | ".join(cells) + " |")
    lines += ["", "Cells: similarity / content.", "", "| variant | similarity | content | pitch corr |", "|---|---|---|---|"]
    for v in variants:
        rs = [r for r in rows if r["variant"] == v]
        pcs = [r["pitch_corr"] for r in rs if r["pitch_corr"] is not None]
        lines.append(f"| {v} | {np.mean([r['similarity'] for r in rs]):.3f} | {np.mean([r['content'] for r in rs]):.3f} | "
                     f"{np.mean(pcs) if pcs else float('nan'):.3f} |")
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
