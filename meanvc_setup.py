"""Download, verify and optimise the MeanVC2 runtime (run by setup_meanvc2.ps1 inside its venv).

* Every model file is pinned to a repository revision and a SHA-256 checksum.
* Downloads resume after interruptions (HTTP Range) and are retried.
* The WavLM-Large *configuration* (~2 KB) is read from the first 256 KB of a
  public checkpoint with a Range request instead of downloading 1.2 GB; the
  fine-tuned speaker model already contains every weight.
* The DiT steady-state graph is exported to ONNX and checked against PyTorch.
* A short self-test converts synthetic speech and reports the real-time factor.
"""
from __future__ import annotations

import hashlib
import io
import os
import pickle
import struct
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

HF = "https://huggingface.co/ASLP-lab/MeanVC2/resolve/39cdd19522fe896c227da691314d9a0e3b995486/"
FILES = {
    "meanvc2_40ms_40ms.safetensors": (HF, 70839448, "01caafec9a3991a5514df9412952d24ae3370406358a01e20e03df41f2f5d515"),
    "meanvc2_120ms_40ms.safetensors": (HF, 70839448, "04ea21a4fb55400469e6004ae842c3e7f059f759e92946fb95123418cad5d818"),
    "vocos.pt": (HF, 33223674, "df1f2ba9f7ac35c96832579421ee1ed913a68c3a1d2f8a6536739f902f194a93"),
    "fastu2pp_80ms.pt": (HF, 246292087, "4338739bd13e0f7718276373e9547ce1f9aa02ec0867452860df9e837f90e4d2"),
    "fastu2pp_160ms.pt": (HF, 246275643, "9a372c1b7178f564a15da1cd36901d7d0c9081a2fabf53cb6cc0d971deca4928"),
    "config_40ms_40ms.json": (HF, 298, "1f62b9441f55d8a0622ff87ac94987d8780d09af72f51b88a858b310d5e0835b"),
    "config_120ms_40ms.json": (HF, 299, "1645ae2e51ee82eb1d53f8401e3a8ca9af79a4bd3ca6189b001491af53f531be"),
    # ECAPA-TDNN fine-tuned on WavLM-Large (only used offline to prepare character voices).
    # Linked from the MeanVC2 README; hosted on Google Drive by the authors.
    "wavlm_large_finetune.pth": ("https://drive.usercontent.google.com/download?id=1-aE1NfzpRCLxA4GUxX9ITI3F9LlbtEGP"
                                 "&export=download&confirm=t", 1301926579,
                                 "51f07e3b94d9e0262a6a675ef5a087be3dd09e8c62e9d886827f44f82fe7f94b"),
}
WAVLM_CKPT = ("https://huggingface.co/s3prl/converted_ckpts/resolve/8cad0b370e7e35f8d56951d95d2be036ea85510c/"
              "wavlm_large.pt")
WAVLM_EXPECTED = {"encoder_layers": 24, "encoder_embed_dim": 1024, "encoder_ffn_embed_dim": 4096,
                  "encoder_attention_heads": 16, "extractor_mode": "layer_norm", "layer_norm_first": True,
                  "relative_position_embedding": True, "num_buckets": 320, "max_distance": 800,
                  "gru_rel_pos": True, "normalize": True}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def download(name: str, ckpts: Path) -> None:
    base, size, digest = FILES[name]
    url = base if not base.endswith("/") else base + name
    dest = ckpts / name
    if dest.is_file() and dest.stat().st_size == size and sha256(dest) == digest:
        print(f"  ok        {name}")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, 6):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        request = urllib.request.Request(url, headers={"User-Agent": "VoiceMorph-setup",
                                                       **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if have and response.status != 206:  # server ignored Range: start over
                    have = 0
                    part.unlink(missing_ok=True)
                with open(part, "ab") as out:
                    last = time.time()
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
                        have += len(chunk)
                        if time.time() - last > 5:
                            print(f"  {name}: {have / 2 ** 20:,.0f} / {size / 2 ** 20:,.0f} MB", flush=True)
                            last = time.time()
        except OSError as error:
            print(f"  {name}: interrupted ({error}), retry {attempt}/5", flush=True)
            time.sleep(min(30, 2 ** attempt))
            continue
        if have >= size:
            break
    if not part.exists() or part.stat().st_size != size:
        raise SystemExit(f"Download of {name} is incomplete. Run the setup again to resume.")
    got = sha256(part)
    if got != digest:
        part.unlink()
        raise SystemExit(f"Checksum mismatch for {name} (got {got[:12]}…). The file was deleted; run setup again.")
    os.replace(part, dest)
    print(f"  verified  {name}")


def wavlm_config(ckpts: Path) -> None:
    """Read only the pickled config at the start of the 1.2 GB WavLM checkpoint."""
    import torch

    dest = ckpts / "wavlm_large_cfg.pt"
    if dest.is_file():
        cfg = torch.load(dest, map_location="cpu")
        if all(cfg.get(k) == v for k, v in WAVLM_EXPECTED.items()):
            print("  ok        wavlm_large_cfg.pt")
            return
    request = urllib.request.Request(WAVLM_CKPT, headers={"Range": "bytes=0-262143", "User-Agent": "VoiceMorph-setup"})
    with urllib.request.urlopen(request, timeout=60) as response:
        raw = response.read()
    pos = 0
    while True:  # walk the zip local headers to archive/data.pkl
        if struct.unpack_from("<I", raw, pos)[0] != 0x04034B50:
            raise SystemExit("Unexpected WavLM checkpoint layout.")
        csize = struct.unpack_from("<I", raw, pos + 18)[0]
        nlen, elen = struct.unpack_from("<HH", raw, pos + 26)
        name = raw[pos + 30:pos + 30 + nlen].decode()
        start = pos + 30 + nlen + elen
        if name.endswith("data.pkl"):
            break
        pos = start + csize

    class ConfigOnly(pickle.Unpickler):
        def persistent_load(self, _pid):  # tensors are not needed
            return None

        def find_class(self, module, name):
            if module.startswith("torch"):
                return lambda *a, **k: None
            if module in ("collections", "builtins"):
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"refusing {module}.{name}")

    obj = ConfigOnly(io.BytesIO(raw[start:])).load()
    cfg = dict(obj["cfg"])
    wrong = {k: cfg.get(k) for k, v in WAVLM_EXPECTED.items() if cfg.get(k) != v}
    if wrong:
        raise SystemExit(f"WavLM config does not match WavLM-Large: {wrong}")
    torch.save(cfg, dest)
    print("  extracted wavlm_large_cfg.pt (config only, 1.2 GB download avoided)")


def optimise_and_test() -> None:
    import numpy as np

    from meanvc_runtime import StreamingConverter
    from meanvc_worker import synthetic_speech

    speech = synthetic_speech(6.0)
    emb = (np.random.default_rng(0).standard_normal(256) * 0.5).astype(np.float32)
    for model, block in (("40ms", 1280), ("120ms", 2560)):
        t0 = time.perf_counter()
        conv = StreamingConverter(model, block=block, backend="onnx")  # exports + verifies if needed
        conv.set_speaker(emb)
        load = time.perf_counter() - t0
        t0 = time.perf_counter()
        y = conv.convert(speech)
        rtf = (time.perf_counter() - t0) / 6.0
        if not np.isfinite(y).all() or abs(len(y) / len(speech) - 1) > 0.05:
            raise SystemExit(f"Self-test failed for the {model} model.")
        print(f"  {model} model: ONNX ready, loaded in {load:.1f}s, offline RTF {rtf:.2f}")


def main() -> None:
    from meanvc_runtime import CKPTS

    CKPTS.mkdir(parents=True, exist_ok=True)
    print("Model files:")
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    for name in FILES:
        if not only or name in only:
            download(name, CKPTS)
    wavlm_config(CKPTS)
    if "--no-test" not in sys.argv:
        print("Optimising and testing:")
        optimise_and_test()
    print("MeanVC2 is ready.")


if __name__ == "__main__":
    main()
