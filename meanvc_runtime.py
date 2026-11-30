"""MeanVC2 streaming voice conversion runtime (runs inside the MeanVC2 environment).

Adapted from runtime/run_rt.py of ASLP-lab/MeanVC2 (Apache License 2.0,
commit 13acf84). Differences from upstream:

* The content features are interpolated according to the number of new
  Fast-U2++ frames instead of a fixed 16 mel frames, so the 40 ms model can be
  fed 80 ms input blocks (upstream always needs 160 ms blocks). With 160 ms
  blocks the result is identical to upstream (verified by test_meanvc.py).
* The target speaker embedding is precomputed once per character and loaded
  from the voice pack, so WavLM-Large (~1.2 GB RAM) is never loaded live.
* Speakers can be swapped between blocks without reloading any model.
* Noise comes from a private torch.Generator so runs are reproducible.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi

HERE = Path(__file__).resolve().parent
HOME = Path(os.environ.get("VOICE_MORPH_MEANVC2_HOME") or HERE / ".neural" / "meanvc2")
SRC = HOME / "src"
CKPTS = HOME / "ckpts"
SAMPLE_RATE = 16000
HOP = 160  # samples per mel / fbank frame (10 ms)

MODELS = {
    # 40 ms chunk + 40 ms lookahead DiT, Fast-U2++ advancing every 80 ms
    "40ms": dict(ckpt="meanvc2_40ms_40ms.safetensors", config="config_40ms_40ms.json",
                 asr="fastu2pp_80ms.pt", bn_window=11, bn_stride=8, cache=4,
                 offset_init=4, offset_step=2, chunk=4),
    # 120 ms chunk + 40 ms lookahead DiT, Fast-U2++ advancing every 160 ms
    "120ms": dict(ckpt="meanvc2_120ms_40ms.safetensors", config="config_120ms_40ms.json",
                  asr="fastu2pp_160ms.pt", bn_window=19, bn_stride=16, cache=8,
                  offset_init=8, offset_step=4, chunk=12),
}
SPEAKER_FILES = ("wavlm_large_finetune.pth", "wavlm_large_cfg.pt")


def _import_upstream():
    path = str(SRC / "runtime")
    if path not in sys.path:
        sys.path.insert(0, path)
    from src.dit import DiT  # noqa: E402  (upstream package)
    return DiT


def block_options(model: str) -> list[int]:
    """Valid input block sizes in samples: whole Fast-U2++ strides."""
    stride = MODELS[model]["bn_stride"] * HOP
    return [stride * k for k in (1, 2, 3, 4) if stride * k <= 2560 * 2]


def load_vc_model(model: str, device: str = "cpu"):
    from safetensors.torch import load_file

    DiT = _import_upstream()
    spec = MODELS[model]
    config = json.loads((CKPTS / spec["config"]).read_text())
    vc = DiT(**config["model"])
    missing, unexpected = vc.load_state_dict(load_file(str(CKPTS / spec["ckpt"])), strict=False)
    # cache_embed only runs when an external `cache` is passed; streaming always passes None
    real_missing = [k for k in missing if not k.startswith("cache_embed.")]
    if real_missing:
        raise RuntimeError(f"MeanVC2 checkpoint is missing {len(real_missing)} weights, e.g. {real_missing[:3]}")
    return vc.float().eval().to(device)


class StreamingConverter:
    """Stateful MeanVC2 converter: 16 kHz float32 in, 16 kHz float32 out."""

    def __init__(self, model: str = "40ms", device: str = "cpu", threads: int = 1,
                 block: int | None = None, steps: int = 2, seed: int = 1234, backend: str = "auto"):
        if model not in MODELS:
            raise ValueError(f"Unknown MeanVC2 model {model!r}")
        torch.set_num_threads(max(1, threads))
        torch.backends.cudnn.enabled = False  # upstream: keep GPU conv numerics like training
        self.model = model
        self.device = torch.device(device)
        spec = self.spec = MODELS[model]
        self.block = block or block_options(model)[0]
        if self.block not in block_options(model):
            raise ValueError(f"Block {self.block} invalid for {model}; use one of {block_options(model)}")
        self.chunk_size = spec["chunk"]
        self.block_size = 4  # DiT lookahead frames
        self.steps = steps
        # Fast-U2++ subsamples fbank frames 4x, so every content frame covers 40 ms = 4 mel frames
        self.mel_per_bn = 4
        self.asr = torch.jit.load(str(CKPTS / spec["asr"]), map_location="cpu").eval()
        self.vc = load_vc_model(model, device)
        import meanvc_onnx

        self.rope = meanvc_onnx.install_rope_table(self.vc)
        self.onnx = None
        self.backend = "torch"
        self.backend_note = ""
        if backend not in ("auto", "onnx", "torch"):
            raise ValueError(backend)
        if backend != "torch" and device == "cpu":
            try:
                self.onnx = self._load_onnx(meanvc_onnx, threads)
                self.backend = "onnx"
            except Exception as error:  # fall back to PyTorch, but say why
                if backend == "onnx":
                    raise
                self.backend_note = f"ONNX unavailable, using PyTorch: {error}"
        self.vocoder = torch.jit.load(str(CKPTS / "vocos.pt"), map_location="cpu").eval().to(self.device)
        self.generator = torch.Generator(device=self.device)
        self.seed = seed
        self.spk = None
        self.gtm_kv = None
        # vocoder overlap-add (upstream constants)
        self.voc_overlap = 2
        self.wav_overlap = HOP
        self.wav_pad = (self.voc_overlap - 1) * HOP - self.wav_overlap
        self.fade_out = np.linspace(1, 0, self.wav_overlap, dtype=np.float32)
        self.fade_in = np.linspace(0, 1, self.wav_overlap, dtype=np.float32)
        self.reset()

    def _load_onnx(self, meanvc_onnx, threads):
        frames = self.chunk_size + self.block_size
        path = meanvc_onnx.onnx_path(CKPTS, self.model, CKPTS / self.spec["ckpt"])
        if not path.is_file():
            meanvc_onnx.export(self.vc, frames, path)
        return meanvc_onnx.OnnxDiT(meanvc_onnx.make_session(path, threads), self.vc, frames, self.rope)

    # ------------------------------------------------------------------ speaker
    def set_speaker(self, embedding) -> None:
        emb = torch.as_tensor(np.asarray(embedding, dtype=np.float32).reshape(1, -1), device=self.device)
        if emb.shape[1] != 256 or not torch.isfinite(emb).all():
            raise ValueError("Speaker embedding must be 256 finite values")
        with torch.inference_mode():
            gtm_kv = self.vc.gtm(emb)
        self.spk, self.gtm_kv = emb, gtm_kv  # swapped together between blocks

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        spec = self.spec
        self.generator.manual_seed(self.seed)
        self.samples_cache = np.zeros(0, dtype=np.float32)
        self.frame_cache = None
        self.bn_last = None
        self.asr_offset = spec["offset_init"]
        self.asr_att_cache = torch.zeros(6, 4, spec["cache"], 128)
        self.asr_cnn_cache = torch.zeros(6, 1, 256, 8)
        self.vc_kv_cache = None
        self.vc_offset = 0
        self.noise_cache = None
        self.vocoder_cache = None
        self.last_wav = None
        self.bn_buffer = None
        self.min_bn = self.chunk_size + self.block_size

    # ------------------------------------------------------------------ stages
    def _encode(self, samples: np.ndarray):
        spec = self.spec
        padded = np.concatenate((self.samples_cache, samples)) if self.samples_cache.size else samples
        if len(padded) < 400:
            self.samples_cache = padded
            return None
        fbanks = kaldi.fbank(torch.from_numpy(padded * 32768.0).unsqueeze(0), frame_length=25,
                             frame_shift=10, snip_edges=True, num_mel_bins=80, energy_floor=0.0,
                             dither=0.0, sample_frequency=SAMPLE_RATE)
        self.samples_cache = padded[HOP * fbanks.shape[0]:]
        if self.frame_cache is not None:
            fbanks = torch.cat([self.frame_cache, fbanks], dim=0)
        if self.asr_offset >= 4000:
            self.asr_offset = max(self.asr_att_cache.size(2), self.asr_offset - 4000)
        bns = []
        i = 0
        while i + spec["bn_window"] <= fbanks.shape[0]:
            out, self.asr_att_cache, self.asr_cnn_cache = self.asr(
                fbanks[i:i + spec["bn_window"]].unsqueeze(0),
                torch.tensor(self.asr_offset, dtype=torch.int64),
                torch.tensor(spec["cache"], dtype=torch.int64),
                self.asr_att_cache, self.asr_cnn_cache)
            bns.append(out.squeeze(0))
            self.asr_offset += spec["offset_step"]
            i += spec["bn_stride"]
        self.frame_cache = fbanks[i:]
        if not bns:
            return None
        new = torch.cat(bns, dim=0).unsqueeze(0)  # [1, n, 256]
        bn = new if self.bn_last is None else torch.cat([self.bn_last, new], dim=1)
        self.bn_last = bn[:, -1:, :]
        if bn.shape[1] < 2:
            return None
        # each new Fast-U2++ frame spans `mel_per_bn` mel frames; upstream fixes this at 16
        frames = (bn.shape[1] - 1) * self.mel_per_bn
        up = F.interpolate(bn.transpose(1, 2), size=frames + 1, mode="linear", align_corners=True)
        return up.transpose(1, 2)[:, 1:, :]

    def _vc_step(self, cond):
        n = self.steps
        dt = 1.0 / n
        x = torch.randn(1, cond.shape[1], 80, generator=self.generator, device=self.device)
        if self.noise_cache is not None:
            x[:, :self.block_size, :] = self.noise_cache
        self.noise_cache = x[:, -self.block_size:, :].clone()
        if self.vc_offset >= 4000:
            self.vc_offset = 0
            self.vc_kv_cache = None
        prev = self.vc_kv_cache
        fast = self.onnx is not None and cond.shape[1] == self.onnx.frames and self.onnx.ready(prev)
        for i in range(n):
            t = 1.0 - i * dt
            t_in = torch.full((1,), t, device=self.device)
            r_in = torch.full((1,), max(0.0, t - dt), device=self.device)
            if fast:
                u, kv = self.onnx(x, t_in, r_in, cond, self.spk, self.gtm_kv, self.vc_offset, prev)
            else:
                u, kv = self.vc(x, t_in, r_in, cache=None, cond=cond, spks=self.spk,
                                offset=self.vc_offset, is_inference=True, kv_cache=prev,
                                gtm_kv=self.gtm_kv)
            x = x - dt * u
            if i == n - 1:
                self.vc_kv_cache = kv
        self.vc_offset += self.chunk_size
        return x[:, :self.chunk_size, :].transpose(1, 2)

    def _decode(self, mel) -> np.ndarray:
        if self.vocoder_cache is not None:
            mel = torch.cat([self.vocoder_cache, mel], dim=-1)
        self.vocoder_cache = mel[:, :, -self.voc_overlap:]
        wav = self.vocoder.decode(((mel + 1) / 2).to(self.device)).squeeze().float().cpu().numpy()
        if self.last_wav is not None:
            wav = wav[self.wav_pad:]
            front = self.last_wav * self.fade_out + wav[:self.wav_overlap] * self.fade_in
            out = np.concatenate([front, wav[self.wav_overlap:-self.wav_overlap]])
        else:
            out = wav[:-self.wav_overlap]
        self.last_wav = wav[-self.wav_overlap:]
        return out

    # ------------------------------------------------------------------ public
    def process(self, samples: np.ndarray) -> np.ndarray:
        """Convert one block of 16 kHz audio. Returns 0..n samples of converted audio."""
        if self.spk is None:
            raise RuntimeError("Call set_speaker() first")
        with torch.inference_mode():
            bn = self._encode(np.ascontiguousarray(samples, dtype=np.float32))
            if bn is None:
                return np.zeros(0, dtype=np.float32)
            bn = bn.to(self.device)
            self.bn_buffer = bn if self.bn_buffer is None else torch.cat([self.bn_buffer, bn], dim=1)
            parts = []
            while self.bn_buffer.shape[1] >= self.min_bn:
                cond = self.bn_buffer[:, :self.min_bn, :]
                self.bn_buffer = self.bn_buffer[:, self.chunk_size:, :]
                parts.append(self._decode(self._vc_step(cond)))
        return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, dtype=np.float32)

    def flush(self) -> np.ndarray:
        """Finish an utterance (file mode): pad the lookahead with the last frame."""
        parts = []
        with torch.inference_mode():
            while self.bn_buffer is not None and self.bn_buffer.shape[1] > 0:
                n = self.bn_buffer.shape[1]
                last = self.bn_buffer[:, -1:, :]
                cur = last.repeat(1, self.chunk_size, 1)
                cur[:, :min(n, self.chunk_size), :] = self.bn_buffer[:, :self.chunk_size, :]
                fut = self.bn_buffer[:, self.chunk_size:self.min_bn, :]
                if fut.shape[1] < self.block_size:
                    fut = torch.cat([fut, last.repeat(1, self.block_size - fut.shape[1], 1)], dim=1)
                self.bn_buffer = self.bn_buffer[:, self.chunk_size:, :]
                if self.bn_buffer.shape[1] == 0:
                    self.bn_buffer = None
                parts.append(self._decode(self._vc_step(torch.cat([cur, fut], dim=1))))
        if self.last_wav is not None:
            parts.append(self.last_wav)
            self.last_wav = None
        return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, dtype=np.float32)

    def convert(self, wav16k: np.ndarray) -> np.ndarray:
        """Whole-utterance conversion using the streaming path (recordings, previews, tests).

        300 ms of trailing silence lets the encoder window cover the last words; the
        result is trimmed back to the input length.
        """
        self.reset()
        x = np.concatenate([np.asarray(wav16k, np.float32), np.zeros(int(0.3 * SAMPLE_RATE), np.float32)])
        out = [self.process(x[i:i + self.block]) for i in range(0, len(x), self.block)]
        out.append(self.flush())
        y = np.concatenate(out)
        return y[:len(wav16k)] if len(y) >= len(wav16k) else np.pad(y, (0, len(wav16k) - len(y)))

    @property
    def algorithmic_latency_ms(self) -> float:
        """Input block + Fast-U2++ window lookahead + DiT lookahead + vocoder overlap."""
        spec = self.spec
        asr_look = (spec["bn_window"] - spec["bn_stride"]) * 10
        return self.block / 16 + asr_look + self.block_size * 10 + self.voc_overlap * 10


# ---------------------------------------------------------------------- speaker
class SpeakerEncoder:
    """WavLM-Large + ECAPA-TDNN speaker encoder. Only used offline (voice-pack preparation)."""

    def __init__(self, device: str = "cpu"):
        _import_upstream()
        from src.speaker import init_speaker_model

        self.device = device
        self.model = init_speaker_model(str(CKPTS / SPEAKER_FILES[0]), device,
                                        wavlm_config=str(CKPTS / SPEAKER_FILES[1]))

    def embed(self, wav16k: np.ndarray) -> np.ndarray:
        from src.speaker import extract_embedding

        with torch.inference_mode():
            emb = extract_embedding(self.model, np.asarray(wav16k, dtype=np.float32), device=self.device)
        emb = emb.squeeze(0).float().cpu().numpy()
        if emb.shape != (256,) or not np.isfinite(emb).all():
            raise RuntimeError("Speaker encoder produced an invalid embedding")
        return emb
