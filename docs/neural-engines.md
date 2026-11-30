# Neural voice engines: architecture, measurements and decisions

All numbers below were measured on one machine (Intel i7-1260P laptop, 16 threads, AVX2,
32 GB RAM, integrated graphics, Windows 11, single inference thread) unless stated otherwise.
They are not guarantees for other computers; that is what **Advanced… → Run benchmark** is for.

## Pipeline

```
 physical mic ─► input conditioning (gain, 60 Hz high-pass, gate / idle detection)
             ─► MeanVC2 (Fast-U2++ content encoder ─► DiT flow-matching, speaker-conditioned ─► Vocos)
             ─► hybrid DSP (layers, growl, ring mod, distortion, EQ, echo, reverb, limiter)
             ─► adaptive output buffer ─► virtual cable (+ optional monitor)
```

* **Process isolation.** Each neural engine runs in its own Python environment and process
  (`meanvc_worker.py`, `seed_worker.py`) that owns the audio devices. A model crash can't freeze
  the UI, and the desktop app needs no PyTorch.
* **Real-time rules.** Audio callbacks only copy samples into preallocated ring buffers
  (`engine.SampleFifo`). Inference, file I/O, IPC and logging run on other threads. Queues are bounded,
  so latency can't creep up, and underruns and overruns are counted.
* **Rates.** The worker opens devices at 16 kHz, the model's rate, and lets the driver resample
  (WASAPI auto-convert, MME, DirectSound). If a driver refuses, it falls back to the device's native
  rate with a stateful soxr resampler.
* **Adaptive safety buffer.** The output buffer starts at 60 ms (configurable). It grows 20 ms after
  every second that had an underrun, up to 300 ms, so the engine trades a little latency for no dropouts.
* **Idle skip.** After 0.8 s below the noise gate, the model isn't run at all and silence keeps the
  output clock. The stream state is reset at the next word. This saves most of the CPU while you're
  quiet in game.
* **Graceful fallback.** If the worker reports sustained overload (RTF > 0.95 or repeated underruns for
  3 s), stops, or loses a device, the app switches to the classic DSP preset for that hero and explains why.
  Choosing a mode again retries.

## MeanVC2 integration (`meanvc_runtime.py`, `meanvc_onnx.py`)

Upstream: [ASLP-lab/MeanVC2](https://github.com/ASLP-lab/MeanVC2), pinned to commit `13acf84`.
Weights come from Hugging Face revision `39cdd19` (Apache-2.0). The runner is adapted from upstream
`runtime/run_rt.py` with these changes, each covered by `test_meanvc.py`:

| Change | Why | Verified by |
|---|---|---|
| Content features interpolated by the number of new Fast-U2++ frames (4 mel frames each) instead of a fixed 16 | allows **80 ms** input blocks with the 40 ms model (upstream needs 160 ms) and keeps exact timing at stream start (upstream stretches the first chunk) | identical features to upstream in steady state (rtol 1e-4); output length = input length |
| Speaker embedding precomputed per character, GTM key/values computed once per switch | WavLM-Large (~1.2 GB RAM, ~1.4 s per embedding) never runs live; switching characters takes milliseconds | DiT + vocoder output identical to upstream (SNR > 60 dB) |
| RoPE table precomputed once | upstream rebuilds a table of up to 4,000 positions on every DiT call (~1.1 ms each) | — |
| DiT steady-state call exported to **ONNX Runtime** (fixed shapes once the KV caches are full; the first 3 steps of a stream use PyTorch) | the 18M-parameter DiT on 8 frames is dominated by per-operator overhead | ONNX vs PyTorch velocity error ≤ 7e-6; waveform SNR 79-90 dB |
| Private `torch.Generator` | reproducible output, independent of other code | determinism test |
| Recordings padded with 300 ms of silence | the encoder window otherwise drops the last ~170 ms | length test |

The WavLM-Large *configuration* that the speaker encoder needs (~2 KB) is read from the first 256 KB
of a public checkpoint with an HTTP Range request (`meanvc_setup.py`). The fine-tuned speaker model
already contains every weight, so the 1.2 GB base checkpoint is never downloaded. (Microsoft's
original release URL now returns 404.)

### Measured streaming performance (offline loop over real speech, 1 thread)

| Profile | Model / block / steps | Median | P95 | P99 | Max | RTF | Algorithmic latency |
|---|---|---|---|---|---|---|---|
| Low Latency | 40 ms / 80 ms / 1, ONNX | 27.4 ms | 32.1 | 35.6 | 52.2 | 0.35 | 170 ms |
| Balanced | 40 ms / 80 ms / 2, ONNX | 35.6 ms | 42.0 | 45.0 | 60.1 | 0.45 | 170 ms |
| Balanced, PyTorch only | 40 ms / 80 ms / 2 | 44.2 ms | 52.7 | 55.4 | 61.8 | 0.56 | 170 ms |
| Maximum Quality | 120 ms / 160 ms / 2, ONNX | 27.7 ms | 47.9 | 54.8 | 59.8 | 0.20 | 250 ms |
| upstream-equivalent (before fixes) | 40 ms / 160 ms / 2, PyTorch | 170 ms | 221 | 225 | 227 | 1.01 | 250 ms |

Stage shares for Balanced on PyTorch: DiT about 65%, content encoder about 20%, vocoder about 18%.

The figures above are from a cool machine. After about an hour of sustained full load, the same
laptop (reporting its 2.1 GHz base clock) ran the identical Balanced test at **RTF 0.78**
(median 61 ms, p99 86 ms). The input wasn't the cause: TTS speech and synthetic speech measured the same.
Laptop performance varies by about 1.7x with thermal and power state.

**`hardware.py` benchmark in that warm state:**

| Profile | Idle RTF | Idle p99 | Simulated game load\* RTF | Load p99 | Deadline misses under load |
|---|---|---|---|---|---|
| Low Latency | 0.59 | 62 ms | 0.84 | 86 ms | 9 |
| Balanced | 0.76 | 77 ms | 1.10 | 133 ms | 123 |
| Maximum Quality | 0.38 | 98 ms | 0.55 | 143 ms | 0 |

\*8 busy processes on this 4 P-core + 8 E-core CPU.

Verdict: no profile was sustainable under that load, so **Auto recommends Ultra Performance (classic)**
on this laptop. The worker's peak RSS during the benchmark was about 790 MB.

The load test is deliberately harsh: a real game rarely saturates every performance core. Users can
pick a MeanVC2 profile manually, and the live overload detector still falls back to classic if it
can't keep up.

**Live run** (WASAPI, Logitech USB headset, Balanced, hybrid effects, another heavy job running at the
same time): RTF 0.57-0.65, block median 50 ms, p99 63-87 ms, worker CPU about 60% of one core,
**RSS about 850 MB**, a few underruns before the adaptive buffer settled, estimated end-to-end latency
**about 320-340 ms**. Switching the character mid-stream (Pudge → Axe) worked without a restart.

### Latency: honest limits

The 100 ms neural target is **not met**, and it can't be met with this model on this kind of CPU:

* **Algorithmic floor, 170 ms** for the 40 ms model: an 80 ms input block (the content encoder emits a
  frame only every 80 ms), +30 ms encoder look-ahead, +40 ms DiT look-ahead, +20 ms vocoder overlap.
  Upstream's "110 ms first-packet latency" excludes block accumulation.
* Plus the processing time of the block (median 35-50 ms), the safety buffer (60 ms+), and the driver
  buffers. The app shows its own live estimate. It is an *estimate*: PortAudio's reported device
  latencies + algorithmic latency + median processing + average buffer depth. A loopback measurement
  through VB-Cable hasn't been done on this machine.
* For lowest latency use **Ultra Performance** (classic DSP, ~30-50 ms). Neural voices suit voice chat,
  where 0.25-0.35 s is noticeable but usable, more than fast call-outs.

### Memory

Live RSS is about 850 MB. Torch itself takes ~200-300 MB, and the Fast-U2++ TorchScript encoder
(246 MB file) is the largest model. It stays in PyTorch because it is a scripted WeNet model with
streaming caches; exporting it is the next optimisation candidate. WavLM is not loaded live.

## Voice packs (`voice_pack.py`, `prepare_voice_pack.py`)

```
voice_packs/dota2/<hero>/
  manifest.json      sources + SHA-256, pipeline version, reference hash, segments, analysis, warnings
  reference.wav      selected clean lines, 16 kHz, each line loudness-normalised to -20 LUFS (BS.1770)
  preview.wav        longest clean line (original-voice A/B)
  effects.json       hybrid post-neural profile + the measured reasons for adjustments
  speaker_meanvc2.npy  256-d MeanVC2 speaker embedding
  validation.json    checks (speech seconds, finite embedding, segment consistency)
```

Steps per hero:
1. Download the original lines.
2. Decode to 16 kHz.
3. Find speech segments by energy.
4. Reject segments with clipping or SNR < 15 dB. Digital silence between game lines isn't counted
   as noise, and SNR is capped at 60 dB.
5. Keep the best segments up to 10 s.
6. Normalise loudness per line.
7. Analyse the voice: F0 distribution by YIN, harmonics-to-noise ratio, jitter, spectral centroid,
   tilt and flatness, reverb tail after lines that are followed by quiet.
8. Derive the hybrid profile.
9. Compute the speaker embedding on the whole reference plus up to 6 segments. Consistency is the mean
   cosine of the segments to the whole.
10. Validate.

Invalidation:
* Audio assets are keyed on the source hashes + `PACK_VERSION`.
* Embeddings are keyed on the hash of `reference.wav` + the speaker-model hash.

A re-run only redoes what changed. That was verified: a second run of 8 heroes skips all 8, and a
pipeline change recomputes the embeddings.

**Non-human voices.** Pitch tracking finds few voiced frames for Pudge (10%), Shadow Fiend (9%),
Clockwerk (9%), Terrorblade (1.5%) and Ancient Apparition (0%): they are rough, processed or unpitched
by design. So voicing is reported but never used to reject audio. Consistency of the 8 representative
packs: 0.70-0.91.

## Quality comparison

`evaluate_voices.py` was run with two Windows text-to-speech voices standing in for the player
(male "David", female "Zira"; no human recordings were available), against the 8 representative heroes.

Cells show *similarity / content*:
* **Similarity** is the speaker-embedding cosine to the hero (the hero's own lines score 0.70-0.91 against each other).
* **Content** is the DTW cosine of content-encoder features against the input, a proxy for intelligibility.

| hero | source | classic | MeanVC2 40/1 | MeanVC2 40/2 | MeanVC2 120/2 | hybrid (40/2 + effects) |
|---|---|---|---|---|---|---|
| Invoker | 0.05 / 1.00 | -0.08 / 0.30 | 0.62 / 0.87 | 0.58 / 0.86 | 0.64 / 0.88 | 0.57 / 0.84 |
| Anti-Mage | 0.14 / 1.00 | 0.07 / 0.40 | 0.59 / 0.88 | 0.64 / 0.87 | 0.67 / 0.88 | 0.64 / 0.87 |
| Axe | 0.19 / 1.00 | 0.17 / 0.39 | 0.70 / 0.87 | 0.69 / 0.86 | 0.73 / 0.87 | 0.70 / 0.86 |
| Pudge | 0.09 / 1.00 | 0.14 / 0.30 | 0.65 / 0.87 | 0.64 / 0.86 | 0.64 / 0.86 | 0.63 / 0.78 |
| Shadow Fiend | 0.14 / 1.00 | 0.15 / 0.33 | 0.52 / 0.87 | 0.54 / 0.86 | 0.51 / 0.88 | 0.53 / 0.71 |
| Terrorblade | 0.11 / 1.00 | 0.14 / 0.39 | 0.60 / 0.87 | 0.63 / 0.86 | 0.62 / 0.87 | 0.64 / 0.78 |
| Clockwerk | 0.15 / 1.00 | 0.12 / 0.39 | 0.50 / 0.86 | 0.53 / 0.86 | 0.57 / 0.88 | 0.37 / 0.83 |
| Ancient Apparition | 0.16 / 1.00 | 0.28 / 0.33 | 0.57 / 0.87 | 0.57 / 0.86 | 0.58 / 0.87 | 0.57 / 0.72 |
| **mean** | 0.13 / 1.00 | 0.12 / 0.35 | 0.60 / 0.87 | 0.61 / 0.86 | 0.62 / 0.87 | 0.58 / 0.80 |

Pitch-contour correlation with the input: MeanVC2 0.58-0.62, hybrid 0.54. MeanVC2 keeps the
intonation but moves the voice into the character's own range. Classic DSP measured -0.46, but the
alignment fails on heavily distorted audio, so that value isn't meaningful.

What this says and doesn't:
* **Neural conversion is what makes a voice resemble a specific hero.** It raises similarity from 0.13 to
  about 0.60 while keeping most of the content. Classic effects don't move the speaker identity at all.
  They create a *style* (a big monster, a robot) and cost a lot of intelligibility at these preset strengths.
* **One sampling step ≈ two.** 0.595 vs 0.605 similarity, at 22% less compute. Low Latency is a good
  choice on slower PCs. The 120 ms model is slightly better (0.62) at +80 ms latency.
* **Hybrid effects trade similarity and clarity for character.** Look at Clockwerk's ring modulation
  (0.53 → 0.37), and the reverb and growl on Shadow Fiend and Ancient Apparition (content 0.71-0.72).
  That is why **Effects %** exists. These metrics can't judge whether the result sounds more like the hero
  to a player, so **listening tests are still needed**: 96 rendered clips are produced for exactly that.
  They're kept local (derived from Valve audio).
* The input was synthetic TTS. Real microphones (noise, room, accents) will score differently.

## Modes and automatic selection (`hardware.py`)

The benchmark runs the real streaming path twice: idle, and with busy processes on half the CPU
threads to imitate a game. A profile is *sustainable* if, under load, it has no deadline misses,
P99 < 75% of the block and RTF < 0.6. **Auto** picks the first sustainable of
Balanced → Low Latency → Ultra Performance. Maximum Quality has 80 ms more latency, so it is
manual only. Without a benchmark, Auto assumes Balanced when MeanVC2 is installed. A sustained
overload still falls back to classic.

## LLVC feasibility (not implemented)

[LLVC](https://github.com/KoeAI/LLVC) ([paper](https://arxiv.org/abs/2311.00873)) is a Waveformer-based
**any-to-one** model. The authors report < 20 ms latency and about 2.8x real time on a consumer CPU.
Its repository returned HTTP 404 to automated fetches during this work, so its code, licence and
training recipe weren't verified.

What adopting it would take:
* **One trained model per character.** It can't use a zero-shot reference.
* **Parallel training data per character.** The paper converts a multi-speaker corpus to the target
  voice with an RVC teacher. Here the teacher would be MeanVC2 or Seed-VC, and a student can't
  beat its teacher: the MeanVC2 similarity numbers above are its upper bound.
* **GPU training time per character**, and per-character storage.

Recommended validation before any scaling:
1. Render about 10 h of LibriSpeech (CC BY 4.0) through MeanVC2 for **Pudge and Invoker**.
2. Train two LLVC students.
3. Compare them with `evaluate_voices.py` and listening tests against MeanVC2 Balanced.
4. Adopt LLVC as "Neural Lite" only if similarity stays within ~0.05 of the teacher at < 50 ms latency.

## Licences and character audio

Software and models (licences as stated upstream; the third-party weights' licences were not
independently audited):

| Component | Licence | Notes |
|---|---|---|
| MeanVC2 code and weights | Apache-2.0 | its README asks that cloning use consenting speakers' voices |
| PyTorch | BSD | |
| ONNX Runtime | MIT | |
| soxr | LGPL | |
| WavLM | MIT (microsoft/unilm) | used only for its config |
| Vocos, Fast-U2++, ECAPA fine-tune | not verified | packaged by the MeanVC2 authors |

**Dota 2 voice lines are Valve's copyrighted recordings of real voice actors.**
* `voice_packs/`, `.media-cache/`, embeddings and converted audio are derived from them. They're kept
  local and git-ignored. Don't redistribute them or models trained on them.
* Use character voices for personal play, not to impersonate the actors or deceive people.
* Valve's terms for this use were not reviewed in detail.
