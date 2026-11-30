# Voice Morph: character voice changer (microphone middleware)

```
Your real mic ──► Voice Morph (Butcher Brute, Demon Lord, …) ──► "CABLE Input"
                                                                    │ virtual cable
Dota 2 / Discord / Steam / any app records from ◄── "CABLE Output" ◄┘
```

## One-time setup
1. **Install VB-Audio Virtual Cable** (free): https://vb-audio.com/Cable/. Run `VBCABLE_Setup_x64.exe` as administrator, then reboot.
   This creates a fake microphone that the app sends your changed voice into.
2. Install **Python 3.10+** from python.org (tick "Add to PATH").
3. Double-click **`run.bat`**. The first run installs the Python dependencies.

## Voice library

Open **Games → Dota 2**, search for a hero, pick a mode in the dropdown and press
**Start**. Select another hero to switch voices while running. **Play original**
plays the hero's original clip. Previews play on a physical speaker or headphone
output. Portraits and samples are downloaded on demand and cached in `.media-cache/`.

**Voice Studio** contains the adjustable microphone effects and saved presets.
Hero effects can also be adjusted or saved as custom presets. **Films** currently contains no titles.

### Voice engines and modes

| Mode | Engine | Needs | Latency (measured on an i7-1260P laptop) |
|---|---|---|---|
| **Auto** | picks the best profile this PC sustains (see *Advanced… → Run benchmark*) | – | – |
| **Ultra Performance** | classic DSP effects | nothing | ~30-50 ms, <1 ms CPU per 10 ms |
| **Low Latency** | MeanVC2 40 ms model, 1 sampling step | CPU | ~170 ms algorithmic + processing |
| **Balanced** | MeanVC2 40 ms model, 2 steps | CPU | ~170 ms algorithmic + processing |
| **Maximum Quality** | MeanVC2 120 ms model, 2 steps | CPU | ~250 ms algorithmic + processing |
| **Seed-VC** | Seed-VC Realtime (diffusion) | fast CPU or NVIDIA GPU | 0.3-1 s |

MeanVC2 changes the *timbre* of your voice to the hero's (zero-shot, from the hero's
own lines) while keeping your words and rhythm. The sliders then shape the
**hybrid effects** that run after the model (layers, growl, ring modulation,
echo, reverb, EQ); **Effects %** scales them. If MeanVC2 cannot keep up, or the
worker stops, the app switches to classic effects instead of going silent.
The performance line under the meters shows the measured block time, real-time
factor, estimated latency, CPU and RAM of the running engine.

### MeanVC2 setup (recommended neural engine, CPU only)

1. From PowerShell in this folder run
   `powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_meanvc2.ps1`
   (Python 3.12 or 3.11; about 2.3 GB of downloads, resumable, every file checksum-verified;
   add `-Cuda` for an NVIDIA build). Set `VOICE_MORPH_MEANVC2_HOME` to install elsewhere.
2. Prepare character voices once: click **Prepare voice** on a hero, or run
   `.\.venv\Scripts\python.exe prepare_voice_pack.py --representative` (8 heroes) or
   `prepare_voice_pack.py` (all heroes). Each hero gets `voice_packs/dota2/<hero>/` with a
   cleaned reference, analysis, hybrid effect profile, speaker embedding and validation report.
   Re-running only redoes what changed.
3. Optionally open **Advanced… → Run benchmark** so **Auto** knows what this PC sustains.

Everything runs offline after these steps. Details, measurements and design decisions:
[docs/neural-engines.md](docs/neural-engines.md).

### Seed-VC (high-end / GPU)

Install Python 3.10, then from PowerShell run
`powershell -NoProfile -ExecutionPolicy Bypass -File .\setup_neural.ps1`.
This sets up a separate CPU environment with [Seed-VC Realtime](https://github.com/jiaheguo521/seed-vc-realtime).
On first start the backend downloads model weights. In neural mode the selected
output device receives converted audio. Set it to **CABLE Input** for games and
choose **CABLE Output** in the game.
Use **Hear yourself on** to monitor the processed voice through headphones or
speakers in either mode. Choose the monitoring device before pressing **Start**.
**Classic effects** enables the adjustable DSP controls.
To audition a take, stop live audio, select a voice, press **Record** in
**Record & play**, then press **Stop recording** or wait eight seconds.
Use **Play recording** once processing finishes. Neural takes use file
conversion, so CPU speed affects the wait time instead of the playback.
See `.neural/seed-vc.log` for model and audio device errors.
For an NVIDIA GPU with a compatible driver, pass `-Cuda` to the setup script
to install the CUDA 12.6 backend instead of the CPU build.

Neural output quality varies with the original line. Heroes whose samples are
mostly whistles, creature noises, or heavily processed dialogue may have weaker
voice matches. CPU streaming latency and dropouts depend on hardware.

To prepare the full local hero pack, run
`.\.venv\Scripts\python.exe prepare_voice_pack.py`. It downloads and validates
the original previews, portraits, and neural references for the roster. Once the
pack and the Seed-VC model weights are installed, switching heroes can use local
files. Model weights are shared across heroes, with a separate reference for each
hero. After a successful model load, subsequent neural starts use the model
cache offline. If you need to restore deleted model weights, remove the
`.neural/offline-model-ready` marker and start neural mode again.

Hero portraits and roster come from [Valve](https://www.dota2.com/heroes).
The [Dota 2 sounds archive](https://huggingface.co/datasets/Sqls1/dota2-sounds)
indexes the original Valve recordings. Run `python build_dota_catalog.py` to refresh
the roster and sample index.

Games and Dota 2 cover art comes from Valve. The Films and Voice Studio covers
were made with the built-in image generator using these prompts:

- Films: “Photoreal cinematic wide header photograph of an empty independent movie theater, rows of dark cherry red seats and warm amber aisle lamps, faint violet movie screen glow, elevated visual contrast. The tightly framed main subject must stay near the center, suitable for cropping to 2:1. No text, signage, people, or logos.”
- Voice Studio: “Photoreal cinematic wide header photograph of a podcast and voice recording studio, close-up black condenser microphone at center with violet rim light and dim teal-lit mixing controls behind, richly textured and suitable for cropping to 2:1. No text, signage, people, or logos.”

## Use it
1. In the app:
   * **Audio driver**: *Windows WASAPI* (lowest latency). If a device won't open, use *MME*.
   * **Your microphone**: your *real* headset mic (not "CABLE …").
   * **Send voice to**: **CABLE Input (VB-Audio Virtual Cable)**.
   * **Hear yourself on** (optional): your headphones, so you can hear the effect.
   * Pick a character and press **Start**.
2. Make the game hear the cable instead of your real mic:
   * **Dota 2 / Steam games**: Steam → Settings → Voice → *Voice input device* → **CABLE Output**.
     For extra safety also set it as the Windows default: Sound settings → Input → **CABLE Output**.
   * **Discord**: User Settings → Voice & Video → Input Device → **CABLE Output**.
3. Talk. Your teammates hear the character voice. Switch characters or move sliders while you're in game; changes apply instantly.
   Tick **Bypass** to talk normally without changing any routing.

## Characters
Built in: Butcher Brute (big gravelly hook-wielding-brute type, the closest to a Pudge-style voice), Demon Lord, Stone Golem,
Fire Dragon, Cave Troll, Battle Robot, Radio Commander, Goblin Tinkerer, Forest Fairy, Lich King Ghost,
Arena Announcer, Chipmunk, Alien Overlord.

Make your own: pick one, tweak the sliders, then **Save as new character…** (stored in `user_characters.json`).
You can name it anything, for example "Pudge". Saving with a built-in's name replaces that built-in.

## Hear the presets without a mic
`python render_demo.py some_recording.wav` writes every character to `demo_out/`.

## Tips
* Monster voices work best with a little mic gain and the noise gate around −50 dB, so keyboard noise stays out.
* Total added latency is about 30–50 ms, which is fine for game voice chat.
* Run `python test_engine.py` to check the DSP (pitch accuracy, stability, speed).

## Tests and benchmarks
* Main app: `.\.venv\Scripts\python.exe -m unittest test_app test_voice_pack` and `python test_engine.py`.
* MeanVC2 (skipped if not installed): `.neural\meanvc2\venv\Scripts\python.exe -m unittest test_meanvc`
  (matches upstream MeanVC2 output, ONNX vs PyTorch, speaker switching, long streams, worker modes).
* Quality comparison: `.neural\meanvc2\venv\Scripts\python.exe evaluate_voices.py my_voice.wav --heroes pudge axe`
  renders source / classic / MeanVC2 profiles / hybrid for each hero and writes `eval_out/summary.md`.
