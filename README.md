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
3. Double-click **`run.bat`**. The first run installs `numpy`, `scipy` and `sounddevice`.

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
