import asyncio
import json
import os
import subprocess
import edge_tts

OUT_DIR = "/home/antigravity/vagabond_cinema/assets/audio"
os.makedirs(OUT_DIR, exist_ok=True)

# Human storytelling script — zero AI-isms, concrete sensory moments, intentional silence gaps.
# Each tuple: (beat_id, target_start_s, tension_score, text, voice_rate, voice_pitch)
BEATS = [
    ("b01_hook",        0.6,  2, "Seventeen years old. Shaking in the mud outside Sekigahara.", "-8%", "-3Hz"),
    ("b02_hands",       5.1,  3, "Hands still wet with someone else's blood.", "-10%", "-3Hz"),
    ("b03_beast",       9.0,  4, "His name was Takezoh. And everyone in his village called him a beast.", "-6%", "-2Hz"),
    ("b04_west",       14.2,  4, "So he gave them one. He walked west, looking for men to cut down.", "-5%", "-2Hz"),
    ("b05_title",      19.2,  5, "Invincible under the sun.", "-12%", "-4Hz"),
    ("b06_noise",      22.1,  5, "He said it like a prayer. Like if he killed enough men, the noise in his chest would finally shut up.", "-4%", "-2Hz"),
    ("b07_road",       28.6,  6, "From Mimasaka to Kyoto, every sword he met sounded the same. Desperate. Heavy. Loud.", "-6%", "-3Hz"),
    ("b08_rain",       35.4,  7, "Then came the rain.", "-14%", "-4Hz"),
    ("b09_seventy",    37.6,  8, "Seventy men waiting in the tall grass. One wooden blade. Nowhere left to run.", "-4%", "-2Hz"),
    ("b10_drop",       43.4,  8, "And right before he swung... his shoulders dropped.", "-12%", "-4Hz"),
    # 47.4 - 48.3: 0.9s dead silence drop!
    # 48.3: CLIMAX STRIKE (Tension 10) -> impact frames, katana slash split, sub-bass drop
    # 48.8 - 50.6: 1.8s dead silence (only dripping rain)
    ("b11_stillness",  50.8,  2, "When the noise stopped, the sword felt light.", "-12%", "-4Hz"),
    ("b12_nothing",    54.4,  1, "Almost like holding nothing at all.", "-14%", "-5Hz"),
]

VOICE = "en-US-AndrewMultilingualNeural"

async def synth_beats():
    meta = []
    for beat_id, target_start, tension, text, rate, pitch in BEATS:
        mp3_path = os.path.join(OUT_DIR, f"{beat_id}.mp3")
        wav_path = os.path.join(OUT_DIR, f"{beat_id}.wav")
        comm = edge_tts.Communicate(text=text, voice=VOICE, rate=rate, pitch=pitch)
        words = []
        with open(mp3_path, "wb") as f:
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    f.write(chunk["data"])
                elif chunk["type"] == "WordBoundary":
                    words.append({
                        "word": chunk["text"],
                        "offset_s": chunk["offset"] / 1e7,
                        "dur_s": chunk["duration"] / 1e7,
                    })
        # Convert to 48kHz mono wav, strip leading/trailing silence gently
        subprocess.run([
            "ffmpeg", "-y", "-i", mp3_path,
            "-af", "silenceremove=start_periods=1:start_threshold=-48dB:detection=peak,areverse,silenceremove=start_periods=1:start_threshold=-48dB:detection=peak,areverse",
            "-ar", "48000", "-ac", "1", wav_path
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        dur = float(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", wav_path
        ]).decode().strip())
        print(f"{beat_id:15s} start={target_start:5.2f}s  dur={dur:5.2f}s  end={target_start+dur:5.2f}s  T={tension:2d}  | {text}")
        meta.append({
            "id": beat_id,
            "target_start": target_start,
            "duration": round(dur, 3),
            "end": round(target_start + dur, 3),
            "tension": tension,
            "text": text,
            "wav": wav_path,
        })
    with open(os.path.join(OUT_DIR, "beats_raw.json"), "w") as f:
        json.dump(meta, f, indent=2)

asyncio.run(synth_beats())
