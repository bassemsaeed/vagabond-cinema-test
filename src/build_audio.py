"""
Phase 6 — Immersive 5-Layer Cinema Soundscape, Broadcast Master (-14 LUFS),
& Librosa Audio Envelope Extraction (audio_envelope.json) for Audio-Reactive Camera Physics.
"""
import json
import os
import subprocess
import numpy as np
import soundfile as sf
from scipy import signal
import librosa

BASE = "/home/antigravity/vagabond_cinema"
AUDIO = os.path.join(BASE, "assets/audio")
SR = 48000
DURATION = 60.0
N = int(SR * DURATION)

CLIMAX_TIME = 48.30
SILENCE_1 = (47.35, 48.28)  # 0.93s sudden drop before slash
SILENCE_2 = (48.85, 50.65)  # 1.80s dead silence after slash (only rare water drips)
END_CLACK = 59.15


def pink_noise(n, rng):
    """Voss-McCartney-ish spectral pink noise via FFT shaping."""
    white = rng.standard_normal(n)
    fft = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    scale = 1.0 / np.maximum(np.sqrt(freqs), 1.0)
    scale[0] = 0.0
    out = np.fft.irfft(fft * scale, n=n)
    return out / (np.std(out) + 1e-8)


def bandpass(x, low, high, order=3):
    sos = signal.butter(order, [low / (SR / 2), high / (SR / 2)], btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x)


def lowpass(x, cutoff, order=3):
    sos = signal.butter(order, cutoff / (SR / 2), btype="lowpass", output="sos")
    return signal.sosfiltfilt(sos, x)


def highpass(x, cutoff, order=3):
    sos = signal.butter(order, cutoff / (SR / 2), btype="highpass", output="sos")
    return signal.sosfiltfilt(sos, x)


def add_stereo(buf, start_s, sig_l, sig_r=None, gain=1.0):
    if sig_r is None:
        sig_r = sig_l
    i0 = int(round(start_s * SR))
    if i0 < 0 or i0 >= N:
        return
    L = min(len(sig_l), N - i0)
    buf[i0:i0 + L, 0] += sig_l[:L] * gain
    buf[i0:i0 + L, 1] += sig_r[:L] * gain


def make_env_curve(points):
    """Linear piecewise envelope over 0..DURATION."""
    t = np.linspace(0.0, DURATION, N, endpoint=False)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return np.interp(t, xs, ys)


def synthesize_rain_and_wind(rng):
    # Rain bed: layered soft low-mid hiss + bright distant patter
    n_l = pink_noise(N, rng)
    n_r = pink_noise(N, rng)
    rain_l = bandpass(n_l, 550, 5800) * 0.55 + bandpass(n_l, 1800, 9500) * 0.30
    rain_r = bandpass(n_r, 550, 5800) * 0.55 + bandpass(n_r, 1800, 9500) * 0.30

    # Deep wind bed: slowly sweeping low bandpass
    wind_l = lowpass(pink_noise(N, rng), 320)
    wind_r = lowpass(pink_noise(N, rng), 320)
    t = np.linspace(0, DURATION, N, endpoint=False)
    wind_mod = 0.65 + 0.35 * np.sin(2 * np.pi * 0.09 * t) * np.sin(2 * np.pi * 0.037 * t + 1.2)
    wind_l *= wind_mod * 0.85
    wind_r *= wind_mod * 0.85

    # Rain intensity curve follows tension & story geography
    rain_env = make_env_curve([
        (0.0, 0.35), (8.0, 0.30), (14.0, 0.16), (22.0, 0.12),
        (28.0, 0.18), (34.8, 0.25), (36.0, 0.78), (47.1, 0.90),
        (47.4, 0.05), (48.25, 0.03), (48.32, 0.65), (48.85, 0.08),
        (50.65, 0.08), (52.5, 0.18), (58.8, 0.14), (59.2, 0.02), (60.0, 0.0)
    ])
    wind_env = make_env_curve([
        (0.0, 0.28), (14.0, 0.48), (28.0, 0.42), (35.5, 0.65),
        (47.1, 0.70), (47.4, 0.03), (48.3, 0.03), (48.9, 0.05),
        (51.0, 0.18), (59.1, 0.12), (60.0, 0.0)
    ])

    amb = np.zeros((N, 2), dtype=np.float32)
    amb[:, 0] = rain_l * rain_env * 0.09 + wind_l * wind_env * 0.12
    amb[:, 1] = rain_r * rain_env * 0.09 + wind_r * wind_env * 0.12

    # Crisp isolated water drips during quiet hook + silence gap!
    drip_times = [0.3, 2.2, 4.4, 6.8, 36.2, 37.0, 49.35, 50.05, 51.8, 56.5]
    for dt in drip_times:
        dl = int(0.09 * SR)
        tt = np.arange(dl) / SR
        f0 = rng.uniform(1350, 2100)
        freq = f0 * (1.0 + 0.45 * (tt / 0.09))
        phase = 2 * np.pi * np.cumsum(freq) / SR
        drip = np.sin(phase) * np.exp(-tt * 48.0) * 0.065
        pan = rng.uniform(0.25, 0.75)
        add_stereo(amb, dt, drip * (1 - pan), drip * pan, gain=1.0)
    return amb


def synthesize_score(rng):
    """Dark Hirajoshi/D-minor bowed drone + taiko heartbeat + hard dead-silence drops."""
    t = np.linspace(0, DURATION, N, endpoint=False)
    score = np.zeros((N, 2), dtype=np.float32)

    def bowed_note(freq, amp, detune=0.0025, vib_rate=0.22):
        vib = 1.0 + 0.003 * np.sin(2 * np.pi * vib_rate * t)
        ph1 = 2 * np.pi * np.cumsum(freq * vib) / SR
        ph2 = 2 * np.pi * np.cumsum(freq * (1 + detune) * vib) / SR
        # Warm bowed harmonic texture (fundamental + gentle 2nd/3rd/4th)
        s1 = np.sin(ph1) + 0.42 * np.sin(2 * ph1) + 0.18 * np.sin(3 * ph1) + 0.08 * np.sin(4 * ph1)
        s2 = np.sin(ph2) + 0.38 * np.sin(2 * ph2) + 0.16 * np.sin(3 * ph2)
        return lowpass(s1, 680) * amp, lowpass(s2, 620) * amp

    # Root D2 drone (73.42 Hz), A2 fifth (110 Hz), Bb2 tension (116.54 Hz), D3 octave (146.83 Hz), Eb3 Phrygian/Hirajoshi dread (155.56 Hz)
    d2_l, d2_r = bowed_note(73.42, 0.45)
    a2_l, a2_r = bowed_note(110.0, 0.28, detune=-0.003)
    bb2_l, bb2_r = bowed_note(116.54, 0.26, detune=0.004)
    d3_l, d3_r = bowed_note(146.83, 0.18, vib_rate=0.31)
    eb3_l, eb3_r = bowed_note(155.56, 0.19, detune=-0.0035, vib_rate=0.45)

    e_d2 = make_env_curve([(0, 0.0), (1.2, 0.55), (18, 0.65), (35, 0.85), (47.2, 1.0), (47.38, 0.0), (50.6, 0.0), (52.0, 0.48), (58.0, 0.32), (59.2, 0.0), (60, 0.0)])
    e_a2 = make_env_curve([(0, 0.0), (8.0, 0.20), (18, 0.55), (35, 0.68), (47.2, 0.85), (47.38, 0.0), (50.6, 0.0), (52.5, 0.38), (58.5, 0.15), (59.2, 0.0), (60, 0.0)])
    e_bb = make_env_curve([(0, 0.0), (20, 0.0), (24, 0.45), (36, 0.72), (47.1, 0.85), (47.38, 0.0), (60, 0.0)])
    e_d3 = make_env_curve([(0, 0.0), (18, 0.0), (22, 0.28), (34, 0.42), (47.2, 0.65), (47.38, 0.0), (50.8, 0.0), (53.0, 0.42), (58.5, 0.20), (59.2, 0.0), (60, 0.0)])
    e_eb = make_env_curve([(0, 0.0), (35.0, 0.0), (38.0, 0.55), (47.1, 0.95), (47.38, 0.0), (60, 0.0)])

    score[:, 0] = (d2_l * e_d2 + a2_l * e_a2 + bb2_l * e_bb + d3_l * e_d3 + eb3_l * e_eb) * 0.16
    score[:, 1] = (d2_r * e_d2 + a2_r * e_a2 + bb2_r * e_bb + d3_r * e_d3 + eb3_r * e_eb) * 0.16

    # Muffled organic low heartbeat / taiko pulse (rising dread 36s -> 46.8s)
    beat_times = [23.0, 26.2, 29.0, 31.8, 34.0, 36.0, 37.3, 38.5, 39.6, 40.6, 41.5, 42.3, 43.1, 44.0, 45.0, 46.1]
    for i, bt in enumerate(beat_times):
        strength = np.interp(bt, [23.0, 44.0, 46.5], [0.16, 0.42, 0.30])
        for sub_off, sub_amp, f_start in [(0.0, 1.0, 68.0), (0.21, 0.55, 58.0)]:
            dur = 0.38
            ln = int(dur * SR)
            tt = np.arange(ln) / SR
            f_curve = f_start * np.exp(-tt * 7.5) + 34.0
            ph = 2 * np.pi * np.cumsum(f_curve) / SR
            thump = np.sin(ph) * np.exp(-tt * 11.0) * (1.0 - np.exp(-tt * 220.0))
            add_stereo(score, bt + sub_off, thump * strength * sub_amp, thump * strength * sub_amp, gain=0.42)

    # Haunting soft sparse piano/plucked harmonic notes after the storm (51.5s, 54.8s)
    for nt, freq, amp in [(51.4, 293.66, 0.11), (53.2, 329.63, 0.08), (55.2, 220.0, 0.11), (57.3, 146.83, 0.13)]:
        ln = int(3.8 * SR)
        tt = np.arange(ln) / SR
        plk = (np.sin(2 * np.pi * freq * tt) + 0.32 * np.sin(4 * np.pi * freq * tt) * np.exp(-tt * 3.0))
        plk *= np.exp(-tt * 1.15) * (1.0 - np.exp(-tt * 180.0))
        add_stereo(score, nt, plk * amp, plk * amp * 0.92, gain=1.0)

    return score


def synthesize_foley_and_impacts(rng):
    sfx = np.zeros((N, 2), dtype=np.float32)

    def soft_whoosh(t_s, dur=0.55, gain=0.14, low=220, high=1800, pan=0.0):
        ln = int(dur * SR)
        n = bandpass(pink_noise(ln, rng), low, high)
        tt = np.linspace(0, 1, ln)
        env = np.sin(np.pi * tt) ** 2.2
        gl = gain * np.sqrt(0.5 * (1 - pan))
        gr = gain * np.sqrt(0.5 * (1 + pan))
        add_stereo(sfx, t_s, n * env * gl, n * env * gr)

    def ink_sub_swell(t_s, dur=0.9, gain=0.18):
        ln = int(dur * SR)
        tt = np.arange(ln) / SR
        freq = 95.0 * np.exp(-tt * 2.2) + 38.0
        ph = 2 * np.pi * np.cumsum(freq) / SR
        sig = np.sin(ph) * np.sin(np.pi * tt / dur) ** 1.6
        add_stereo(sfx, t_s, sig, sig, gain=gain)

    # Subtle transition whooshes & sub swells locked to paper_edit.md cuts!
    soft_whoosh(8.4, 0.65, 0.08, 300, 1400, pan=-0.2)
    ink_sub_swell(13.6, 0.9, 0.14)
    soft_whoosh(18.6, 0.70, 0.10, 220, 1200, pan=0.2)
    ink_sub_swell(27.9, 1.0, 0.16)
    soft_whoosh(34.7, 0.85, 0.15, 250, 2400, pan=0.0)

    # Subtle steel blade unsheathe shimmer at 28.4s
    ln = int(0.95 * SR)
    tt = np.arange(ln) / SR
    shimmer = bandpass(rng.standard_normal(ln), 2800, 7200) * (0.5 + 0.5 * np.sin(2 * np.pi * 6 * tt))
    ring = (np.sin(2 * np.pi * 2420 * tt) * 0.25 + np.sin(2 * np.pi * 3630 * tt) * 0.12)
    env = np.sin(np.pi * np.clip(tt / 0.95, 0, 1)) ** 1.8
    add_stereo(sfx, 28.4, (shimmer * 0.06 + ring * 0.04) * env, (shimmer * 0.05 + ring * 0.05) * env)

    # Subtle blade glint chime at 40.9s (on raindrop off bokken tip)
    ln = int(0.65 * SR)
    tt = np.arange(ln) / SR
    glint = (np.sin(2 * np.pi * 3140 * tt) + 0.4 * np.sin(2 * np.pi * 4710 * tt)) * np.exp(-tt * 7.5) * (1 - np.exp(-tt * 300))
    add_stereo(sfx, 40.9, glint * 0.045, glint * 0.052)

    # === CLIMAX STRIKE AT EXACTLY CLIMAX_TIME (48.30s) ===
    # 1) Massive sub-bass impact drop (36Hz-110Hz)
    ln = int(1.65 * SR)
    tt = np.arange(ln) / SR
    sub_f = 135.0 * np.exp(-tt * 14.0) + 34.0
    sub_ph = 2 * np.pi * np.cumsum(sub_f) / SR
    sub = np.sin(sub_ph) * np.exp(-tt * 3.1) * (1.0 - np.exp(-tt * 500.0))
    add_stereo(sfx, CLIMAX_TIME, sub, sub, gain=0.68)

    # 2) Violent katana/bokken air-slice whip
    ln_w = int(0.28 * SR)
    tw = np.arange(ln_w) / SR
    whip_n = bandpass(rng.standard_normal(ln_w), 700, 6500)
    whip = whip_n * np.exp(-tw * 16.0) * (1.0 - np.exp(-tw * 420.0))
    add_stereo(sfx, CLIMAX_TIME - 0.05, whip * 0.50, whip * 0.40)

    # 3) Sharp metallic/sumi slash ring
    ln_r = int(0.85 * SR)
    tr = np.arange(ln_r) / SR
    sring = (np.sin(2 * np.pi * 1980 * tr) * 0.35 + np.sin(2 * np.pi * 3010 * tr) * 0.22 + np.sin(2 * np.pi * 4420 * tr) * 0.12)
    sring *= np.exp(-tr * 6.5) * (1.0 - np.exp(-tr * 600.0))
    add_stereo(sfx, CLIMAX_TIME, sring * 0.16, sring * 0.19)

    # 4) Distant thunder rumble dissolving into silence gap
    ln_t = int(0.75 * SR)
    th = lowpass(pink_noise(ln_t, rng), 260) * np.exp(-np.arange(ln_t) / SR * 3.5)
    add_stereo(sfx, CLIMAX_TIME + 0.04, th * 0.32, th * 0.28)

    # === ENDING HYOSHIGI / WOODEN BOKKEN CLACK (59.15s) ===
    ln_c = int(0.32 * SR)
    tc = np.arange(ln_c) / SR
    clack = (
        np.sin(2 * np.pi * 820 * tc) * np.exp(-tc * 34.0) * 0.55 +
        np.sin(2 * np.pi * 1640 * tc) * np.exp(-tc * 52.0) * 0.40 +
        np.sin(2 * np.pi * 2490 * tc) * np.exp(-tc * 68.0) * 0.25 +
        bandpass(rng.standard_normal(ln_c), 900, 4200) * np.exp(-tc * 95.0) * 0.45
    )
    add_stereo(sfx, END_CLACK, clack * 0.45, clack * 0.42)

    return sfx


def main():
    rng = np.random.default_rng(42)
    beats_path = os.path.join(AUDIO, "beats_raw.json")
    with open(beats_path) as f:
        beats = json.load(f)

    # Layer 1: VO track
    vo_buf = np.zeros((N, 2), dtype=np.float32)
    for b in beats:
        wav, sr = sf.read(b["wav"])
        assert sr == SR
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        # 80Hz high-pass + gentle fade in/out (20ms) for zero clicks
        wav = highpass(wav, 80)
        fade = min(int(0.02 * SR), len(wav) // 4)
        wav[:fade] *= np.linspace(0, 1, fade)
        wav[-fade:] *= np.linspace(1, 0, fade)
        # RMS normalize each beat softly so intimate whispers stay intelligible
        rms = np.sqrt(np.mean(wav ** 2) + 1e-9)
        wav = wav * (0.145 / max(rms, 0.02))
        wav = np.tanh(wav * 1.15) * 0.88  # gentle warm analog soft-clip
        add_stereo(vo_buf, b["target_start"], wav, wav, gain=1.0)

    # Layers 2–5
    amb = synthesize_rain_and_wind(rng)
    score = synthesize_score(rng)
    sfx = synthesize_foley_and_impacts(rng)

    # Sidechain duck score gently under VO (-5dB duck during speech)
    vo_mono = np.abs(vo_buf[:, 0])
    vo_env = lowpass(vo_mono, 4.5)
    vo_env = np.clip(vo_env / 0.09, 0.0, 1.0)
    duck = 1.0 - 0.52 * vo_env
    score_ducked = score * duck[:, None]

    # Combine all 5 layers
    pre_mix = vo_buf + amb + score_ducked + sfx
    # Safety peak cap before loudnorm
    mx = np.max(np.abs(pre_mix))
    if mx > 0.96:
        pre_mix *= 0.95 / mx

    pre_path = os.path.join(AUDIO, "mix_pre.wav")
    final_path = os.path.join(AUDIO, "master_mix.wav")
    sf.write(pre_path, pre_mix, SR, subtype="PCM_24")

    # Save stems too for QA
    sf.write(os.path.join(AUDIO, "stem_vo.wav"), vo_buf, SR, subtype="PCM_16")
    sf.write(os.path.join(AUDIO, "stem_music_sfx.wav"), score_ducked + sfx, SR, subtype="PCM_16")

    # Two-pass FFmpeg EBU R128 Loudnorm to exact -14.0 LUFS, TP <= -1.0 dBTP
    p1 = subprocess.run([
        "ffmpeg", "-y", "-i", pre_path,
        "-af", "loudnorm=I=-14.0:TP=-1.6:LRA=11:print_format=json",
        "-f", "null", "-"
    ], capture_output=True, text=True)
    # Parse JSON from stderr
    txt = p1.stderr
    jstart = txt.rfind("{")
    jend = txt.rfind("}") + 1
    stats = json.loads(txt[jstart:jend])
    print("[AUDIO] Pass-1 stats:", stats)

    af_p2 = (
        f"loudnorm=I=-14.0:TP=-1.6:LRA=11:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true"
    )
    subprocess.run([
        "ffmpeg", "-y", "-i", pre_path, "-af", af_p2,
        "-ar", str(SR), "-ac", "2", "-c:a", "pcm_s24le", final_path
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Extract exact audio-reactive envelope @ 30fps for WebGL camera physics
    fps = 30
    total_frames = int(DURATION * fps)
    hop = SR // fps  # 1600 samples per frame
    mix_mono = (score_ducked + sfx).mean(axis=1)
    bass_mono = lowpass(mix_mono, 120)
    full_master, _ = sf.read(final_path)
    full_mono = full_master.mean(axis=1)

    bass_e = []
    rms_e = []
    for f_idx in range(total_frames):
        s0 = f_idx * hop
        s1 = min(s0 + hop, len(full_mono))
        seg_b = bass_mono[s0:s1]
        seg_r = full_mono[s0:s1]
        bass_e.append(float(np.sqrt(np.mean(seg_b ** 2) + 1e-12)))
        rms_e.append(float(np.sqrt(np.mean(seg_r ** 2) + 1e-12)))

    bass_arr = np.array(bass_e)
    bass_norm = np.clip(bass_arr / (np.percentile(bass_arr, 99) + 1e-9), 0.0, 1.0)
    rms_arr = np.array(rms_e)
    rms_norm = np.clip(rms_arr / (np.percentile(rms_arr, 99) + 1e-9), 0.0, 1.0)

    # Librosa onset detection on music+SFX stem
    onset_frames = librosa.onset.onset_detect(y=mix_mono, sr=SR, hop_length=hop, units="time", backtrack=False)
    onsets = [round(float(t), 3) for t in onset_frames if 0.0 < t < DURATION]

    env_data = {
        "fps": fps,
        "duration": DURATION,
        "climax_time": CLIMAX_TIME,
        "silence_windows": [list(SILENCE_1), list(SILENCE_2)],
        "end_clack": END_CLACK,
        "bass": [round(float(x), 4) for x in bass_norm],
        "rms": [round(float(x), 4) for x in rms_norm],
        "onsets": onsets,
    }
    with open(os.path.join(AUDIO, "audio_envelope.json"), "w") as f:
        json.dump(env_data, f)
    print(f"[AUDIO] Mastered {final_path} & exported audio_envelope.json ({total_frames} frames, {len(onsets)} onsets).")


if __name__ == "__main__":
    main()
