import json
import math
import subprocess
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

BASE = Path("/home/antigravity/gustacount01-bot/Guest-/reel-day2")
AUDIO_DIR = BASE / "audio"
MANIFEST_PATH = AUDIO_DIR / "timeline.json"
SR = 48000


def butter_filter(data: np.ndarray, cutoff, btype="low", order=4):
    nyq = 0.5 * SR
    if isinstance(cutoff, (list, tuple)):
        wn = [c / nyq for c in cutoff]
    else:
        wn = cutoff / nyq
    sos = butter(order, wn, btype=btype, output="sos")
    if data.ndim == 2:
        out = np.zeros_like(data)
        out[:, 0] = sosfilt(sos, data[:, 0])
        out[:, 1] = sosfilt(sos, data[:, 1])
        return out
    return sosfilt(sos, data)


def read_mono_wav(path: Path) -> np.ndarray:
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1)
    assert sr == SR, f"Expected {SR}Hz, got {sr}Hz for {path}"
    return data


def soft_clip(x: np.ndarray, drive: float = 1.4) -> np.ndarray:
    return np.tanh(x * drive) / np.tanh(drive)


def synth_kick(dur=0.22) -> np.ndarray:
    t = np.arange(int(SR * dur)) / SR
    freq = 44.0 + 96.0 * np.exp(-t * 28.0)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    env = np.exp(-t * 16.0) * (1.0 - np.exp(-t * 450.0))
    click = np.exp(-t * 180.0) * np.sin(2 * np.pi * 1200 * t) * 0.08
    return soft_clip((np.sin(phase) * env + click) * 0.65, 1.3)


def synth_clap(rng: np.random.Generator, dur=0.14) -> np.ndarray:
    t = np.arange(int(SR * dur)) / SR
    noise = rng.normal(0, 1, len(t)).astype(np.float32)
    bp = butter_filter(noise, [900, 3800], btype="bandpass", order=3)
    env = (
        np.exp(-t * 42.0) * 0.7
        + np.exp(-np.maximum(0, t - 0.009) * 55.0) * (t >= 0.009) * 0.55
        + np.exp(-np.maximum(0, t - 0.019) * 32.0) * (t >= 0.019) * 0.45
    )
    return bp * env * 0.22


def synth_hat(rng: np.random.Generator, dur=0.055, open_hat=False) -> np.ndarray:
    d = 0.14 if open_hat else dur
    t = np.arange(int(SR * d)) / SR
    noise = rng.normal(0, 1, len(t)).astype(np.float32)
    hp = butter_filter(noise, [6200, 13500], btype="bandpass", order=3)
    decay = 24.0 if open_hat else 95.0
    env = np.exp(-t * decay) * (1.0 - np.exp(-t * 900.0))
    return hp * env * (0.08 if open_hat else 0.09)


def synth_pluck(freq: float, dur=0.45) -> np.ndarray:
    t = np.arange(int(SR * dur)) / SR
    tone = (
        np.sin(2 * np.pi * freq * t) * 0.62
        + np.sin(2 * np.pi * freq * 2.0 * t) * 0.20 * np.exp(-t * 14.0)
        + np.sin(2 * np.pi * freq * 3.0 * t) * 0.08 * np.exp(-t * 22.0)
    )
    env = (1.0 - np.exp(-t * 220.0)) * np.exp(-t * 7.5)
    return tone * env


def synth_pop_whoosh(rng: np.random.Generator, dur=0.28, pitch_up=True) -> np.ndarray:
    t = np.arange(int(SR * dur)) / SR
    env = np.sin(np.pi * (t / dur)) ** 1.6
    # subtle airy sweep
    noise = rng.normal(0, 1, len(t)).astype(np.float32)
    filtered = butter_filter(noise, [600, 4200], btype="bandpass", order=2) * env * 0.10
    # soft harmonic blip
    f0, f1 = (320.0, 680.0) if pitch_up else (580.0, 320.0)
    freq = f0 + (f1 - f0) * (t / dur) ** 0.7
    phase = 2 * np.pi * np.cumsum(freq) / SR
    blip = np.sin(phase) * np.exp(-t * 18.0) * (1.0 - np.exp(-t * 380.0)) * 0.12
    return filtered + blip


def synth_chime(freqs=(523.25, 659.25, 783.99, 1046.5), dur=0.95) -> np.ndarray:
    t = np.arange(int(SR * dur)) / SR
    out = np.zeros_like(t, dtype=np.float32)
    for i, f in enumerate(freqs):
        delay = i * 0.055
        mask = t >= delay
        tt = np.maximum(0.0, t - delay)
        out[mask] += (
            np.sin(2 * np.pi * f * tt[mask]) * np.exp(-tt[mask] * 3.8)
            + 0.2 * np.sin(2 * np.pi * 2 * f * tt[mask]) * np.exp(-tt[mask] * 7.0)
        ) * 0.08
    return out


def add_stereo(mix: np.ndarray, sig: np.ndarray, start_s: float, gain_l=1.0, gain_r=1.0):
    i0 = int(round(start_s * SR))
    if i0 < 0:
        sig = sig[-i0:]
        i0 = 0
    if i0 >= len(mix):
        return
    n = min(len(sig), len(mix) - i0)
    mix[i0 : i0 + n, 0] += sig[:n] * gain_l
    mix[i0 : i0 + n, 1] += sig[:n] * gain_r


def build_tech_beat(total_dur: float, sfx_times: dict) -> np.ndarray:
    rng = np.random.default_rng(42)
    n_samples = int(math.ceil(total_dur * SR))
    mix = np.zeros((n_samples, 2), dtype=np.float32)

    bpm = 112.0
    beat_s = 60.0 / bpm
    step_s = beat_s / 4.0  # 16th note
    bar_s = beat_s * 4.0

    # Warm futuristic progression: Am9 -> Fmaj7 -> Cmaj7 -> G6 (MIDI notes)
    chords = [
        [57, 60, 64, 67, 71],  # Am9-ish
        [53, 57, 60, 64, 69],  # Fmaj7
        [48, 55, 59, 62, 64],  # Cmaj9
        [55, 59, 62, 64, 69],  # G6/9
    ]
    basses = [45, 41, 36, 43]  # A2, F2, C2, G2

    def m2f(m):
        return 440.0 * (2.0 ** ((m - 69.0) / 12.0))

    kick = synth_kick()
    clap = synth_clap(rng)
    hat_c = synth_hat(rng, open_hat=False)
    hat_o = synth_hat(rng, open_hat=True)

    # 1. Warm evolving pad chords
    n_bars = int(math.ceil(total_dur / bar_s)) + 1
    for bar in range(n_bars):
        bar_start = bar * bar_s
        notes = chords[bar % len(chords)]
        pad_dur = bar_s + 0.18
        t = np.arange(int(SR * pad_dur)) / SR
        env = np.minimum(1.0, t / 0.18) * np.minimum(1.0, (pad_dur - t) / 0.25)
        pad_l = np.zeros_like(t, dtype=np.float32)
        pad_r = np.zeros_like(t, dtype=np.float32)
        for j, m in enumerate(notes):
            f = m2f(m)
            # Subtle stereo detune
            pad_l += np.sin(2 * np.pi * (f * 0.9985) * t + j * 0.4)
            pad_r += np.sin(2 * np.pi * (f * 1.0015) * t + j * 1.1)
        pad_l = butter_filter(pad_l / len(notes), 1100.0, "low", 3) * env * 0.13
        pad_r = butter_filter(pad_r / len(notes), 1100.0, "low", 3) * env * 0.13
        add_stereo(mix, pad_l, bar_start, 1.0, 0.0)
        add_stereo(mix, pad_r, bar_start, 0.0, 1.0)

        # Warm pulsing sub bass
        bf = m2f(basses[bar % len(basses)])
        for sub_beat in [0, 1.5, 2.5, 3.0]:
            bt_dur = beat_s * 0.85
            tt = np.arange(int(SR * bt_dur)) / SR
            b_env = (1.0 - np.exp(-tt * 140.0)) * np.exp(-tt * 4.5)
            b_sig = (np.sin(2 * np.pi * bf * tt) + 0.18 * np.sin(2 * np.pi * bf * 2 * tt)) * b_env * 0.20
            add_stereo(mix, b_sig, bar_start + sub_beat * beat_s, 1.0, 1.0)

        # Light melodic tech arpeggio plucks (16th pattern)
        arp_pattern = [0, 2, 1, 3, 2, 4, 3, 2]
        for k, idx in enumerate(arp_pattern):
            note_m = notes[idx % len(notes)] + 12
            pl = synth_pluck(m2f(note_m), dur=0.38) * (0.048 if k % 2 == 0 else 0.032)
            pan_l = 0.72 if k % 2 == 0 else 0.38
            pan_r = 1.0 - pan_l + 0.12
            add_stereo(mix, pl, bar_start + k * (beat_s / 2.0), pan_l, pan_r)

    # 2. Tight, light modern drum groove
    total_steps = int(math.ceil(total_dur / step_s))
    for s in range(total_steps):
        ts = s * step_s
        step_in_bar = s % 16
        # Soft kick on 0, 6, 10 (modern electronic pulse)
        if step_in_bar in (0, 6, 10):
            gain = 0.72 if step_in_bar == 0 else 0.50
            add_stereo(mix, kick * gain, ts, 1.0, 1.0)
        # Soft snap/clap on 4, 12 (beats 2 and 4)
        if step_in_bar in (4, 12):
            add_stereo(mix, clap * 0.75, ts, 0.95, 1.05)
        # Crisp hats
        if step_in_bar % 2 == 0:
            vel = 0.9 if step_in_bar % 4 == 2 else 0.55
            h = hat_o if step_in_bar == 14 else hat_c
            add_stereo(mix, h * vel, ts, 0.65 if step_in_bar % 4 == 0 else 1.0, 1.0 if step_in_bar % 4 == 0 else 0.65)

    # Keep midrange carved softly so Hindi voice cuts right through
    mix = butter_filter(mix, 5200.0, "low", 2)

    # Subtle fade in (0.2s) and fade out (0.9s)
    fade_in = int(0.20 * SR)
    fade_out = int(0.95 * SR)
    mix[:fade_in] *= np.linspace(0.0, 1.0, fade_in)[:, None]
    mix[-fade_out:] *= np.linspace(1.0, 0.0, fade_out)[:, None]

    # Add crisp transition SFX at scene entries
    for t_step in sfx_times.get("steps", []):
        sfx = synth_pop_whoosh(rng, dur=0.26, pitch_up=True)
        add_stereo(mix, sfx, max(0.0, t_step - 0.08), 0.85, 0.95)

    for t_chime in sfx_times.get("chimes", []):
        ch = synth_chime()
        add_stereo(mix, ch, max(0.0, t_chime), 0.9, 1.0)

    return mix


def compute_duck_envelope(voice_mono: np.ndarray, floor=0.38, ceil=0.88) -> np.ndarray:
    # RMS envelope with smooth attack/release for gentle sidechain ducking
    sq = voice_mono ** 2
    win = int(0.04 * SR)
    kernel = np.ones(win, dtype=np.float32) / win
    rms = np.sqrt(np.convolve(sq, kernel, mode="same") + 1e-12)
    active = np.clip((rms - 0.015) / 0.06, 0.0, 1.0)
    # Smooth release so beat doesn't pump awkwardly between syllables
    smooth = np.zeros_like(active)
    att = math.exp(-1.0 / (0.03 * SR))
    rel = math.exp(-1.0 / (0.32 * SR))
    val = 0.0
    for i in range(0, len(active), 128):
        blk = float(active[i : i + 128].max())
        coef = att if blk > val else rel
        val = coef * val + (1.0 - coef) * blk
        smooth[i : i + 128] = val
    return ceil - (ceil - floor) * smooth


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    total_dur = manifest["total_duration"]
    n_samples = int(math.ceil(total_dur * SR))

    voice_track = np.zeros(n_samples, dtype=np.float32)
    step_times = []
    chime_times = []
    for seg in manifest["segments"]:
        w = read_mono_wav(Path(seg["wav"]))
        i0 = int(round(seg["start"] * SR))
        n = min(len(w), n_samples - i0)
        voice_track[i0 : i0 + n] += w[:n]
        if seg["id"].startswith("step"):
            step_times.append(seg["start"])
        if seg["id"] == "outro":
            chime_times.append(seg["start"] - 0.05)

    # Save raw concatenated voice track (for ffmpeg voice polish)
    voice_raw_path = AUDIO_DIR / "voice_raw.wav"
    voice_proc_path = AUDIO_DIR / "voice_proc.wav"
    wavfile.write(str(voice_raw_path), SR, np.clip(voice_track * 32767, -32768, 32767).astype(np.int16))

    # Crisp broadcast EQ + gentle compression on voice-over
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(voice_raw_path),
            "-af",
            "highpass=f=85,equalizer=f=220:t=q:w=1.2:g=1.5,"
            "equalizer=f=3200:t=q:w=1.1:g=3.0,"
            "acompressor=threshold=-18dB:ratio=3:attack=8:release=110:makeup=3dB,"
            "alimiter=limit=0.92",
            "-ar",
            str(SR),
            "-ac",
            "1",
            str(voice_proc_path),
        ]
    )

    voice_proc = read_mono_wav(voice_proc_path)
    if len(voice_proc) < n_samples:
        voice_proc = np.pad(voice_proc, (0, n_samples - len(voice_proc)))
    else:
        voice_proc = voice_proc[:n_samples]

    # Build light tech beat + SFX
    music = build_tech_beat(total_dur, {"steps": step_times, "chimes": chime_times})
    # Scale music gently under voice using smooth sidechain envelope
    duck = compute_duck_envelope(voice_proc, floor=0.22, ceil=0.52)
    music_ducked = music * duck[:, None]

    # Combine stereo mix (voice centered, beat lush stereo underneath)
    master = music_ducked.copy()
    master[:, 0] += voice_proc * 0.96
    master[:, 1] += voice_proc * 0.96

    peak = float(np.max(np.abs(master))) + 1e-8
    if peak > 0.95:
        master *= 0.95 / peak

    # Save beat-only and raw mix, then loudnorm to -14 LUFS for Instagram Reels
    beat_only_path = AUDIO_DIR / "tech_beat.wav"
    mix_raw_path = AUDIO_DIR / "mix_raw.wav"
    final_wav_path = AUDIO_DIR / "final_mix.wav"
    final_m4a_path = AUDIO_DIR / "final_mix.m4a"

    beat_peak = float(np.max(np.abs(music))) + 1e-8
    wavfile.write(str(beat_only_path), SR, np.clip((music / beat_peak * 0.8) * 32767, -32768, 32767).astype(np.int16))
    wavfile.write(str(mix_raw_path), SR, np.clip(master * 32767, -32768, 32767).astype(np.int16))

    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(mix_raw_path),
            "-af",
            "loudnorm=I=-14:TP=-1.0:LRA=9",
            "-ar",
            str(SR),
            "-ac",
            "2",
            str(final_wav_path),
        ]
    )
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(final_wav_path),
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(final_m4a_path),
        ]
    )

    print(f"Final audio mix ready: {final_m4a_path} ({total_dur:.2f}s)")


if __name__ == "__main__":
    main()
