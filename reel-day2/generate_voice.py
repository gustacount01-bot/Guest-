import asyncio
import json
import os
import subprocess
from pathlib import Path
import edge_tts

OUT_DIR = Path("/home/antigravity/gustacount01-bot/Guest-/reel-day2/audio")
OUT_DIR.mkdir(parents=True, exist_ok=True)

VOICE = "hi-IN-MadhurNeural"
RATE = "+5%"     # 1.05x energetic speed as requested
PITCH = "+3Hz"   # slightly brighter, confident & energetic delivery
VOLUME = "+5%"

# Spoken text uses Devanagari for natural Hindi/Hinglish pronunciation,
# paired with clean display captions matching the user's Hinglish style.
SEGMENTS = [
    {
        "id": "hook",
        "tts": "क्लॉड से ए आई रील बनाना है? तो बस फॉलो करो ये चार सिंपल स्टेप्स!",
        "display": "Claude se AI Reel banana hai? Toh bas follow karo ye 4 simple steps!",
        "pause_after": 0.42,
    },
    {
        "id": "step1",
        "tts": "स्टेप वन! सबसे पहले क्लॉड ए आई को अपना टॉपिक बताओ, और एक दमदार हुक के साथ स्क्रिप्ट लिखवाओ।",
        "display": "Sabse pehle Claude AI ko apna topic batao aur ek दमदार hook ke saath script likhwao.",
        "step_label": "STEP 01",
        "step_title": "Script + Hook Likhwao",
        "pause_after": 0.46,
    },
    {
        "id": "step2",
        "tts": "स्टेप टू! अब क्लॉड से बोलो कि इस स्क्रिप्ट के अकॉर्डिंग वर्टिकल वीडियो बनाने में हेल्प करो।",
        "display": "Ab Claude se bolo ki is script ke according vertical video banane mein help karo.",
        "step_label": "STEP 02",
        "step_title": "Vertical Video Banao",
        "pause_after": 0.46,
    },
    {
        "id": "step3",
        "tts": "स्टेप थ्री! अपनी वॉइस रिकॉर्ड करो, और वीडियो के साथ ऐड कर दो।",
        "display": "Apni voice record karo aur video ke saath add kar do.",
        "step_label": "STEP 03",
        "step_title": "Voice Record & Sync",
        "pause_after": 0.46,
    },
    {
        "id": "step4",
        "tts": "स्टेप फोर! कैप्शन और ट्रेंडिंग हैशटैग्स जनरेट करो, और अपनी रील पोस्ट कर दो!",
        "display": "Caption aur trending hashtags generate karo aur apni Reel post kar do!",
        "step_label": "STEP 04",
        "step_title": "Caption, Hashtags & Post",
        "pause_after": 0.46,
    },
    {
        "id": "cta",
        "tts": "तो आज ही ट्राय करो, और ऐसे ही ए आई टिप्स के लिए फॉलो करना मत भूलना।",
        "display": "Toh aaj hi try karo aur aise hi AI tips ke liye follow karna mat bhoolna!",
        "pause_after": 0.36,
    },
    {
        "id": "outro",
        "tts": "मिलते हैं कल डे थ्री में!",
        "display": "Milte hain kal Day 3 mein!",
        "pause_after": 0.85,
    },
]


def probe_duration(path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


async def synth_segment(seg: dict) -> dict:
    mp3_path = OUT_DIR / f"{seg['id']}.mp3"
    wav_path = OUT_DIR / f"{seg['id']}.wav"

    words = []
    last_err = None
    for attempt in range(1, 6):
        try:
            words = []
            communicate = edge_tts.Communicate(
                seg["tts"],
                VOICE,
                rate=RATE,
                pitch=PITCH,
                volume=VOLUME,
                boundary="WordBoundary",
            )
            with open(mp3_path, "wb") as f:
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        f.write(chunk["data"])
                    elif chunk["type"] == "WordBoundary":
                        words.append(
                            {
                                "text": chunk["text"],
                                "offset": chunk["offset"] / 10_000_000.0,
                                "duration": chunk["duration"] / 10_000_000.0,
                            }
                        )
            if mp3_path.stat().st_size > 1000:
                last_err = None
                break
        except Exception as e:
            last_err = e
            wait_s = 1.5 * attempt
            print(f"[{seg['id']}] attempt {attempt} failed ({e.__class__.__name__}), retrying in {wait_s:.1f}s...")
            await asyncio.sleep(wait_s)

    if last_err is not None:
        raise last_err

    # Convert to 48kHz mono PCM WAV and trim tiny trailing/leading dead air gently
    subprocess.check_call(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(mp3_path),
            "-af",
            "silenceremove=start_periods=1:start_duration=0.02:start_threshold=-45dB,"
            "areverse,silenceremove=start_periods=1:start_duration=0.04:start_threshold=-45dB,areverse",
            "-ar",
            "48000",
            "-ac",
            "1",
            str(wav_path),
        ]
    )

    dur = probe_duration(wav_path)
    return {
        **seg,
        "wav": str(wav_path),
        "duration": round(dur, 4),
        "word_count": len(words),
        "words": words,
    }


async def main():
    results = []
    cursor = 0.25  # tiny intro lead-in beat before voice kicks in
    for idx, seg in enumerate(SEGMENTS):
        if idx > 0:
            await asyncio.sleep(0.8)
        info = await synth_segment(seg)
        info["start"] = round(cursor, 4)
        info["end"] = round(cursor + info["duration"], 4)
        info["scene_end"] = round(info["end"] + seg["pause_after"], 4)
        cursor = info["scene_end"]
        results.append(info)
        print(
            f"{info['id']:6s}: {info['start']:5.2f}s -> {info['end']:5.2f}s "
            f"(dur={info['duration']:.2f}s, pause={seg['pause_after']:.2f}s, words={info['word_count']})"
        )

    manifest = {
        "voice": VOICE,
        "rate": RATE,
        "pitch": PITCH,
        "intro_lead": 0.25,
        "total_duration": round(cursor, 4),
        "segments": results,
    }
    manifest_path = OUT_DIR / "timeline.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Total Reel duration: {manifest['total_duration']:.2f}s -> {manifest_path}")


if __name__ == "__main__":
    asyncio.run(main())
