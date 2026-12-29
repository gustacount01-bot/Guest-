import http.server
import json
import math
import multiprocessing as mp
import shutil
import socketserver
import subprocess
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = Path("/home/antigravity/gustacount01-bot/Guest-/reel-day2")
AUDIO_DIR = BASE / "audio"
FRAMES_DIR = BASE / "frames"

FPS = 30
WIDTH = 1080
HEIGHT = 1920
WORKERS = 4


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_static_server(directory: Path):
    handler = lambda *args, **kwargs: QuietHandler(*args, directory=str(directory), **kwargs)
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def render_chunk(args):
    worker_id, start_f, end_f, port, timeline, audio_env = args
    url = f"http://127.0.0.1:{port}/template.html"
    t0 = time.time()
    count = end_f - start_f
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-setuid-sandbox",
                "--disable-dev-shm-usage",
                "--font-render-hinting=none",
            ],
        )
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
        page.goto(url, wait_until="load")
        page.evaluate("() => document.fonts.ready")
        page.evaluate("([tl, env]) => window.setupReel(tl, env)", [timeline, audio_env])
        page.wait_for_timeout(150)

        for idx, f in enumerate(range(start_f, end_f)):
            cur_t = f / FPS
            page.evaluate("(t) => window.renderAt(t)", cur_t)
            out_path = FRAMES_DIR / f"frame_{f:05d}.jpg"
            page.screenshot(path=str(out_path), type="jpeg", quality=93)
            if (idx + 1) % 75 == 0 or idx == count - 1:
                print(
                    f"[worker {worker_id}] {idx + 1}/{count} frames ({time.time() - t0:.1f}s)",
                    flush=True,
                )
        browser.close()
    return worker_id, count


def main():
    t0 = time.time()
    if FRAMES_DIR.exists():
        shutil.rmtree(FRAMES_DIR)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    timeline = json.loads((AUDIO_DIR / "timeline.json").read_text(encoding="utf-8"))
    audio_env = json.loads((BASE / "audio_env.json").read_text(encoding="utf-8"))
    total_dur = timeline["total_duration"]
    n_frames = int(math.ceil(total_dur * FPS))

    httpd, port = start_static_server(BASE)
    try:
        chunk_size = math.ceil(n_frames / WORKERS)
        tasks = []
        for w in range(WORKERS):
            s = w * chunk_size
            e = min(n_frames, s + chunk_size)
            if s < e:
                tasks.append((w, s, e, port, timeline, audio_env))

        print(f"Rendering {n_frames} frames ({total_dur:.2f}s @ {FPS}fps) across {len(tasks)} workers...", flush=True)
        with mp.Pool(processes=len(tasks)) as pool:
            pool.map(render_chunk, tasks)
    finally:
        httpd.shutdown()

    render_elapsed = time.time() - t0
    print(f"All {n_frames} frames captured in {render_elapsed:.1f}s. Encoding MP4...", flush=True)

    out_mp4 = BASE / "claude_ai_reel_day2.mp4"
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "warning",
        "-framerate",
        str(FPS),
        "-i",
        str(FRAMES_DIR / "frame_%05d.jpg"),
        "-i",
        str(AUDIO_DIR / "final_mix.m4a"),
        "-vf",
        "scale=in_range=pc:out_range=tv,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-c:a",
        "copy",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.check_call(ffmpeg_cmd)
    shutil.rmtree(FRAMES_DIR, ignore_errors=True)
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"DONE: {out_mp4} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s total", flush=True)


if __name__ == "__main__":
    main()
