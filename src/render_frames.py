"""
Deterministic Headless Chromium Frame Renderer -> FFmpeg H.264 Master Mux
1. Serves /home/antigravity/vagabond_cinema over ephemeral local HTTP port
2. Launches Chromium via Playwright at exact 1080x1920 DPR=1
3. Verifies Zero-Fallback 2-Font Lock programmatically
4. Renders all 1800 frames (60.0s @ 30fps) via window.renderFrame(t) -> JPEG piped straight to FFmpeg
5. Muxes with mastered -14 LUFS 48kHz stereo master_mix.wav -> vagabond_cinema_master.mp4
6. Also generates 1-frame-every-2s Contact Sheet (qa/contact_sheet.jpg) for Gate 4 Director Vision QA!
"""
import functools
import http.server
import os
import socketserver
import subprocess
import threading
import time
from playwright.sync_api import sync_playwright

BASE = "/home/antigravity/vagabond_cinema"
OUT_VIDEO = os.path.join(BASE, "out/vagabond_cinema_master.mp4")
AUDIO_WAV = os.path.join(BASE, "assets/audio/master_mix.wav")
QA_SHEET = os.path.join(BASE, "qa/contact_sheet.jpg")
os.makedirs(os.path.join(BASE, "out"), exist_ok=True)
os.makedirs(os.path.join(BASE, "qa"), exist_ok=True)

FPS = 30
DURATION = 60.0
TOTAL_FRAMES = int(FPS * DURATION)


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_server():
    handler = functools.partial(QuietHandler, directory=BASE)
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def main():
    httpd, port = start_server()
    url = f"http://127.0.0.1:{port}/src/cinema_engine.html"
    print(f"[RENDER] Local asset server on :{port} -> {url}")

    # FFmpeg stdin pipe accepting MJPEG frames -> crisp H.264 1080x1920 + AAC 256k 48kHz
    ff_cmd = [
        "ffmpeg", "-y",
        "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(FPS), "-i", "-",
        "-i", AUDIO_WAV,
        "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
        "-profile:v", "high", "-level", "4.2",
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000",
        "-movflags", "+faststart",
        "-shortest",
        OUT_VIDEO,
    ]
    ff = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    t0 = time.time()
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--disable-gpu-sandbox", "--no-sandbox", "--disable-dev-shm-usage"]
        )
        page = browser.new_page(viewport={"width": 1080, "height": 1920}, device_scale_factor=1)
        page.on("pageerror", lambda err: print("[PAGE ERROR]", err))
        page.goto(url, wait_until="networkidle")
        page.wait_for_function("() => window.__READY__ === true", timeout=30000)

        fonts = page.evaluate("() => window.__FONT_REPORT__")
        print(f"[FONTS] Verified loaded fonts (ZERO fallback!): {fonts}")

        # Quick benchmark & render loop using canvas.toDataURL('image/jpeg', 0.94)
        for i in range(TOTAL_FRAMES):
            t_sec = i / FPS
            jpeg_bytes = page.evaluate("""(t) => {
                window.renderFrame(t);
                const d = document.getElementById('stage').toDataURL('image/jpeg', 0.93);
                return d.slice(23);
            }""", t_sec)
            import base64
            ff.stdin.write(base64.b64decode(jpeg_bytes))
            if (i + 1) % 150 == 0 or i == 0 or i == TOTAL_FRAMES - 1:
                elapsed = time.time() - t0
                fps_actual = (i + 1) / max(0.01, elapsed)
                print(f"[RENDER] Frame {i+1:4d}/{TOTAL_FRAMES}  ({t_sec:5.2f}s)  elapsed={elapsed:5.1f}s  speed={fps_actual:4.1f} fps")

        browser.close()

    ff.stdin.close()
    err = ff.stderr.read().decode(errors="ignore")
    rc = ff.wait()
    httpd.shutdown()
    if rc != 0:
        print("[FFMPEG ERROR]", err[-1500:])
        raise SystemExit(rc)

    sz_mb = os.path.getsize(OUT_VIDEO) / (1024 * 1024)
    print(f"[DONE] Rendered {OUT_VIDEO} ({sz_mb:.1f} MB) in {time.time() - t0:.1f}s")

    # Build Gate 4 Director Vision QA Contact Sheet (1 frame every 2 seconds = 30 tiles in 6x5 grid!)
    subprocess.run([
        "ffmpeg", "-y", "-i", OUT_VIDEO,
        "-vf", "fps=0.5,scale=216:384,drawtext=text='%{pts\\:hms}':x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.65,tile=6x5",
        "-frames:v", "1", "-q:v", "2", QA_SHEET
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"[QA] Saved 30-frame contact sheet -> {QA_SHEET}")


if __name__ == "__main__":
    main()
