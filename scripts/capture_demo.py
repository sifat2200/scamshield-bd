"""Screenshots and a demo video of the static website, saved in docs/media/.

Needs: pip install playwright imageio-ffmpeg, and Microsoft Edge or Chrome.
    python scripts/capture_demo.py
The script serves docs/ on a local port, drives a real browser and records it.
"""
from __future__ import annotations

import functools
import http.server
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import imageio_ffmpeg
from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"
SCAM = "অভিনন্দন! আপনি ৫০,০০০ টাকা জিতেছেন। পুরস্কার পেতে এখনই ক্লিক করুন bit.ly/XXXX"
NORMAL = "ভাই, কাল সকালে ১০টায় মিটিং আছে, ভুলবেন না"


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def serve() -> str:
    handler = functools.partial(Quiet, directory=str(ROOT / "docs"))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_port}/"


def open_page(page: Page, url: str) -> None:
    page.goto(url)
    page.wait_for_selector("#status.ok", timeout=60000)
    page.wait_for_selector("#stats .duo", timeout=60000)
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(700)


def check(page: Page, text: str) -> None:
    page.fill("#text", text)
    page.click("#go")
    page.wait_for_selector("#result:not([hidden])")
    page.wait_for_timeout(1500)


def scroll_to(page: Page, selector: str, wait: int = 1800) -> None:
    page.evaluate("s => document.querySelector(s).scrollIntoView({behavior: 'smooth', block: 'start'})", selector)
    page.wait_for_timeout(wait)


def screenshots(browser, url: str) -> None:
    page = browser.new_page(viewport={"width": 1280, "height": 800})
    open_page(page, url)
    page.screenshot(path=MEDIA / "home.png")
    check(page, SCAM)
    scroll_to(page, "#result")
    page.screenshot(path=MEDIA / "result-scam.png")
    check(page, NORMAL)
    scroll_to(page, "#result")
    page.screenshot(path=MEDIA / "result-normal.png")
    scroll_to(page, "#results")
    page.screenshot(path=MEDIA / "accuracy.png")
    page.close()

    phone = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2, is_mobile=True)
    open_page(phone, url)
    check(phone, SCAM)
    scroll_to(phone, "#result")
    phone.screenshot(path=MEDIA / "mobile.png")
    phone.close()


def video(browser, url: str, tmp: Path) -> tuple[Path, float]:
    size = {"width": 1280, "height": 720}
    context = browser.new_context(viewport=size, record_video_dir=str(tmp), record_video_size=size)
    started = time.monotonic()
    page = context.new_page()
    open_page(page, url)
    skip = max(time.monotonic() - started - 0.5, 0)  # cut the blank frames while the page loads
    page.wait_for_timeout(1500)
    page.click("#text")
    page.type("#text", SCAM, delay=45)
    page.wait_for_timeout(500)
    page.click("#go")
    page.wait_for_timeout(2500)
    scroll_to(page, "#result", 3000)
    scroll_to(page, ".box.full", 2500)
    scroll_to(page, "#check", 1200)
    page.click("#examples .chip:nth-of-type(3)")  # the Banglish OTP example
    page.wait_for_timeout(2500)
    scroll_to(page, "#result", 2500)
    scroll_to(page, "#check", 1200)
    page.click("#examples .chip:nth-of-type(4)")  # a friend's message
    page.wait_for_timeout(2000)
    scroll_to(page, "#result", 2500)
    scroll_to(page, "#results", 3500)
    scroll_to(page, "#how", 2500)
    scroll_to(page, "#check", 1200)
    page.click('[data-lang="en"]')
    page.wait_for_timeout(2500)
    recording = page.video
    context.close()
    return Path(recording.path()), skip


def convert(source: Path, skip: float) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    run = functools.partial(subprocess.run, check=True, capture_output=True)
    run([ffmpeg, "-y", "-ss", f"{skip:.2f}", "-i", str(source), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
         "-movflags", "+faststart", str(MEDIA / "demo.mp4")])
    # A short, small GIF for the README: GitHub shows GIFs inline but not repository videos.
    run([ffmpeg, "-y", "-ss", f"{skip:.2f}", "-t", "16", "-i", str(source), "-vf",
         "fps=8,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse=dither=bayer",
         str(MEDIA / "demo.gif")])


def main() -> None:
    MEDIA.mkdir(parents=True, exist_ok=True)
    url = serve()
    with sync_playwright() as p, tempfile.TemporaryDirectory() as tmp:
        try:
            browser = p.chromium.launch(channel="msedge")
        except Exception:
            browser = p.chromium.launch(channel="chrome")
        screenshots(browser, url)
        convert(*video(browser, url, Path(tmp)))
        browser.close()
    for f in sorted(MEDIA.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
