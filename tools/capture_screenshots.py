#!/usr/bin/env python3
"""Capture README screenshots from real runs of MANTA.

Starts a demo server (synthetic control) and a real-model server, drives Chromium
through Playwright, pauses the layer morph at a chosen layer and writes PNGs to
docs/screenshots/.

Environment overrides:
  MANTA_MODEL_PYTHON   Python used for the real-model server (default: this Python)
  MANTA_FORCE_NUMPY=1  Force the NumPy fallback (GPT-2 family and TinyStories/GPT-Neo)
  MANTA_SKIP_STILLS=1  Only regenerate the TinyStories export GIF (skip PNG stills)
  MANTA_CAPTURE_GIF=0  Skip the GIF export
  MANTA_CHROMIUM       Chromium executable (default: /usr/local/bin/chromium)
  MANTA_PLAYWRIGHT_NODE  Node executable for Playwright's driver, if needed
  MANTA_MESA_DIR       Optional Mesa directory for software WebGL (default: /tmp/opencode/mesa)
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
SCRIPT = ROOT / "manta_manifold.py"

DEMO_PORT = 8771
REAL_PORT = 8772
DEMO_URL = f"http://127.0.0.1:{DEMO_PORT}/"
REAL_URL = f"http://127.0.0.1:{REAL_PORT}/"

if os.environ.get("MANTA_PLAYWRIGHT_NODE"):
    os.environ["PLAYWRIGHT_NODEJS_PATH"] = os.environ["MANTA_PLAYWRIGHT_NODE"]


def wait_health(url: str, timeout: float = 20.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url + "api/health", timeout=1) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError(f"Server not reachable: {url}")


def start_server(port: int, demo: bool, python: str, extra_env: dict[str, str] | None, log_path: Path):
    args = [python, "-u", str(SCRIPT), "--no-browser", "--port", str(port), "--verbose"]
    if demo:
        args.append("--demo")
    env = os.environ.copy()
    env["MANTA_BOOTSTRAPPED"] = "1"
    if extra_env:
        env.update(extra_env)
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(args, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return proc, log


def stop_server(proc, log) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=4)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    log.close()


def launch_browser(p):
    args = [
        "--no-sandbox",
        "--disable-dev-shm-usage",
        "--use-gl=angle",
        "--use-angle=gl-egl",
        "--ignore-gpu-blocklist",
        "--disable-gpu-sandbox",
    ]
    env = os.environ.copy()
    mesa = Path(os.environ.get("MANTA_MESA_DIR", "/tmp/opencode/mesa"))
    if mesa.exists():
        lib = str(mesa / "root" / "usr" / "lib")
        env["LD_LIBRARY_PATH"] = lib + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        env["VK_ICD_FILENAMES"] = str(mesa / "root" / "usr" / "share" / "vulkan" / "icd.d" / "lvp_icd.x86_64.json")
    return p.chromium.launch(
        executable_path=os.environ.get("MANTA_CHROMIUM", "/usr/local/bin/chromium"),
        headless=True,
        args=args,
        env=env,
    )


def wait_ready(page, source_includes: str | None = None, timeout: int = 180000) -> None:
    if source_includes:
        js = (
            "document.querySelector('#loader').hidden && "
            "document.querySelector('#beta0').textContent !== '–' && "
            f"document.querySelector('#sourceLine').textContent.includes({json.dumps(source_includes)})"
        )
    else:
        js = "document.querySelector('#loader').hidden && document.querySelector('#beta0').textContent !== '–'"
    page.wait_for_function(js, timeout=timeout)


def set_slider(page, selector: str, value: float) -> None:
    page.eval_on_selector(
        selector,
        "(el, val) => { el.value = String(val); el.dispatchEvent(new Event('input', { bubbles: true })); }",
        value,
    )


def js_click(page, selector: str) -> None:
    page.evaluate("(sel) => { const el = document.querySelector(sel); if (el) el.click(); }", selector)


def click_toggle(page, key: str, on: bool) -> None:
    btn = page.locator(f'#toggleRow .chip-toggle[data-toggle="{key}"]')
    is_on = btn.evaluate("el => el.classList.contains('is-on')")
    if is_on != on:
        js_click(page, f'#toggleRow .chip-toggle[data-toggle="{key}"]')


def pause_at(page, fraction: float, breath_off: bool = True) -> None:
    playing = page.locator("#playBtn").evaluate("el => el.classList.contains('is-playing')")
    if playing:
        js_click(page, "#playBtn")
    set_slider(page, "#layerSlider", fraction)
    js_click(page, '#epsPresets button[data-eps="balanced"]')
    if breath_off:
        click_toggle(page, "breath", False)


def scroll_right_to(page, selector: str) -> None:
    page.eval_on_selector(
        selector,
        "el => el.scrollIntoView({ block: 'start', behavior: 'instant' })",
    )


def main() -> int:
    model_python = os.environ.get("MANTA_MODEL_PYTHON", sys.executable)
    real_env = {"MANTA_NUMPY_GPT2": "1"} if os.environ.get("MANTA_FORCE_NUMPY") == "1" else {}
    skip_stills = os.environ.get("MANTA_SKIP_STILLS") == "1"
    demo_log_path = OUT / "_server_demo.log"
    real_log_path = OUT / "_server_real.log"
    demo_proc, demo_log = start_server(DEMO_PORT, True, sys.executable, None, demo_log_path)
    real_proc, real_log = start_server(REAL_PORT, False, model_python, real_env, real_log_path)
    try:
        wait_health(DEMO_URL)
        wait_health(REAL_URL)
        with sync_playwright() as p:
            browser = launch_browser(p)

            page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
            page.goto(REAL_URL, wait_until="domcontentloaded", timeout=30000)
            wait_ready(page, "Echtes Sprachmodell")
            if not skip_stills:
                pause_at(page, 0.36)
                page.wait_for_timeout(2200)
                page.screenshot(path=str(OUT / "01_manifold_real.png"))
                print("wrote 01_manifold_real.png")

                click_toggle(page, "labels", True)
                js_click(page, '.metric-tab[data-metric="logit"]')
                page.evaluate("document.querySelector('#rightPanel .panel-scroll').scrollTop = 355")
                page.wait_for_timeout(1800)
                page.screenshot(path=str(OUT / "02_research_real.png"))
                print("wrote 02_research_real.png")

            if os.environ.get("MANTA_CAPTURE_GIF", "1") != "0":
                page.select_option("#modelSelect", "roneneldan/TinyStories-8M")
                page.fill(
                    "#promptInput",
                    "A little manta ray named Momo danced in the waves with her friends.",
                )
                page.fill("#seedInput", "7")
                with page.expect_response(
                    lambda r: "/api/analyze" in r.url and r.request.method == "POST", timeout=120000
                ) as resp_info:
                    js_click(page, "#analyzeBtn")
                if resp_info.value.status != 200:
                    raise RuntimeError(f"TinyStories analyze failed with HTTP {resp_info.value.status}")
                wait_ready(page, "TinyStories 8M", timeout=180000)
                page.wait_for_timeout(900)
                page.evaluate("document.querySelector('#rightPanel .panel-scroll').scrollTop = 0")
                click_toggle(page, "labels", True)
                click_toggle(page, "breath", False)
                js_click(page, '#epsPresets button[data-eps="balanced"]')
                page.wait_for_timeout(700)
                js_click(page, "#exportBtn")
                with page.expect_download(timeout=420000) as dl:
                    js_click(page, "#exportGifBtn")
                gif_path = OUT / "05_manifold_real.gif"
                dl.value.save_as(str(gif_path))
                info = page.evaluate("window.__MANTA_LAST_GIF__ || null")
                print("wrote 05_manifold_real.gif", info)
                page.wait_for_timeout(700)
            page.close()

            if not skip_stills:
                demo = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
                demo.goto(DEMO_URL, wait_until="domcontentloaded", timeout=30000)
                wait_ready(demo, "Synthetischer Kontrollfall")
                demo.fill("#seedInput", "7")
                js_click(demo, "#promptFromSeed")
                wait_ready(demo, "Synthetischer Kontrollfall")
                pause_at(demo, 0.42)
                js_click(demo, '.metric-tab[data-metric="h1"]')
                demo.evaluate("document.querySelector('#rightPanel .panel-scroll').scrollTop = 430")
                demo.wait_for_timeout(2200)
                demo.screenshot(path=str(OUT / "03_synthetic_control.png"))
                print("wrote 03_synthetic_control.png")
                demo.close()

                mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=1)
                mobile.goto(DEMO_URL, wait_until="domcontentloaded", timeout=30000)
                wait_ready(mobile, "Synthetischer Kontrollfall")
                mobile.fill("#seedInput", "4")
                js_click(mobile, "#promptFromSeed")
                wait_ready(mobile, "Synthetischer Kontrollfall")
                pause_at(mobile, 0.38)
                mobile.wait_for_timeout(1800)
                mobile.screenshot(path=str(OUT / "04_mobile.png"))
                print("wrote 04_mobile.png")
                mobile.close()

            browser.close()
        if demo_log_path.exists():
            demo_log_path.unlink()
        if real_log_path.exists():
            real_log_path.unlink()
        return 0
    except Exception:
        print("Screenshot capture failed; server logs:", file=sys.stderr)
        for path in (demo_log_path, real_log_path):
            if path.exists():
                print(f"--- {path} ---", file=sys.stderr)
                print(path.read_text(encoding="utf-8")[-4000:], file=sys.stderr)
        return 1
    finally:
        stop_server(demo_proc, demo_log)
        stop_server(real_proc, real_log)


if __name__ == "__main__":
    raise SystemExit(main())
