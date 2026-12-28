#!/usr/bin/env python3
"""Fast logic/layout smoke test for MANTA (WebGL disabled; no image rendering).

Starts the demo server and, if MANTA_MODEL_PYTHON is set, also a real-model server
(optionally with MANTA_FORCE_NUMPY=1). Uses Playwright/Chromium without WebGL so
the checks run quickly and focus on UI state, labels, export menu and reprojection.

Environment:
  MANTA_MODEL_PYTHON   Python for the real-model server (optional)
  MANTA_FORCE_NUMPY=1  Set MANTA_NUMPY_GPT2=1 for the real-model server
  MANTA_PLAYWRIGHT_NODE  Node executable for Playwright's driver, if needed
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "manta_manifold.py"
DEMO_PORT = 8781
REAL_PORT = 8782

if os.environ.get("MANTA_PLAYWRIGHT_NODE"):
    os.environ["PLAYWRIGHT_NODEJS_PATH"] = os.environ["MANTA_PLAYWRIGHT_NODE"]


def wait_health(url: str, timeout: float = 20.0) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(url + "api/health", timeout=1) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(0.15)
    raise RuntimeError("server not reachable: " + url)


def start(port: int, demo: bool, python: str, extra_env: dict[str, str] | None = None):
    args = [python, "-u", str(SCRIPT), "--no-browser", "--port", str(port)]
    if demo:
        args.append("--demo")
    env = os.environ.copy()
    env["MANTA_BOOTSTRAPPED"] = "1"
    if extra_env:
        env.update(extra_env)
    log_path = ROOT / "docs" / "screenshots" / f"_smoke_{port}.log"
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(args, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    return proc, log, log_path


def stop(proc, log) -> None:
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


def js_click(page, selector: str) -> None:
    page.evaluate("(sel) => { const el = document.querySelector(sel); if (el) el.click(); }", selector)


def wait_ready(page, source: str | None = None, timeout: int = 120000) -> None:
    cond = "document.querySelector('#loader').hidden && document.querySelector('#beta0').textContent !== '–'"
    if source:
        cond += f" && document.querySelector('#sourceLine').textContent.includes({json.dumps(source)})"
    page.wait_for_function(cond, timeout=timeout)


def main() -> int:
    demo_proc, demo_log, demo_log_path = start(DEMO_PORT, True, sys.executable)
    real_python = os.environ.get("MANTA_MODEL_PYTHON")
    real_proc = real_log = real_log_path = None
    if real_python:
        extra = {"MANTA_NUMPY_GPT2": "1"} if os.environ.get("MANTA_FORCE_NUMPY") == "1" else None
        real_proc, real_log, real_log_path = start(REAL_PORT, False, real_python, extra)
    ok = True
    try:
        wait_health(f"http://127.0.0.1:{DEMO_PORT}/")
        if real_proc:
            wait_health(f"http://127.0.0.1:{REAL_PORT}/")
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=os.environ.get("MANTA_CHROMIUM", "/usr/local/bin/chromium"),
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            ctx.add_init_script(
                "const _g = HTMLCanvasElement.prototype.getContext; "
                "HTMLCanvasElement.prototype.getContext = function(t, ...a) { "
                "if (t === 'webgl2' || t === 'webgl') return null; return _g.call(this, t, ...a); };"
            )
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))

            # ---- demo / synthetic ----
            page.goto(f"http://127.0.0.1:{DEMO_PORT}/", wait_until="domcontentloaded")
            wait_ready(page, "Synthetischer Kontrollfall")
            page.wait_for_timeout(500)
            checks = {}
            checks["demo_eyebrow"] = page.locator("#stageEyebrow").inner_text()
            checks["labels_on_visible"] = page.locator(".token-label:not(.is-hidden)").count()
            checks["labels_total"] = page.locator(".token-label").count()
            js_click(page, '#toggleRow .chip-toggle[data-toggle="labels"]')
            page.wait_for_function("document.querySelectorAll('.token-label:not(.is-hidden)').length === 0", timeout=4000)
            checks["labels_off_visible"] = page.locator(".token-label:not(.is-hidden)").count()
            js_click(page, '#toggleRow .chip-toggle[data-toggle="labels"]')
            page.wait_for_function("document.querySelectorAll('.token-label:not(.is-hidden)').length === document.querySelectorAll('.token-label').length", timeout=4000)
            js_click(page, "#exportBtn")
            checks["export_menu_open"] = not page.locator("#exportMenu").is_hidden()
            checks["export_options"] = page.locator(".export-option").count()
            page.keyboard.press("Escape")
            checks["export_menu_closed"] = page.locator("#exportMenu").is_hidden()
            js_click(page, '.metric-tab[data-metric="h1"]')
            page.wait_for_timeout(250)
            checks["h1_barcode_visible"] = not page.locator("#barcodeWrap").is_hidden()
            checks["h1_bars"] = page.locator("#barcode .barcode-bar").count()
            page.fill("#seedInput", "7")
            js_click(page, "#promptFromSeed")
            page.wait_for_timeout(900)
            wait_ready(page, "Synthetischer Kontrollfall")
            page.wait_for_timeout(400)
            checks["seed7_prompt"] = page.locator("#promptInput").input_value()
            boxes = page.evaluate(
                """() => {
                  const rect = (sel) => { const r = document.querySelector(sel).getBoundingClientRect(); return [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)]; };
                  const cta = document.querySelector('.panel-cta').getBoundingClientRect();
                  const red = document.querySelector('#reductionSelect').getBoundingClientRect();
                  return { analyze: rect('#analyzeBtn'), reduction: rect('#reductionSelect'), ctaTop: Math.round(cta.top), redBottom: Math.round(red.bottom), transport: rect('#transport') };
                }"""
            )
            checks["layout_analyze_in_view"] = boxes["analyze"][1] + boxes["analyze"][3] <= 900 and boxes["analyze"][1] >= 0
            checks["layout_reduction_visible"] = boxes["redBottom"] <= boxes["ctaTop"] + 2
            print("DEMO CHECKS:")
            print(json.dumps(checks, ensure_ascii=False, indent=2))
            ok = ok and checks["labels_on_visible"] == checks["labels_total"] and checks["labels_total"] > 0
            ok = ok and checks["labels_off_visible"] == 0
            ok = ok and checks["export_menu_open"] and checks["export_options"] == 2 and checks["export_menu_closed"]
            ok = ok and checks["h1_barcode_visible"] and checks["h1_bars"] > 0
            ok = ok and checks["layout_analyze_in_view"] and checks["layout_reduction_visible"]
            ok = ok and not errors
            if errors:
                print("PAGE ERRORS:", errors)
            page.close()

            # ---- mobile layout ----
            mob = ctx.new_page()
            mob.set_viewport_size({"width": 390, "height": 844})
            mob.goto(f"http://127.0.0.1:{DEMO_PORT}/", wait_until="domcontentloaded")
            wait_ready(mob, "Synthetischer Kontrollfall")
            mob.wait_for_timeout(450)
            mob_checks = mob.evaluate(
                """() => {
                  const r = (sel) => { const b = document.querySelector(sel).getBoundingClientRect(); return [Math.round(b.x), Math.round(b.y), Math.round(b.width), Math.round(b.height)]; };
                  return {
                    overflow: document.documentElement.scrollWidth - window.innerWidth,
                    transport: r('#transport'), exportBtn: r('#exportBtn'), stage: r('#stageHead'),
                    labels: [...document.querySelectorAll('.token-label')].filter(e => !e.classList.contains('is-hidden')).length,
                    title: document.querySelector('#stageTitle').textContent,
                  };
                }"""
            )
            js_click(mob, "#toggleRight")
            mob.wait_for_timeout(450)
            mob_checks["rightPanelOpen"] = mob.locator("#rightPanel").evaluate("el => el.classList.contains('is-open')")
            js_click(mob, "[data-close-panel=\"rightPanel\"]")
            mob.wait_for_timeout(350)
            mob_checks["rightPanelClosed"] = not mob.locator("#rightPanel").evaluate("el => el.classList.contains('is-open')")
            print("MOBILE CHECKS:")
            print(json.dumps(mob_checks, ensure_ascii=False, indent=2))
            ok = ok and mob_checks["overflow"] <= 0
            ok = ok and mob_checks["transport"][1] + mob_checks["transport"][3] <= 844
            ok = ok and mob_checks["exportBtn"][0] + mob_checks["exportBtn"][2] <= 390
            ok = ok and mob_checks["labels"] > 0
            ok = ok and mob_checks["rightPanelOpen"] and mob_checks["rightPanelClosed"]
            mob.close()

            # ---- real model + reprojection ----
            if real_python:
                page = ctx.new_page()
                errors = []
                page.on("pageerror", lambda e: errors.append(str(e)))
                page.goto(f"http://127.0.0.1:{REAL_PORT}/", wait_until="domcontentloaded")
                wait_ready(page, "Echtes Sprachmodell", timeout=180000)
                page.wait_for_timeout(500)
                real_checks = {}
                real_checks["eyebrow"] = page.locator("#stageEyebrow").inner_text()
                real_checks["source"] = page.locator("#sourceLine").inner_text()
                real_checks["labels_visible"] = page.locator(".token-label:not(.is-hidden)").count()
                real_checks["next_token_rows"] = page.locator(".token-bar-row").count()
                real_checks["tabs_enabled"] = page.locator(".metric-tab:not(:disabled)").count()
                with page.expect_response(lambda r: "/api/reproject" in r.url and r.request.method == "POST", timeout=60000) as resp_info:
                    page.select_option("#reductionSelect", "pca_layer")
                resp = resp_info.value
                real_checks["reproject_status"] = resp.status
                page.wait_for_timeout(700)
                real_checks["source_after"] = page.locator("#sourceLine").inner_text()
                js_click(page, '.metric-tab[data-metric="logit"]')
                page.wait_for_timeout(300)
                real_checks["metric_after"] = page.locator("#metricValue").inner_text()
                real_checks["metric_sub"] = page.locator("#metricSub").inner_text()
                print("REAL CHECKS:")
                print(json.dumps(real_checks, ensure_ascii=False, indent=2))
                ok = ok and resp.status == 200
                ok = ok and real_checks["labels_visible"] > 0
                ok = ok and real_checks["next_token_rows"] == 5
                ok = ok and real_checks["tabs_enabled"] == 5
                ok = ok and not errors
                if errors:
                    print("PAGE ERRORS:", errors)
                page.close()
            browser.close()
        return 0 if ok else 1
    finally:
        stop(demo_proc, demo_log)
        if demo_log_path.exists():
            demo_log_path.unlink()
        if real_proc:
            stop(real_proc, real_log)
            if real_log_path.exists():
                real_log_path.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
