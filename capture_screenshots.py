"""
Capture genuine screenshots of the running Streamlit application inside `screenshots/`.

Uses headless Google Chrome + Chrome DevTools Protocol (CDP) via Python `websockets`.
Captured images:
- screenshots/dashboard.png          (Home page / dashboard)
- screenshots/upload.png             (Image upload and preview)
- screenshots/prediction.png         (Predicted class, confidence & Top 3)
- screenshots/probability_chart.png  (10-class probability bar chart)
- screenshots/performance.png        (Model performance page)
- screenshots/history.png            (Session prediction history)
- screenshots/about.png              (About Project section)

Usage:
    python capture_screenshots.py
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import websockets

BASE_DIR = Path(__file__).resolve().parent
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
SAMPLE_IMAGE = BASE_DIR / "assets" / "sample_inputs" / "airplane_sample.png"
STREAMLIT_PORT = 8513
CDP_PORT = 9231
APP_URL = f"http://localhost:{STREAMLIT_PORT}"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
]


def find_browser() -> str:
    for path in CHROME_CANDIDATES:
        if Path(path).exists():
            return path
    raise FileNotFoundError("Google Chrome or Microsoft Edge was not found for screenshot capture.")


def wait_for_http(url: str, timeout: float = 45.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


class CDPClient:
    def __init__(self, ws):
        self.ws = ws
        self.msg_id = 0

    async def send(self, method: str, params: dict | None = None):
        self.msg_id += 1
        cid = self.msg_id
        payload = {"id": cid, "method": method}
        if params:
            payload["params"] = params
        await self.ws.send(json.dumps(payload))
        while True:
            raw = await self.ws.recv()
            data = json.loads(raw)
            if data.get("id") == cid:
                if "error" in data:
                    raise RuntimeError(f"CDP error in {method}: {data['error']}")
                return data.get("result", {})

    async def eval_js(self, expr: str):
        res = await self.send(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
        )
        return res.get("result", {}).get("value")

    async def screenshot(self, path: Path):
        res = await self.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        path.write_bytes(base64.b64decode(res["data"]))
        print(f"Saved screenshot: {path.name} ({path.stat().st_size:,} bytes)")


async def wait_for_text(cdp: CDPClient, text: str, timeout: float = 45.0):
    deadline = time.time() + timeout
    needle = text.lower()
    while time.time() < deadline:
        found = await cdp.eval_js(
            f"document.body && document.body.innerText.toLowerCase().includes({json.dumps(needle)})"
        )
        if found:
            return True
        await asyncio.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for text: {text}")


async def click_by_text(cdp: CDPClient, selector: str, substring: str):
    js = f"""
    (() => {{
        const els = Array.from(document.querySelectorAll({json.dumps(selector)}));
        const target = els.find(e => (e.innerText || '').includes({json.dumps(substring)}));
        if (target) {{ target.click(); return true; }}
        return false;
    }})()
    """
    ok = await cdp.eval_js(js)
    if not ok:
        raise RuntimeError(f"Could not find {selector} containing {substring!r}")


async def wait_for_idle(cdp: CDPClient, timeout: float = 45.0):
    """Wait until Streamlit finishes any running script rerun."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        running = await cdp.eval_js(
            "!!document.querySelector('[data-testid=\"stStatusWidget\"] button') && "
            "document.querySelector('[data-testid=\"stStatusWidget\"]').innerText.toLowerCase().includes('running')"
        )
        if not running:
            return
        await asyncio.sleep(0.4)


async def run_capture() -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    browser_exe = find_browser()
    print(f"Using browser: {browser_exe}")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    st_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(BASE_DIR / "app.py"),
            "--server.port",
            str(STREAMLIT_PORT),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(BASE_DIR),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    chrome_proc = None
    tmp_profile = Path(tempfile.mkdtemp(prefix="st_cdp_"))
    try:
        print("Waiting for Streamlit server...")
        if not wait_for_http(f"{APP_URL}/_stcore/health", timeout=45):
            raise RuntimeError("Streamlit health endpoint did not respond.")
        print("Streamlit server is healthy!")

        chrome_proc = subprocess.Popen(
            [
                browser_exe,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                f"--user-data-dir={tmp_profile}",
                f"--remote-debugging-port={CDP_PORT}",
                "--window-size=1440,950",
                "about:blank",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        if not wait_for_http(f"http://localhost:{CDP_PORT}/json/list", timeout=25):
            raise RuntimeError("Browser DevTools endpoint did not start.")

        tabs = json.loads(urllib.request.urlopen(f"http://localhost:{CDP_PORT}/json/list").read().decode())
        page_tabs = [t for t in tabs if t.get("type") == "page"]
        ws_url = (page_tabs or tabs)[0]["webSocketDebuggerUrl"]

        async with websockets.connect(ws_url, max_size=50 * 1024 * 1024) as ws:
            cdp = CDPClient(ws)
            await cdp.send("Page.enable")
            await cdp.send("DOM.enable")
            await cdp.send(
                "Emulation.setDeviceMetricsOverride",
                {"width": 1440, "height": 950, "deviceScaleFactor": 1, "mobile": False},
            )

            print("Opening Streamlit app...")
            await cdp.send("Page.navigate", {"url": APP_URL})
            await wait_for_text(cdp, "IMAGE CLASSIFICATION SYSTEM", timeout=45)
            await asyncio.sleep(2.5)
            await cdp.screenshot(SCREENSHOTS_DIR / "dashboard.png")

            # Navigate to Classify Image and wait for file uploader input
            await click_by_text(cdp, 'section[data-testid="stSidebar"] label', "Classify Image")
            await wait_for_text(cdp, "1. Choose an Input Image", timeout=35)

            file_node_id = 0
            for _ in range(30):
                doc = await cdp.send("DOM.getDocument", {"depth": -1})
                file_node = await cdp.send(
                    "DOM.querySelector",
                    {"nodeId": doc["root"]["nodeId"], "selector": 'input[type="file"]'},
                )
                file_node_id = file_node.get("nodeId") or 0
                if file_node_id:
                    break
                await asyncio.sleep(0.5)
            if not file_node_id:
                raise RuntimeError("File uploader input element not found after 15s!")

            await cdp.send(
                "DOM.setFileInputFiles",
                {"nodeId": file_node_id, "files": [str(SAMPLE_IMAGE)]},
            )
            await asyncio.sleep(2.0)
            await wait_for_text(cdp, "Predict Image", timeout=90)
            await asyncio.sleep(2.0)
            await asyncio.sleep(1.5)

            await cdp.eval_js(
                """
                (() => {
                    const els = Array.from(document.querySelectorAll('.section-title'));
                    const target = els.find(e => e.innerText.includes('2. Image Preview'));
                    if (target) target.scrollIntoView({behavior: 'instant', block: 'start'});
                })()
                """
            )
            await asyncio.sleep(1.2)
            await cdp.screenshot(SCREENSHOTS_DIR / "upload.png")

            # Click Predict Image
            await click_by_text(cdp, "button", "Predict Image")
            await wait_for_text(cdp, "Predicted Category", timeout=90)
            await asyncio.sleep(2.5)

            await cdp.eval_js(
                """
                (() => {
                    const els = Array.from(document.querySelectorAll('.section-title'));
                    const target = els.find(e => e.innerText.includes('3. Classification Result'));
                    if (target) target.scrollIntoView({behavior: 'instant', block: 'start'});
                })()
                """
            )
            await asyncio.sleep(1.0)
            await cdp.screenshot(SCREENSHOTS_DIR / "prediction.png")

            await cdp.eval_js(
                """
                (() => {
                    const els = Array.from(document.querySelectorAll('.section-title'));
                    const target = els.find(e => e.innerText.includes('4. Probability Distribution'));
                    if (target) target.scrollIntoView({behavior: 'instant', block: 'start'});
                })()
                """
            )
            await asyncio.sleep(1.0)
            await cdp.screenshot(SCREENSHOTS_DIR / "probability_chart.png")

            # Model Performance page (scroll to top so KPIs + curves are visible)
            await click_by_text(cdp, 'section[data-testid="stSidebar"] label', "Model Performance")
            await wait_for_text(cdp, "Training & Validation Curves", timeout=30)
            await asyncio.sleep(2.0)
            await cdp.eval_js("document.querySelector('[data-testid=\"stAppViewContainer\"]')?.scrollTo(0,0); document.querySelector('section.main')?.scrollTo(0,0); window.scrollTo(0,0);")
            await asyncio.sleep(1.0)
            await cdp.screenshot(SCREENSHOTS_DIR / "performance.png")

            # Prediction History page
            await click_by_text(cdp, 'section[data-testid="stSidebar"] label', "Prediction History")
            await wait_for_text(cdp, "Download History", timeout=30)
            await asyncio.sleep(2.0)
            await cdp.eval_js("document.querySelector('[data-testid=\"stMain\"]')?.scrollTo(0,0); window.scrollTo(0,0);")
            await asyncio.sleep(1.0)
            await cdp.screenshot(SCREENSHOTS_DIR / "history.png")

            # About Model & Project page
            await click_by_text(cdp, 'section[data-testid="stSidebar"] label', "About Model & Project")
            await wait_for_text(cdp, "Project Objectives", timeout=30)
            await asyncio.sleep(2.0)
            await cdp.eval_js("document.querySelector('[data-testid=\"stAppViewContainer\"]')?.scrollTo(0,0); document.querySelector('section.main')?.scrollTo(0,0); window.scrollTo(0,0);")
            await asyncio.sleep(1.0)
            await cdp.screenshot(SCREENSHOTS_DIR / "about.png")

            print("All screenshots captured successfully!")
    finally:
        if chrome_proc:
            chrome_proc.terminate()
            try:
                chrome_proc.wait(timeout=5)
            except Exception:
                chrome_proc.kill()
        st_proc.terminate()
        try:
            out, err = st_proc.communicate(timeout=5)
            if err:
                print("STREAMLIT STDERR:\n", err.decode("utf-8", errors="ignore")[-2000:])
            if out:
                print("STREAMLIT STDOUT:\n", out.decode("utf-8", errors="ignore")[-1000:])
        except Exception:
            st_proc.kill()
        try:
            import shutil
            shutil.rmtree(tmp_profile, ignore_errors=True)
        except Exception:
            pass


if __name__ == "__main__":
    asyncio.run(run_capture())
