"""Real-browser demonstration and visual QA of the running Streamlit app (Module 7).

Drives a local headless Chrome through the DevTools protocol: types development-set
questions, clicks citations, evidence, diagnostics, modes and reset, and saves screenshots
plus the visible answers. It needs a running app and an installed Chrome; it uses the
``websockets`` package already present in the environment (no new dependency).

  python -m streamlit run app.py --server.address 127.0.0.1          # terminal 1
  python -m scripts.demo_ui main http://127.0.0.1:8501 tmp/module7/screenshots
  # service-error demo: a second app with ENTERPRISEMIND_OLLAMA_BASE_URL=http://127.0.0.1:9
  python -m scripts.demo_ui error http://127.0.0.1:8502 tmp/module7/screenshots

Latencies are browser-observed (submit to idle page), not server timings. Questions are
development-set or clearly synthetic; no held-out cases are used.
"""

import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from websockets.sync.client import connect

CHROME = os.environ.get("ENTERPRISEMIND_CHROME", r"C:\Program Files\Google\Chrome\Application\chrome.exe")
DEBUG_PORT = 9333


class Tab:
    """One browser tab (one Streamlit session) controlled over a DevTools websocket."""

    def __init__(self, websocket_url: str) -> None:
        self.socket = connect(websocket_url, max_size=64 * 1024 * 1024, open_timeout=30, legacy=True)
        self.next_id = 0
        self.send("Page.enable")
        self.send("Runtime.enable")

    def send(self, method: str, **params):
        self.next_id += 1
        message_id = self.next_id
        self.socket.send(json.dumps({"id": message_id, "method": method, "params": params}))
        while True:
            reply = json.loads(self.socket.recv(timeout=300))
            if reply.get("id") == message_id:
                if "error" in reply:
                    raise RuntimeError(reply["error"])
                return reply.get("result", {})

    def evaluate(self, expression: str):
        result = self.send("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        return result.get("result", {}).get("value")

    def viewport(self, width: int, height: int) -> None:
        self.send("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)

    def goto(self, url: str) -> None:
        self.send("Page.navigate", url=url)
        self.wait_for("document.querySelector('textarea[data-testid=\"stChatInputTextArea\"]') !== null", 120)
        self.wait_idle()

    def wait_for(self, condition: str, timeout: float) -> None:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.evaluate(f"Boolean({condition})"):
                return
            time.sleep(0.25)
        raise TimeoutError(condition)

    def wait_idle(self, timeout: float = 300) -> None:
        """Script not running: no spinner and the status widget is not in 'running' state."""
        condition = ("document.querySelector('[data-testid=\"stSpinner\"]') === null && "
                     "!document.querySelector('[data-testid=\"stStatusWidget\"]')?.innerText?.includes('Running')")
        deadline = time.time() + timeout
        stable = 0
        while time.time() < deadline:
            stable = stable + 1 if self.evaluate(f"Boolean({condition})") else 0
            if stable >= 6:
                return
            time.sleep(0.25)
        raise TimeoutError("app did not become idle")

    def ask(self, question: str) -> dict:
        before = self.evaluate("document.querySelectorAll('[data-testid=\"stChatMessage\"]').length")
        self.evaluate("document.querySelector('textarea[data-testid=\"stChatInputTextArea\"]').focus()")
        self.send("Input.insertText", text=question)
        started = time.perf_counter()
        for event_type in ("keyDown", "keyUp"):
            self.send("Input.dispatchKeyEvent", type=event_type, key="Enter", code="Enter",
                      windowsVirtualKeyCode=13, nativeVirtualKeyCode=13, text="\r" if event_type == "keyDown" else "")
        self.wait_for(f"document.querySelectorAll('[data-testid=\"stChatMessage\"]').length >= {before} + 2 && "
                      "document.querySelector('[data-testid=\"stSpinner\"]') === null", 600)
        self.wait_idle()
        elapsed = time.perf_counter() - started
        last = self.evaluate("(() => { const m = document.querySelectorAll('[data-testid=\"stChatMessage\"]');"
                             " return m[m.length - 1].innerText; })()")
        return {"question": question, "browser_observed_seconds": round(elapsed, 2), "assistant_text": last}

    def click_text(self, selector: str, text: str, last: bool = True) -> None:
        """Real mouse press at the element centre (React Aria ignores synthetic element.click())."""
        script = ("(() => { const visible = e => { const c = e.cloneNode(true);"
                  " c.querySelectorAll('[data-testid^=\"stIcon\"], [data-testid=\"stExpanderIcon\"]')"
                  ".forEach(i => i.remove()); return c.textContent.trim(); };"
                  f" const items = [...document.querySelectorAll({json.dumps(selector)})]"
                  f".filter(e => visible(e).startsWith({json.dumps(text)}) && e.getBoundingClientRect().width > 0);"
                  f" if (!items.length) return null; const e = items[{'items.length - 1' if last else '0'}];"
                  " e.scrollIntoView({block: 'center'}); const r = e.getBoundingClientRect();"
                  " return [r.left + Math.min(r.width / 2, 40), r.top + r.height / 2]; })()")
        point = self.evaluate(script)
        if not point:
            raise RuntimeError(f"No {selector} starting with {text!r}")
        time.sleep(0.3)
        point = self.evaluate(script)
        for event_type in ("mouseMoved", "mousePressed", "mouseReleased"):
            self.send("Input.dispatchMouseEvent", type=event_type, x=point[0], y=point[1], button="left",
                      clickCount=1)
        time.sleep(0.6)
        self.wait_idle()

    def scroll_to_bottom(self) -> None:
        self.evaluate("(() => { const s = document.querySelector('[data-testid=\"stMain\"]') || "
                      "document.scrollingElement; s.scrollTop = s.scrollHeight; "
                      "document.querySelectorAll('section, div').forEach(e => { if (e.scrollHeight > e.clientHeight + 5)"
                      " e.scrollTop = e.scrollHeight; }); })()")
        time.sleep(0.5)

    def scroll_to_text(self, text: str) -> None:
        self.evaluate(f"(() => {{ const e = [...document.querySelectorAll('summary, p, span, div')]"
                      f".findLast(x => x.innerText && x.innerText.trim().replace(/^[a-z_]+\\n+/, '')"
                      f".startsWith({json.dumps(text)}));"
                      " if (e) e.scrollIntoView({block: 'start'}); })()")
        time.sleep(0.5)

    def screenshot(self, path: Path) -> None:
        data = self.send("Page.captureScreenshot", format="png")["data"]
        path.write_bytes(base64.b64decode(data))

    def body_text(self) -> str:
        return self.evaluate("document.body.innerText")

    def requested_hosts(self) -> list[str]:
        return self.evaluate("[...new Set(performance.getEntriesByType('resource')"
                             ".map(e => new URL(e.name).host))]")


def open_tab(url: str = "about:blank") -> Tab:
    """Each new tab gets its own Streamlit session, like a separate browser user."""
    request = urllib.request.Request(f"http://127.0.0.1:{DEBUG_PORT}/json/new?{url}", method="PUT")
    target = json.loads(urllib.request.urlopen(request, timeout=30).read())
    return Tab(target["webSocketDebuggerUrl"])


def launch_chrome(profile: Path) -> subprocess.Popen:
    process = subprocess.Popen([CHROME, "--headless=new", f"--remote-debugging-port={DEBUG_PORT}",
                                f"--user-data-dir={profile}", "--no-first-run", "--disable-extensions",
                                "--window-size=1400,1000", "about:blank"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{DEBUG_PORT}/json/version", timeout=2)
            return process
        except OSError:
            time.sleep(0.5)
    raise TimeoutError("Chrome DevTools endpoint did not start")


CHAT_MESSAGE_COUNT = "document.querySelectorAll('[data-testid=\"stChatMessage\"]').length"
LEAVE_QUESTION = "How many earned leave days does a regular full-time employee accrue per completed month?"
PASSWORD_QUESTION = "What is the minimum password length and is MFA mandatory?"
TRIP_QUESTION = ("For a domestic trip to Pune estimated at INR 30,000, what approvals, hotel room cap and "
                 "claim deadline apply?")
WELCOME_MARKER = "Try a question"


def record_step(record: dict, scenario: str, result: dict) -> None:
    record["steps"].append({"scenario": scenario, **result})


def demo_answer_follow_up_and_diagnostics(tab: Tab, record: dict, out: Path) -> None:
    """Direct question with an opened citation, a follow-up, then evidence and diagnostics."""
    tab.viewport(1400, 1500)
    record_step(record, "direct_factual_reranked", tab.ask(LEAVE_QUESTION))
    tab.click_text("summary", "E1")
    tab.scroll_to_text("Sources")
    tab.screenshot(out / "02_grounded_answer_citation.png")
    record_step(record, "carry_forward_follow_up", tab.ask("What about carry-forward and its expiry?"))
    tab.scroll_to_bottom()
    tab.screenshot(out / "03_multi_turn.png")
    tab.click_text("label", "Developer diagnostics")
    tab.click_text("summary", "Retrieved evidence")
    tab.click_text("summary", "Request diagnostics")
    tab.scroll_to_text("Retrieved evidence")
    tab.screenshot(out / "04_evidence_and_diagnostics.png")
    tab.scroll_to_text("Request diagnostics")
    tab.screenshot(out / "04b_diagnostics_table.png")
    tab.click_text("label", "Developer diagnostics")  # switch it off again


def demo_unanswerable(tab: Tab, record: dict, out: Path) -> None:
    record_step(record, "unanswerable", tab.ask("What is the current salary of the head of engineering?"))
    tab.scroll_to_bottom()
    tab.screenshot(out / "05_insufficient_evidence.png")


def demo_second_session(tab: Tab, url: str, record: dict, out: Path) -> None:
    """A second tab is a separate Streamlit session: it must start empty and without context."""
    other = open_tab()
    other.viewport(1400, 1000)
    other.goto(url)
    record["isolation"] = {"second_session_shows_welcome": WELCOME_MARKER in other.body_text()}
    record_step(record, "second_session_follow_up_without_context", other.ask("What about carry-forward?"))
    other.screenshot(out / "06_second_session.png")
    record["isolation"]["first_session_still_has_transcript"] = "carry-forward and its expiry" in tab.body_text()


def demo_reset(tab: Tab, record: dict) -> None:
    # M7-05: count real chat-message elements. Searching the whole page for the old question
    # gave a false "still present" because the welcome screen offers it as an example button.
    tab.click_text("button", "New conversation")
    record["reset"] = {"welcome_back": WELCOME_MARKER in tab.body_text(),
                       "chat_messages_after_reset": tab.evaluate(CHAT_MESSAGE_COUNT)}
    record_step(record, "follow_up_after_reset", tab.ask("What about its expiry?"))


def demo_multi_document_and_modes(tab: Tab, record: dict, out: Path) -> None:
    tab.click_text("button", "New conversation")
    record_step(record, "multi_document_reranked", tab.ask(TRIP_QUESTION))
    tab.scroll_to_bottom()
    tab.screenshot(out / "07_multi_document.png")
    for mode in ("Baseline", "Hybrid", "Reranked"):
        tab.click_text("button", "New conversation")
        tab.click_text("label", mode)
        record_step(record, f"mode_{mode.lower()}", tab.ask(PASSWORD_QUESTION))
    tab.scroll_to_bottom()
    tab.screenshot(out / "08_mode_reranked.png")


def demo_narrow_width(url: str, record: dict, out: Path) -> None:
    narrow = open_tab()
    narrow.viewport(420, 900)
    narrow.goto(url)
    narrow.screenshot(out / "09_narrow_welcome.png")
    narrow.viewport(420, 1400)
    record_step(record, "narrow_width_direct", narrow.ask("When must I report a lost company laptop and to whom?"))
    narrow.scroll_to_bottom()
    narrow.screenshot(out / "09b_narrow_answer.png")


def main_flow(url: str, out: Path) -> dict:
    record: dict = {"url": url, "steps": []}
    tab = open_tab()
    tab.viewport(1400, 1000)
    tab.goto(url)
    tab.screenshot(out / "01_welcome.png")
    demo_answer_follow_up_and_diagnostics(tab, record, out)
    demo_unanswerable(tab, record, out)
    demo_second_session(tab, url, record, out)
    demo_reset(tab, record)
    demo_multi_document_and_modes(tab, record, out)
    record["requested_hosts"] = tab.requested_hosts()  # expected: only the local app
    demo_narrow_width(url, record, out)
    return record


def error_flow(url: str, out: Path) -> dict:
    """Run against an app whose model base URL is unreachable; expects a safe service error."""
    tab = open_tab()
    tab.viewport(1400, 1000)
    tab.goto(url)
    record: dict = {"url": url, "steps": []}
    record_step(record, "model_service_unavailable", tab.ask(PASSWORD_QUESTION))
    tab.screenshot(out / "10_service_error.png")
    record["requested_hosts"] = tab.requested_hosts()
    return record


def main() -> int:
    scenario_set, app_url, output = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    output.mkdir(parents=True, exist_ok=True)
    chrome = launch_chrome(Path("tmp/module7/chrome-profile").resolve())  # throwaway profile
    try:
        flow = main_flow if scenario_set == "main" else error_flow
        outcome = flow(app_url, output)
    finally:
        chrome.terminate()
    result_path = output / f"browser_qa_{scenario_set}.json"
    result_path.write_text(json.dumps(outcome, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(outcome, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
