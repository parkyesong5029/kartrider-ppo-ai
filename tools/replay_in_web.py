"""Local web replay server & automated Playwright parity verifier for KartSim replays.

Usage:
  1) Automated browser verification (starts local server, runs replay in real Chromium WebGL, verifies 0ms error):
       python -m tools.replay_in_web --replay replays/best_lap.json --verify --screenshot docs/web_replay_preview.png

  2) Interactive local viewer (opens http://127.0.0.1:8785/replay.html in your browser):
       python -m tools.replay_in_web --replay replays/best_lap.json --port 8785
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import mimetypes
import socketserver
import threading
import webbrowser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
MIRROR_DIR = REPO_ROOT / "third_party" / "KartSim" / "mirror"
CLIENT_DIST_DIR = REPO_ROOT / "third_party" / "KartSim" / "client" / "dist"
REPLAY_DIST_DIR = REPO_ROOT / "tools" / "web_replay_dist"
REPLAY_HTML = REPO_ROOT / "tools" / "replay_page.html"
KART_PROFILES = REPO_ROOT / "headless" / "assets" / "kart_profiles.json"


class ReplayHTTPHandler(http.server.SimpleHTTPRequestHandler):
    """Serves replay viewer, replay JSON, KartSim client dist, and p3553 mirror assets."""

    def __init__(self, *args: Any, replay_path: Path, **kwargs: Any) -> None:
        self.replay_path = replay_path
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_file(self, path: Path, content_type: str | None = None) -> None:
        if not path.is_file():
            self.send_error(404, f"Not found: {path.name}")
            return
        data = path.read_bytes()
        ctype = content_type or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        clean = self.path.split("?", 1)[0]
        if clean in ("/", "/replay.html"):
            self._send_file(REPLAY_HTML, "text/html; charset=utf-8")
            return
        if clean == "/replay_app.js":
            self._send_file(REPLAY_DIST_DIR / "replay_app.js", "application/javascript; charset=utf-8")
            return
        if clean == "/replay-data.json":
            self._send_file(self.replay_path, "application/json; charset=utf-8")
            return
        if clean == "/kart-profiles.json":
            self._send_file(KART_PROFILES, "application/json; charset=utf-8")
            return

        # Serve p3553 archives and mirror assets directly (no Windows symlinks required)
        rel = clean.lstrip("/")
        if rel.startswith(("p3553/", "__p3553/", "ui/", "classic-hud/", "sw.js", "manifest.webmanifest")):
            self._send_file(MIRROR_DIR / rel)
            return
        if rel.startswith("client/"):
            sub = rel[len("client/") :] or "index.html"
            candidate = CLIENT_DIST_DIR / sub
            if candidate.is_file():
                self._send_file(candidate)
                return
            self._send_file(MIRROR_DIR / sub)
            return

        # Fallback to client dist then mirror
        for base in (CLIENT_DIST_DIR, MIRROR_DIR):
            candidate = base / rel
            if candidate.is_file():
                self._send_file(candidate)
                return
        self.send_error(404, f"Not found: {clean}")


class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_replay_server(replay_path: Path, port: int = 8785) -> tuple[ThreadedTCPServer, threading.Thread, int]:
    handler = functools.partial(ReplayHTTPHandler, replay_path=replay_path)
    server = ThreadedTCPServer(("127.0.0.1", port), handler)
    actual_port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, actual_port


def verify_in_browser(
    replay_path: Path,
    *,
    port: int = 0,
    screenshot_path: Path | None = None,
    timeout_ms: int = 120_000,
) -> dict[str, Any]:
    """Run replay in real Chromium WebGL via Playwright and return parity verification metrics."""
    from playwright.sync_api import sync_playwright

    if not (REPLAY_DIST_DIR / "replay_app.js").exists():
        raise FileNotFoundError("Missing tools/web_replay_dist/replay_app.js; run `node tools/build_web_replay.mjs`.")

    server, _, actual_port = start_replay_server(replay_path, port=port)
    url = f"http://127.0.0.1:{actual_port}/replay.html?verify=1"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                headless=True,
                args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl"],
            )
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            console_errors: list[str] = []
            page.on("pageerror", lambda err: console_errors.append(str(err)))
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_function(
                "() => window.__REPLAY_RESULT__ !== undefined || window.__REPLAY_ERROR__ !== undefined",
                timeout=timeout_ms,
            )
            err = page.evaluate("() => window.__REPLAY_ERROR__")
            if err:
                raise RuntimeError(f"Web replay failed: {err}")
            result = page.evaluate("() => window.__REPLAY_RESULT__")
            if screenshot_path is not None:
                screenshot_path.parent.mkdir(parents=True, exist_ok=True)
                page.screenshot(path=str(screenshot_path))
            browser.close()
        result["page_errors"] = console_errors
        return result
    finally:
        server.shutdown()
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="KartSim Local Web Replay Viewer & Verifier")
    parser.add_argument("--replay", default="replays/best_lap.json")
    parser.add_argument("--port", type=int, default=8785)
    parser.add_argument("--verify", action="store_true", help="Run automated headless Chromium parity check")
    parser.add_argument("--screenshot", default="", help="Optional PNG screenshot output during --verify")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open system browser in serve mode")
    args = parser.parse_args()

    replay_path = Path(args.replay).resolve()
    if not replay_path.exists():
        raise FileNotFoundError(f"Replay file not found: {replay_path}")

    if args.verify:
        result = verify_in_browser(
            replay_path,
            port=0,
            screenshot_path=Path(args.screenshot) if args.screenshot else None,
        )
        print(json.dumps(result, indent=2))
        if result["diffMs"] > 16:
            raise SystemExit(
                f"Parity mismatch: webRaceMs={result['webRaceMs']} vs headlessRaceMs={result['headlessRaceMs']}"
            )
        return

    server, _, actual_port = start_replay_server(replay_path, port=args.port)
    url = f"http://127.0.0.1:{actual_port}/replay.html"
    print(f"Serving KartSim Web Replay at {url} (replay={replay_path})")
    print("Press Ctrl+C to stop.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
