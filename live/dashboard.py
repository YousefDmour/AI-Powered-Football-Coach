"""Local dashboard serving the existing Python replay engine, without dependencies."""

import argparse
import json
import math
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from live.replay import Replay, load_events
from project_paths import EVENTS_FILE, VISION_OUTPUT_DIR

ASSETS = Path(__file__).resolve().parent / "web"
# Prefer the verified review video when its complete local bundle is available.
_CONTEXT_BUNDLE = VISION_OUTPUT_DIR / "possession_v2" / "control_context_final" / "bundle"
_CONTROL_BUNDLE = (_CONTEXT_BUNDLE if all((_CONTEXT_BUNDLE / name).is_file()
                                        for name in ("clip.webm", "data.json"))
                   else VISION_OUTPUT_DIR / "possession_v2" / "control_final" / "bundle")
_REVIEW_BUNDLE = (_CONTROL_BUNDLE if all((_CONTROL_BUNDLE / name).is_file()
                                        for name in ("clip.webm", "data.json"))
                  else VISION_OUTPUT_DIR / "video_dashboard_minute_001" / "bundle_medium_verified")
_FAST_BUNDLE = VISION_OUTPUT_DIR / "fusion_demand_012" / "bundle"
_REVIEW_BUNDLE = (_FAST_BUNDLE if all((_FAST_BUNDLE / name).is_file()
                                    for name in ("clip.webm", "data.json")) else _REVIEW_BUNDLE)
VISION_BUNDLE = (_REVIEW_BUNDLE if all((_REVIEW_BUNDLE / name).is_file()
                                    for name in ("clip.webm", "data.json"))
                 else VISION_OUTPUT_DIR / "video_dashboard" / "bundle")


class DashboardSession:
    """One shared local replay. Each request settles the previous clock interval."""

    def __init__(self, events, speed=60, clock=time.monotonic):
        self.events = events
        self.clock = clock
        self.lock = threading.RLock()
        self.initial_speed = speed
        self.reset()

    def reset(self):
        self.replay = Replay(self.events, speed=self.initial_speed)
        self.replay.advance(0)
        self.replay.paused = True
        self.alerts = []
        self.run_id = uuid.uuid4().hex
        self.updated_at = self.clock()

    def _advance(self):
        now = self.clock()
        alerts = self.replay.advance(max(0, now - self.updated_at))
        self.updated_at = now
        for alert in alerts:
            self.alerts.append({"id": len(self.alerts) + 1, **alert})

    def snapshot(self):
        with self.lock:
            self._advance()
            return {
                "source": "simulated_event_replay", "run_id": self.run_id,
                "paused": self.replay.paused, "completed": self.replay.finished,
                "speed": self.replay.speed, "total_events": len(self.events),
                "statistics": self.replay.state.snapshot(), "alerts": list(self.alerts),
            }

    def control(self, action, speed=None):
        # Validate before advancing or mutating the session.
        if action not in {"play", "pause", "reset", "speed"}:
            raise ValueError("Unknown control action")
        if action == "speed":
            if isinstance(speed, bool) or not isinstance(speed, (int, float)):
                raise ValueError("Speed must be a number")
            if not math.isfinite(speed) or not 1 <= speed <= 600:
                raise ValueError("Speed must be between 1 and 600")
        with self.lock:
            self._advance()
            if action == "reset":
                self.reset()
            elif action == "speed":
                self.replay.speed = speed
            else:
                self.replay.paused = action == "pause"
            return self.snapshot()


def handler_for(session, vision_bundle=None):
    bundle = VISION_BUNDLE if vision_bundle is None else vision_bundle
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 15

        def handle(self):
            try:
                super().handle()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # Browser seeks and page closes can cancel a keep-alive socket.

        def log_message(self, *_args):
            pass

        def respond(self, body, content_type, status=200, download=False):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if self.close_connection:
                self.send_header("Connection", "close")
            if download:
                self.send_header("Content-Disposition", 'attachment; filename="match-analysis.json"')
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, value, status=200, download=False):
            self.respond(json.dumps(value, ensure_ascii=False).encode("utf-8"),
                         "application/json; charset=utf-8", status, download)

        def send_video(self):
            path = bundle / "clip.webm"
            try:
                video = path.open("rb")
            except FileNotFoundError:
                self.send_json({"error": "Video replay bundle has not been prepared"}, 404)
                return
            with video:
                size = video.seek(0, 2)
                start, end = 0, size - 1
                request = self.headers.get("Range")
                if request:
                    match = re.fullmatch(r"bytes=(\d{0,20})-(\d{0,20})", request)
                    if match and match.group(1):
                        start = int(match.group(1))
                        if match.group(2):
                            end = min(end, int(match.group(2)))
                    elif match and match.group(2):
                        start = max(0, size - int(match.group(2)))
                    else:
                        start = size
                    if start > end:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return

                self.send_response(206 if request else 200)
                self.send_header("Content-Type", "video/webm")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Length", str(end - start + 1))
                self.send_header("X-Content-Type-Options", "nosniff")
                if request:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                self.end_headers()
                video.seek(start)
                remaining = end - start + 1
                try:
                    while remaining:
                        chunk = video.read(min(remaining, 256 * 1024))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        remaining -= len(chunk)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    # Seeking can cancel a range request while it is in flight.
                    pass

        def do_GET(self):
            if self.path in {"/api/state", "/api/export"}:
                self.send_json(session.snapshot(), download=self.path == "/api/export")
                return
            if self.path == "/vision/clip.webm":
                self.send_video()
                return
            if self.path == "/vision/data.json":
                try:
                    body = (bundle / "data.json").read_bytes()
                except FileNotFoundError:
                    self.send_json({"error": "Video replay bundle has not been prepared"}, 404)
                    return
                self.respond(body, "application/json")
                return
            if self.path == "/vision/quality.json":
                from vision.quality_report import load_quality_report
                try:
                    report = load_quality_report(bundle)
                except FileNotFoundError:
                    self.send_json({"error": "No quality report is available for this bundle"}, 404)
                    return
                except (ValueError, KeyError, TypeError) as exc:
                    self.send_json({"error": f"Quality report rejected: {exc}"}, 409)
                    return
                self.send_json(report)
                return
            assets = {"/": ("index.html", "text/html"),
                      "/vision": ("vision.html", "text/html"),
                      "/vision.js": ("vision.js", "text/javascript"),
                      "/app.js": ("app.js", "text/javascript"),
                      "/style.css": ("style.css", "text/css")}
            if self.path not in assets:
                self.send_json({"error": "Not found"}, 404)
                return
            filename, content_type = assets[self.path]
            self.respond((ASSETS / filename).read_bytes(), content_type + "; charset=utf-8")

        def do_POST(self):
            if self.path != "/api/control":
                self.close_connection = True  # An unsupported body has not been consumed.
                self.send_json({"error": "Not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid request size")
                body = self.rfile.read(length)
                # Consume the bounded body before rejecting its origin. Closing
                # with unread request bytes can reset the socket on Windows.
                origin = self.headers.get("Origin")
                if origin and origin != f"http://{self.headers.get('Host')}":
                    self.send_json({"error": "Cross-origin control is not allowed"}, 403)
                    return
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError("Expected a JSON object")
                result = session.control(payload.get("action"), payload.get("speed"))
                self.send_json(result)
            except (ValueError, TypeError) as exc:
                self.close_connection = True  # Invalid lengths can leave unread body bytes.
                self.send_json({"error": str(exc)}, 400)

    return Handler


class DashboardHTTPServer(ThreadingHTTPServer):
    # Media, data and page assets arrive together in a browser burst on Windows.
    request_queue_size = 64


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local simulated live football dashboard")
    parser.add_argument("--events", type=Path, default=EVENTS_FILE)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--vision-bundle", type=Path, default=VISION_BUNDLE)
    args = parser.parse_args(argv)
    session = DashboardSession(load_events(args.events))
    server = DashboardHTTPServer(("127.0.0.1", args.port), handler_for(session, args.vision_bundle))
    print(f"Dashboard: http://127.0.0.1:{server.server_port}", flush=True)
    print("Recorded event replay. Starts paused. Ctrl+C stops the server.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
