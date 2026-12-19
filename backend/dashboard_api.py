"""Read-only, loopback-only dashboard. Serve the UI and API on one origin."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.parse import urlsplit

from backend.logger import get_logger

logger = get_logger(__name__)
PORT = 8765
FRONTEND = Path(__file__).resolve().parent.parent / "frontend"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/css/style.css": ("css/style.css", "text/css; charset=utf-8"),
    "/js/app.js": ("js/app.js", "text/javascript; charset=utf-8"),
}


class DashboardAPIHandler(BaseHTTPRequestHandler):
    """No filesystem browsing, wildcard CORS, or remote Host names."""

    def _reply(self, status, payload, content_type="application/json; charset=utf-8"):
        body = json.dumps(payload).encode("utf-8") if isinstance(payload, dict) else payload
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_GET(self):
        port = self.server.server_address[1]
        authorities = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in authorities:
            self._reply(403, {"error": "Local dashboard host required"})
            return
        origin = self.headers.get("Origin")
        if origin and origin not in {f"http://{a}" for a in authorities}:
            self._reply(403, {"error": "Cross-origin access denied"})
            return
        path = urlsplit(self.path).path
        try:
            if path in ASSETS:
                filename, content_type = ASSETS[path]
                self._reply(200, (FRONTEND / filename).read_bytes(), content_type)
                return
            if path == "/api/academic":
                data = self.server.academic_manager.get_dashboard_summary()
            elif path == "/api/roadmap":
                data = self.server.ms_roadmap.get_dashboard_summary()
            elif path == "/api/focus":
                data = self.server.focus_guard.get_session_stats()
            elif path == "/api/stats":
                daily = self.server.s4_memory.get_daily_log()
                weekly = self.server.s4_memory.get_weekly_state()
                data = {
                    "daily": {
                        "study_hours": daily.total_study_hours,
                        "tasks_completed": len(daily.tasks_completed),
                        "pomodoros": daily.pomodoros_completed,
                        "papers_read": len(daily.papers_read),
                    },
                    "weekly": {
                        "study_hours_total": weekly.study_hours_total,
                        "study_target_hours": weekly.study_target_hours,
                        "tasks_completed": weekly.tasks_completed,
                        "papers_read": weekly.papers_read,
                    },
                }
            else:
                self._reply(404, {"error": "Not found"})
                return
            # Serialize before sending headers so failures return a real error status.
            body = json.dumps(data).encode("utf-8")
            self._reply(200, body)
        except Exception:
            logger.exception("Dashboard API failed")
            self._reply(500, {"error": "Dashboard data unavailable"})

    def do_HEAD(self):
        self.do_GET()

    def log_message(self, format, *args):
        pass


def start_dashboard_api(db, s4_memory, academic_manager, ms_roadmap, focus_guard, port=PORT):
    """Return the server; callers may shutdown() and server_close() on exit.

    Keep this private service on loopback. Remote access needs a separate,
    reviewed authentication design, not a change to the bind address.
    """
    server = ThreadingHTTPServer(("127.0.0.1", port), DashboardAPIHandler)
    server.db = db
    server.s4_memory = s4_memory
    server.academic_manager = academic_manager
    server.ms_roadmap = ms_roadmap
    server.focus_guard = focus_guard
    threading.Thread(target=server.serve_forever, daemon=True).start()
    logger.info("Dashboard: http://127.0.0.1:%d", server.server_address[1])
    return server
