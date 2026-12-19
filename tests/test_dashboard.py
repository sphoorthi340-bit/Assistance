"""Real HTTP contract tests; no model, personal data, or external service needed."""
import http.client
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from backend.dashboard_api import start_dashboard_api


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.academic = Mock()
        cls.academic.get_dashboard_summary.return_value = {"exam_mode": False}
        cls.server = start_dashboard_api(None, Mock(), cls.academic, Mock(), Mock(), port=0)
        cls.port = cls.server.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, path, headers=None, method="GET"):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3)
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        result = response.status, dict(response.getheaders()), response.read()
        connection.close()
        return result

    def test_loopback_binding(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_academic_and_query_string(self):
        status, headers, body = self.request("/api/academic?refresh=1")
        self.assertEqual(status, 200)
        self.assertIn(b'"exam_mode": false', body)
        self.assertEqual(headers["Cache-Control"], "no-store")
        self.assertNotIn("Access-Control-Allow-Origin", headers)

    def test_fixed_assets(self):
        for path, mime in [("/", "text/html"), ("/css/style.css", "text/css"), ("/js/app.js", "text/javascript")]:
            with self.subTest(path=path):
                status, headers, body = self.request(path)
                self.assertEqual(status, 200)
                self.assertTrue(headers["Content-Type"].startswith(mime))
                self.assertTrue(body)
        self.assertIn(b"const API_BASE = '/api'", self.request("/js/app.js")[2])

    def test_no_filesystem_access(self):
        for path in ["/../configs/config.yaml", "/data/", "/%2e%2e/main.py", "/api/missing"]:
            self.assertEqual(self.request(path)[0], 404)

    def test_rebinding_host_denied(self):
        self.assertEqual(self.request("/api/academic", {"Host": f"attacker.example:{self.port}"})[0], 403)

    def test_foreign_and_null_origins_denied(self):
        for origin in ["https://attacker.example", "null"]:
            self.assertEqual(self.request("/api/academic", {"Origin": origin})[0], 403)

    def test_same_origin_allowed(self):
        self.assertEqual(self.request("/api/academic", {"Origin": f"http://127.0.0.1:{self.port}"})[0], 200)

    def test_errors_are_500_and_do_not_leak_details(self):
        self.academic.get_dashboard_summary.side_effect = ValueError("private-path")
        try:
            status, _, body = self.request("/api/academic")
            self.assertEqual(status, 500)
            self.assertNotIn(b"private-path", body)
        finally:
            self.academic.get_dashboard_summary.side_effect = None

    def test_stats_contract(self):
        self.server.s4_memory.get_daily_log.return_value = SimpleNamespace(total_study_hours=1.5, tasks_completed=["x"], pomodoros_completed=2, papers_read=[])
        self.server.s4_memory.get_weekly_state.return_value = SimpleNamespace(study_hours_total=5, study_target_hours=10, tasks_completed=3, papers_read=1)
        self.assertIn(b'"study_hours": 1.5', self.request("/api/stats")[2])

    def test_head_and_write_methods(self):
        self.assertEqual(self.request("/", method="HEAD")[2], b"")
        self.assertEqual(self.request("/api/academic", method="POST")[0], 501)


if __name__ == "__main__":
    unittest.main()
