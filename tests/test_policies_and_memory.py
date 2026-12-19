import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from backend.cloud_llm import CloudLLM
from backend.provider_manager import ProviderManager, HealthStatus
from configs.settings import JarvisSettings
from memory.s4_memory import S4MemoryManager


class PolicyTests(unittest.TestCase):
    def test_local_and_offline_block_even_cached_cloud_health(self):
        for mode in ["local_only_mode", "offline_mode"]:
            settings = JarvisSettings()
            setattr(settings.mode, mode, True)
            manager = ProviderManager(Mock(), settings)
            manager._health_cache["openai"] = HealthStatus("openai", status="healthy")
            with patch.object(manager, "_check_cloud_provider") as network:
                for provider in manager.CLOUD_PROVIDERS:
                    self.assertEqual(manager.check_health(provider).status, "disabled")
                    self.assertFalse(manager.is_available(provider))
                for local in manager.LOCAL_PROVIDERS:
                    manager._health_cache[local] = HealthStatus(local, status="disabled")
                self.assertEqual(manager.get_provider_status_summary()["openai"]["status"], "DISABLED")
                network.assert_not_called()

    def test_cloud_boundary_blocks_before_cache_compression_or_provider_calls(self):
        for mode in ["local_only_mode", "offline_mode"]:
            client = CloudLLM.__new__(CloudLLM)
            client._settings = JarvisSettings()
            setattr(client._settings.mode, mode, True)
            with patch.object(client, "_check_cache") as cache:
                self.assertIsNone(client.complete("private fixture"))
                cache.assert_not_called()

    def test_cloud_cache_has_complete_response_metadata(self):
        client = CloudLLM.__new__(CloudLLM)
        client._settings = JarvisSettings()
        client._check_cache = Mock(return_value={"response_text": "fixture", "provider": "openai", "model": "fixture-model"})
        result = client.complete("fixture")
        self.assertTrue(result.cached)
        self.assertEqual(result.total_duration_ms, 0)

    def test_anthropic_health_lists_models_without_generation(self):
        import sys
        client = Mock()
        client.models.list.return_value.data = []
        sdk = Mock()
        sdk.Anthropic.return_value = client
        manager = ProviderManager(Mock(), JarvisSettings())
        with patch.dict(sys.modules, {"anthropic": sdk}), patch.dict("os.environ", {"ANTHROPIC_API_KEY": "fixture"}):
            self.assertEqual(manager._check_cloud_provider("anthropic").status, "healthy")
        client.models.list.assert_called_once()
        client.messages.create.assert_not_called()


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.memory = S4MemoryManager(self.temp.name)

    def test_daily_weekly_profile_round_trip(self):
        self.memory.record_task_complete("fixture task")
        self.assertIn("fixture task", self.memory.get_daily_log().tasks_completed)
        weekly = self.memory.get_weekly_state()
        weekly.study_hours_total = 4
        self.memory.save_weekly_state(weekly)
        self.assertEqual(self.memory.get_weekly_state().study_hours_total, 4)
        self.memory.update_user_profile({"name": "Fixture"})
        self.assertEqual(self.memory.get_user_profile()["name"], "Fixture")

    def test_failed_replace_preserves_previous_file_and_cleans_temp(self):
        target = Path(self.temp.name) / "record.json"
        target.write_text('{"old":true}')
        with patch("memory.s4_memory.os.replace", side_effect=OSError("fixture failure")):
            with self.assertRaises(OSError):
                self.memory._write_json(str(target), {"new": True})
        self.assertEqual(json.loads(target.read_text()), {"old": True})
        self.assertEqual(list(target.parent.glob(".jarvis-*.tmp")), [])

    def test_serialization_failure_preserves_previous_file(self):
        target = Path(self.temp.name) / "record.json"
        target.write_text('{"old":true}')
        with self.assertRaises(TypeError):
            self.memory._write_json(str(target), {"bad": object()})
        self.assertEqual(json.loads(target.read_text()), {"old": True})
        self.assertEqual(list(target.parent.glob(".jarvis-*.tmp")), [])

    def test_archive_failure_does_not_reset_current_week(self):
        state = self.memory.get_weekly_state()
        with patch.object(self.memory, "aggregate_week_from_daily", return_value=state), patch.object(self.memory, "_write_json", side_effect=OSError("fixture")), patch.object(self.memory, "save_weekly_state") as reset:
            with self.assertRaises(OSError):
                self.memory.archive_week()
            reset.assert_not_called()
