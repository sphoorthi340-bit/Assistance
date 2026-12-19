import unittest
from unittest.mock import Mock
from backend.s4_roles import S4RoleManager
from configs.settings import JarvisSettings


class RoleHealthTests(unittest.TestCase):
    def setUp(self):
        self.ollama = Mock()
        self.studio = Mock()
        self.ollama.check_health.return_value = {'status': 'healthy', 'available_models': ['llama3.2:1b']}
        self.studio.check_health.return_value = {'status': 'healthy', 'available_models': ['qwen3-4b']}
        settings = JarvisSettings()
        settings.s4.models.rapid.provider = 'ollama'
        settings.s4.models.rapid.model_id = 'llama3.2:1b'
        self.manager = S4RoleManager(self.ollama, self.studio, settings)
        self.ollama.reset_mock()
        self.studio.reset_mock()

    def test_health_report_queries_each_provider_once(self):
        report = self.manager.health_report()
        self.ollama.check_health.assert_called_once()
        self.studio.check_health.assert_called_once()
        self.assertTrue(all(role['available'] for role in report.values()))

    def test_report_refreshes_after_model_unload(self):
        self.assertTrue(self.manager.health_report()['chief']['available'])
        self.studio.check_health.return_value = {'status': 'healthy', 'available_models': []}
        self.assertFalse(self.manager.health_report()['chief']['available'])
        self.assertTrue(self.manager.health_report()['rapid']['available'])

    def test_single_role_checks_one_snapshot_and_handles_unreachable_service(self):
        self.assertTrue(self.manager.is_available('chief'))
        self.studio.check_health.assert_called_once()
        self.studio.check_health.side_effect = ConnectionError('fixture')
        self.assertFalse(self.manager.is_available('chief'))
        self.assertFalse(self.manager.is_available('unknown'))
