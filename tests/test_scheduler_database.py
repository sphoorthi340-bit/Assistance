from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock

from backend.database import DatabaseManager
from backend.scheduler import JarvisScheduler
from configs.settings import JarvisSettings
from state.analytics_manager import AnalyticsManager


class ScheduledStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.settings = JarvisSettings(project_root=Path(self.temp.name))
        self.db = DatabaseManager(self.settings)
        self.addCleanup(self.db._connect().close)

    def test_backup_contains_committed_wal_data_and_is_independent(self):
        self.db._connect().execute('PRAGMA wal_autocheckpoint=0')
        identifier = self.db.create_conversation('Fixture title')
        path = Path(self.db.backup())
        self.assertEqual(path.parent, Path(self.temp.name) / 'backups')
        with sqlite3.connect(path) as snapshot:
            self.assertEqual(snapshot.execute('PRAGMA integrity_check').fetchone()[0], 'ok')
            self.assertEqual(snapshot.execute('SELECT title FROM conversations WHERE id=?', (identifier,)).fetchone()[0], 'Fixture title')
        self.db.create_conversation('Later fixture')
        with sqlite3.connect(path) as snapshot:
            self.assertEqual(snapshot.execute('SELECT count(*) FROM conversations').fetchone()[0], 1)
        self.assertNotEqual(path, Path(self.db.backup()))

    def test_daily_status_keeps_overdue_goals_active(self):
        identifier = 'goal-fixture'
        self.db.create_goal(goal_id=identifier, title='Overdue fixture', deadline='2000-01-01')
        scheduler = JarvisScheduler.__new__(JarvisScheduler)
        scheduler._db = self.db
        scheduler._analytics_manager = AnalyticsManager(self.db)
        result = scheduler._check_daily_status()
        self.assertEqual(result['overdue_goals'], 1)
        self.assertEqual(self.db.get_goal(identifier)['status'], 'active')

    def test_backup_job_invokes_supported_snapshot(self):
        scheduler = JarvisScheduler.__new__(JarvisScheduler)
        scheduler._db = self.db
        scheduler._backup_database()
        self.assertEqual(len(list((Path(self.temp.name) / 'backups').glob('*.db'))), 1)
