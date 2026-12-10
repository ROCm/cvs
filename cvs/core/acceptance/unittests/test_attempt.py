import os
import stat
import tempfile
import unittest
from datetime import datetime

from cvs.core.acceptance.attempt import MANIFEST_COPY, Attempt


class FakeManifest:
    raw = b'{"schema_version": 2}\n'


class TestAttempt(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = os.path.join(self.tmp.name, 'ws')
        self.now = datetime(2026, 12, 8, 9, 30, 5)

    def test_creates_workspace_and_timestamped_folder(self):
        attempt = Attempt.create(self.workspace, now=self.now)
        self.assertEqual(os.path.basename(attempt.path), 'accept-20261208-093005')
        self.assertTrue(os.path.isdir(attempt.path))
        self.assertEqual(attempt.workspace, os.path.abspath(self.workspace))

    def test_second_attempt_in_the_same_second_gets_its_own_folder(self):
        first = Attempt.create(self.workspace, now=self.now)
        second = Attempt.create(self.workspace, now=self.now)
        third = Attempt.create(self.workspace, now=self.now)
        self.assertEqual(
            [os.path.basename(a.path) for a in (first, second, third)],
            ['accept-20261208-093005', 'accept-20261208-093005-2', 'accept-20261208-093005-3'],
        )

    def test_dry_run_folder_is_marked(self):
        attempt = Attempt.create(self.workspace, dry_run=True, now=self.now)
        self.assertEqual(os.path.basename(attempt.path), 'accept-20261208-093005-dry_run')
        self.assertTrue(attempt.dry_run)

    def test_paths(self):
        attempt = Attempt.create(self.workspace, now=self.now)
        self.assertEqual(attempt.use_config_gen_dir('gen'), os.path.join(attempt.path, 'gen'))
        self.assertEqual(attempt.junit_path('rvs_cvs'), os.path.join(attempt.path, 'junit', 'rvs_cvs.xml'))
        self.assertEqual(attempt.suite_workspace('rvs_cvs'), os.path.join(attempt.path, 'suites', 'rvs_cvs'))
        self.assertEqual(attempt.relative(attempt.junit_path('x')), os.path.join('junit', 'x.xml'))
        self.assertTrue(attempt.summary_path.endswith('acceptance_compliance_summary.json'))

    def test_manifest_copy_is_the_bytes_validated_and_read_only(self):
        attempt = Attempt.create(self.workspace, now=self.now)
        previous = os.umask(0o077)
        try:
            path = attempt.save_manifest(FakeManifest())
        finally:
            os.umask(previous)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o400)
        self.assertEqual(os.path.basename(path), MANIFEST_COPY)
        with open(path, 'rb') as handle:
            self.assertEqual(handle.read(), FakeManifest.raw)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode) & 0o222, 0)


if __name__ == '__main__':
    unittest.main()
