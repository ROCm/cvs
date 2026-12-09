import os
import tempfile
import unittest
from unittest import mock

from cvs.core.acceptance import report as rp


class FakeAttempt:
    def __init__(self, path):
        self.path = path


class TestReport(unittest.TestCase):
    def test_available_when_the_command_answers(self):
        with mock.patch.object(rp, 'capture_cvs', return_value=(0, 'usage')) as capture:
            self.assertTrue(rp.report_available())
        capture.assert_called_once_with('consolidate-report', '--help')
        with mock.patch.object(rp, 'capture_cvs', return_value=(2, "invalid choice: 'consolidate-report'")):
            self.assertFalse(rp.report_available())
        with mock.patch.object(rp, 'capture_cvs', side_effect=FileNotFoundError('no cvs')):
            self.assertFalse(rp.report_available())

    def test_build_report_on_the_attempt_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(rp, 'run_cvs', return_value=0) as run, mock.patch('builtins.print'):
                folder, code = rp.build_report(FakeAttempt(tmp))
            self.assertEqual((folder, code), (os.path.join(tmp, 'report'), 0))
            self.assertTrue(os.path.isdir(folder))
            run.assert_called_once_with('consolidate-report', '--log-dir', tmp, '--output', folder)


if __name__ == '__main__':
    unittest.main()
