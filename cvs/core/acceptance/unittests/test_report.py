import os
import tempfile
import unittest
from unittest import mock

from cvs.core.acceptance import report as rp


class FakeAttempt:
    def __init__(self, path):
        self.path = path
        self.summary_path = os.path.join(path, 'acceptance_compliance_summary.json')


class FakeRun:
    def __init__(self, name, installer=False):
        self.name = name
        self.installer = installer


class FakeRecord:
    def __init__(self, name, run_dir, installer=False, started=True):
        self.run = FakeRun(name, installer)
        self.run_dir = run_dir
        self.started = started


class FakeExecution:
    def __init__(self, records):
        self.records = records


class FakeDeck:
    def __init__(self, source):
        self.source = source


class TestRunsWithoutDeck(unittest.TestCase):
    def test_runs_whose_folder_holds_no_deck(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = {name: os.path.join(tmp, 'suites', name, 'cvs_runs', 'local-1') for name in ('a', 'b', 'c', 'i')}
            decks = [
                FakeDeck(os.path.join(dirs['a'], 'a_html', 'a_run_deck.json')),
                FakeDeck(os.path.join(dirs['b'], 'b_2026-12-08T101500.zip')),
            ]
            execution = FakeExecution(
                [
                    FakeRecord('i', dirs['i'], installer=True),
                    FakeRecord('a', dirs['a']),
                    FakeRecord('b', dirs['b']),
                    FakeRecord('c', dirs['c']),
                    FakeRecord('d', None, started=False),
                ]
            )
            with mock.patch.object(rp, 'discover', return_value=(decks, 3)) as found:
                self.assertEqual(rp.runs_without_deck(FakeAttempt(tmp), execution), ['c'])
            self.assertEqual(found.call_args[0][0], [rp.Path(tmp)])

    def test_an_unreadable_file_is_not_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = os.path.join(tmp, 'suites', 'a', 'cvs_runs', 'local-1')
            os.makedirs(run_dir)
            with open(os.path.join(run_dir, 'a_2026-12-08T101500.zip'), 'wb') as handle:
                handle.write(b'not a zip')
            execution = FakeExecution([FakeRecord('a', run_dir)])
            self.assertEqual(rp.runs_without_deck(FakeAttempt(tmp), execution), ['a'])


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
            run.assert_called_once_with(
                'consolidate-report',
                '--log-dir',
                tmp,
                '--output',
                folder,
                '--acceptance_summary',
                os.path.join(tmp, 'acceptance_compliance_summary.json'),
            )


if __name__ == '__main__':
    unittest.main()
