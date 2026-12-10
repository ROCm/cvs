import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from unittest import mock

from cvs.core.acceptance import facts as facts_mod
from cvs.core.acceptance.facts import FACTS_NAME, FactsError, describe_age, prepare_facts

NOW = datetime(2026, 12, 8, 12, 0, 0, tzinfo=timezone.utc)


class FakeAttempt:
    def __init__(self, root):
        self.workspace = os.path.join(root, 'ws')
        os.makedirs(self.workspace)
        self.config_gen_dir = os.path.join(self.workspace, 'accept-1', 'gen')


def facts_document(cluster_sha, node='10.0.0.1', verified=True, generated_at='2026-12-08T10:00:00Z'):
    return {
        '_provenance': {
            'source_node': node,
            'source': 'golden_node' if verified else 'head_node',
            'verified': verified,
            'cluster_file_sha256': cluster_sha,
            'generated_at': generated_at,
        },
        'rocm_version': '6.4.1',
    }


class FactsCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.attempt = FakeAttempt(self.tmp.name)
        self.cluster = os.path.join(self.tmp.name, 'cluster.json')
        with open(self.cluster, 'w', encoding='utf-8') as handle:
            json.dump({'node_dict': {'10.0.0.1': {}, '10.0.0.2': {}}}, handle)
        with open(self.cluster, 'rb') as handle:
            self.cluster_sha = hashlib.sha256(handle.read()).hexdigest()
        self.workspace_file = os.path.join(self.attempt.workspace, FACTS_NAME)
        self.calls = []

    def write_facts(self, document, path=None):
        with open(path or self.workspace_file, 'w', encoding='utf-8') as handle:
            json.dump(document, handle)

    def fake_cvs(self, code=0, verified=True):
        def run(*args, env=None):
            if (env or {}).get('CVS_BETA') != '1':
                raise AssertionError('cvs generate must run with CVS_BETA=1')
            self.calls.append(list(args))
            if code == 0:
                node = args[args.index('--golden_node') + 1] if '--golden_node' in args else '10.0.0.1'
                self.write_facts(facts_document(self.cluster_sha, node, verified), args[args.index('-o') + 1])
            return code

        return mock.patch.object(facts_mod, 'run_cvs', side_effect=run)

    def prepare(self, **kwargs):
        out = io.StringIO()
        with redirect_stdout(out):
            result = prepare_facts(self.attempt, self.cluster, now=NOW, **kwargs)
        return result, out.getvalue()


class TestDetect(FactsCase):
    def test_missing_file_is_detected_into_the_workspace(self):
        with self.fake_cvs():
            result, out = self.prepare(golden_node='10.0.0.2')
        self.assertEqual(
            self.calls,
            [
                [
                    'generate',
                    'detected_config_json',
                    '--template',
                    os.path.join(self.attempt.workspace, 'detected_config_template.json'),
                    '--cluster_file',
                    self.cluster,
                    '--golden_node',
                    '10.0.0.2',
                    '-o',
                    self.workspace_file,
                ]
            ],
        )
        self.assertIn('Detecting the cluster facts', out)
        self.assertFalse(result.provenance['reused'])
        self.assertEqual(result.provenance['source_node'], '10.0.0.2')
        self.assertEqual(result.path, os.path.join(self.attempt.config_gen_dir, FACTS_NAME))
        with open(result.path, encoding='utf-8') as copy, open(self.workspace_file, encoding='utf-8') as original:
            self.assertEqual(copy.read(), original.read())

    def test_without_golden_node_the_flag_is_left_off(self):
        with self.fake_cvs(verified=False):
            result, _ = self.prepare()
        self.assertNotIn('--golden_node', self.calls[0])
        self.assertFalse(result.provenance['verified'])

    def test_detection_failure_stops(self):
        with self.fake_cvs(code=1), self.assertRaises(FactsError) as ctx:
            self.prepare()
        self.assertIn('fact detection failed (exit 1)', str(ctx.exception))

    def test_detection_that_writes_nothing_stops(self):
        with mock.patch.object(facts_mod, 'run_cvs', return_value=0), self.assertRaises(FactsError) as ctx:
            self.prepare()
        self.assertIn('cannot read', str(ctx.exception))

    def test_redetect_keeps_the_old_file(self):
        self.write_facts(facts_document('other-cluster'))
        with self.fake_cvs():
            result, out = self.prepare(redetect=True)
        self.assertEqual(len(self.calls), 1)
        kept = [n for n in os.listdir(self.attempt.workspace) if n.startswith('detected_config_inputs.')]
        self.assertEqual(len(kept), 2)
        self.assertIn('--redetect: kept the old facts file', out)
        self.assertEqual(result.provenance['cluster_file_sha256'], self.cluster_sha)

    def test_redetect_twice_keeps_both_old_files(self):
        self.write_facts(facts_document('a'))
        os.utime(self.workspace_file, (0, 0))
        facts_mod._set_aside(self.workspace_file)
        self.write_facts(facts_document('b'))
        os.utime(self.workspace_file, (0, 0))
        facts_mod._set_aside(self.workspace_file)
        self.assertEqual(len(os.listdir(self.attempt.workspace)), 2)


class TestReuse(FactsCase):
    def test_matching_file_is_reused_and_its_age_printed(self):
        self.write_facts(facts_document(self.cluster_sha))
        with self.fake_cvs():
            result, out = self.prepare()
        self.assertEqual(self.calls, [])
        self.assertTrue(result.provenance['reused'])
        self.assertEqual(result.provenance['file'], self.workspace_file)
        self.assertIn('Reusing', out)
        self.assertIn('detected 2 h ago', out)
        self.assertEqual(result.data['rocm_version'], '6.4.1')

    def test_golden_node_is_compared_only_when_given(self):
        self.write_facts(facts_document(self.cluster_sha, node='10.0.0.2'))
        self.prepare()
        with self.assertRaises(FactsError) as ctx:
            self.prepare(golden_node='10.0.0.1')
        self.assertIn('read from 10.0.0.2, not from --golden_node 10.0.0.1', str(ctx.exception))

    def test_other_cluster_file_stops_and_names_redetect(self):
        self.write_facts(facts_document('another'))
        with self.assertRaises(FactsError) as ctx:
            self.prepare()
        self.assertIn('different cluster file', str(ctx.exception))
        self.assertIn('--redetect', str(ctx.exception))

    def test_hand_written_file_is_reused_unverified(self):
        self.write_facts({'rocm_version': '6.4.1'})
        result, out = self.prepare()
        self.assertIn('has no _provenance', out)
        self.assertFalse(result.provenance['verified'])
        self.assertTrue(result.provenance['reused'])

    def test_hand_written_file_is_refused_with_golden_node(self):
        self.write_facts({'rocm_version': '6.4.1'})
        with self.assertRaises(FactsError) as ctx:
            self.prepare(golden_node='10.0.0.1')
        self.assertIn(
            'has no _provenance, so it cannot show it was read from --golden_node 10.0.0.1', str(ctx.exception)
        )

    def test_provenance_that_is_not_an_object_counts_as_missing(self):
        self.write_facts({'_provenance': 'by hand', 'rocm_version': '6.4.1'})
        result, out = self.prepare()
        self.assertIn('has no _provenance', out)
        self.assertFalse(result.provenance['verified'])

    def test_unverified_source_is_warned(self):
        self.write_facts(facts_document(self.cluster_sha, verified=False))
        _, out = self.prepare()
        self.assertIn('nobody vouched for', out)

    def test_unreadable_time_is_tolerated(self):
        self.write_facts(facts_document(self.cluster_sha, generated_at='yesterday'))
        _, out = self.prepare()
        self.assertNotIn('ago', out)

    def test_bad_file(self):
        with open(self.workspace_file, 'w', encoding='utf-8') as handle:
            handle.write('[1]')
        with self.assertRaises(FactsError):
            self.prepare()


class TestDescribeAge(unittest.TestCase):
    def test_units(self):
        self.assertEqual(describe_age(125), '2 min')
        self.assertEqual(describe_age(-5), '0 min')
        self.assertEqual(describe_age(5 * 3600), '5 h')
        self.assertEqual(describe_age(3 * 86400), '3 days')


if __name__ == '__main__':
    unittest.main()
