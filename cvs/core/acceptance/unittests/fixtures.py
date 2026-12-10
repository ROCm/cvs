import json
import os
import tempfile
import unittest
from xml.sax.saxutils import quoteattr

from cvs.core.acceptance import manifest as mf

SUITES = {'suite_a', 'suite_b', 'rvs_cvs', 'rccl_perf', 'install_rvs', 'install_ompi', 'install_rccl_tests'}


def requirement(suite, tests, kind='Required'):
    return {
        'category': 'Health',
        'title': f'{suite} {" ".join(tests)}',
        'kind': kind,
        'pass_criterion': 'passes',
        'test_suite_name': suite,
        'tests': list(tests),
    }


def junit_xml(cases):
    """A pytest-style JUnit document for ``[(name, outcome, message)]``; outcome is passed, failed, error or skipped."""
    tags = {'failed': 'failure', 'error': 'error', 'skipped': 'skipped'}
    body = []
    for name, outcome, message in cases:
        inner = f'<{tags[outcome]} message={quoteattr(message or "")}/>' if outcome in tags else ''
        body.append(f'<testcase classname="cvs.tests.unit" name={quoteattr(name)} time="1.5">{inner}</testcase>')
    return f'<?xml version="1.0"?><testsuites><testsuite name="pytest">{"".join(body)}</testsuite></testsuites>'


def base_manifest():
    return {
        'schema_version': 2,
        'guide': {'title': 'Unit guide', 'guide_version': 'custom:unit'},
        'acceptance_check_list': [
            {'REQ_ID': 'R-1', 'enabled': True},
            {'REQ_ID': 'R-2', 'enabled': False, '_reason': 'needs a new test'},
        ],
        'guide_requirements': {
            'R-1': dict(requirement('suite_a', ['test_a']), _notes='kept in the block'),
            'R-2': requirement('suite_not_written_yet', []),
        },
        'suite_inputs': {
            'suite_a': {'config_file': 'a_config.json', 'config_overrides': {}, 'threshold_overrides': {}},
        },
    }


class AcceptanceCase(unittest.TestCase):
    """A temporary folder holding a suite config and an empty canonical-manifest folder."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.write_json('a_config.json', {'a': {'path': '<changeme>', 'level': 1}, 'b': {'level': 2}})
        self.canonical_dir = os.path.join(self.dir, 'canonical')
        os.mkdir(self.canonical_dir)

    def write_json(self, name, data):
        path = os.path.join(self.dir, name)
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(data, handle)
        return path

    def load(self, data, name='manifest.json', suites=SUITES):
        return mf.load_manifest(self.write_json(name, data), canonical_dir=self.canonical_dir, suites=suites)
