import hashlib
import io
import json
import logging
import os
import re
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from cvs.input.generate import detected_config_json as dcj
from cvs.lib import host_facts

CONFIG_ROOT = os.path.join(os.path.dirname(dcj.__file__), '..', 'config_file')
MARKER_RE = re.compile(r'<changeme[^<>]*>|<ambiguous[^<>]*>', re.I)

CLUSTER = {
    'username': 'cvsuser',
    'priv_key_file': '/home/cvsuser/.ssh/id_rsa',
    'head_node_dict': {'mgmt_ip': '10.0.0.1'},
    'node_dict': {
        '10.0.0.11': {'bmc_ip': 'NA', 'vpc_ip': '10.1.0.11'},
        '10.0.0.12': {'bmc_ip': 'NA', 'vpc_ip': 'NA'},
    },
}


def _lookup_from(table):
    def lookup(key):
        value = table[key]
        if isinstance(value, Exception):
            raise value
        return value

    return lookup


class FakeHandle:
    def __init__(self, node, outputs):
        self.node = node
        self.outputs = outputs

    def exec(self, cmd, timeout=None, print_console=True, **kwargs):
        for needle, output in self.outputs:
            if needle in cmd:
                return {self.node: output}
        return {self.node: ''}


class FakeOrchestrator:
    def __init__(self, node, outputs):
        self.all = FakeHandle(node, outputs)
        self.closed = False

    def close(self):
        self.closed = True


class TestResolve(unittest.TestCase):
    def test_single_candidate_is_detected(self):
        self.assertEqual(dcj.resolve(dcj.DETECT, ['7.0.2']), ('7.0.2', 'detected'))
        self.assertEqual(dcj.resolve(dcj.DETECT_AMBIGUOUS, [['a', 'b']]), (['a', 'b'], 'detected'))

    def test_several_candidates_are_ambiguous_for_both_directives(self):
        for directive in (dcj.DETECT, dcj.DETECT_AMBIGUOUS):
            with self.subTest(directive=directive):
                self.assertEqual(dcj.resolve(directive, ['3', '1']), ('<ambiguous 3|1>', 'ambiguous'))

    def test_no_candidate(self):
        self.assertEqual(dcj.resolve(dcj.DETECT, []), (None, 'unavailable'))
        self.assertEqual(dcj.resolve(dcj.DETECT_AMBIGUOUS, []), (dcj.NO_VALUE_MEASURED, 'ambiguous'))

    def test_list_candidates_join_with_commas(self):
        self.assertEqual(dcj.ambiguous_marker([['eth0', 'eth1'], ['ib0']]), '<ambiguous eth0,eth1|ib0>')


class TestBuildDetectedConfig(unittest.TestCase):
    TEMPLATE = {
        '_comment': 'ignored',
        'os_version': dcj.DETECT,
        'pci_realloc': dcj.DETECT_AMBIGUOUS,
        'NCCL_IB_HCA': dcj.DETECT_AMBIGUOUS,
        'NCCL_IB_GID_INDEX': dcj.DETECT_AMBIGUOUS,
        'rocm_dir': '/opt/rocm-7.0.2',
        'fw_dict': {'CP_MEC1': dcj.DETECT, 'PM': dcj.DETECT},
        '_measured_only': {'nic_link_speed': dcj.DETECT, 'ifoe_fw_version': dcj.DETECT},
        '_not_detected': {'_containers': ['image']},
    }
    CANDIDATES = {
        'os_version': ['Ubuntu 24.04.1 LTS'],
        'pci_realloc': [],
        'NCCL_IB_HCA': KeyError('rdma link output had no devices'),
        'NCCL_IB_GID_INDEX': ['1', '3'],
        'fw_dict.CP_MEC1': ['32945'],
        'fw_dict.PM': RuntimeError('amd-smi timed out'),
        'nic_link_speed': ['400000'],
        'ifoe_fw_version': [],
    }

    def setUp(self):
        self.output, self.report = dcj.build_detected_config(self.TEMPLATE, _lookup_from(self.CANDIDATES))

    def test_output(self):
        self.assertEqual(
            self.output,
            {
                'os_version': 'Ubuntu 24.04.1 LTS',
                'pci_realloc': dcj.NO_VALUE_MEASURED,
                'NCCL_IB_HCA': dcj.NO_VALUE_MEASURED,
                'NCCL_IB_GID_INDEX': '<ambiguous 1|3>',
                'rocm_dir': '/opt/rocm-7.0.2',
                'fw_dict': {'CP_MEC1': '32945'},
                '_measured_only': {'nic_link_speed': '400000'},
                '_unavailable': {
                    'fw_dict.PM': 'RuntimeError: amd-smi timed out',
                    'ifoe_fw_version': 'not measured on the reference node',
                },
                '_read_errors': {
                    'NCCL_IB_HCA': "KeyError: 'rdma link output had no devices'",
                    'fw_dict.PM': 'RuntimeError: amd-smi timed out',
                },
            },
        )

    def test_report(self):
        self.assertEqual(self.report.detected, ['os_version', 'fw_dict.CP_MEC1', 'nic_link_speed'])
        self.assertEqual(self.report.pinned, ['rocm_dir'])
        self.assertEqual(
            self.report.ambiguous,
            {
                'pci_realloc': dcj.NO_VALUE_MEASURED,
                'NCCL_IB_HCA': dcj.NO_VALUE_MEASURED,
                'NCCL_IB_GID_INDEX': '<ambiguous 1|3>',
            },
        )
        self.assertEqual(set(self.report.unavailable), {'fw_dict.PM', 'ifoe_fw_version'})

    def test_pinned_value_is_never_probed(self):
        dcj.build_detected_config({'rocm_dir': '/opt/rocm'}, _lookup_from({}))

    def test_deleted_key_is_absent(self):
        output, _ = dcj.build_detected_config({'os_version': dcj.DETECT}, _lookup_from(self.CANDIDATES))
        self.assertNotIn('pci_realloc', output)
        self.assertNotIn('_unavailable', output)


class TestReferenceNode(unittest.TestCase):
    def test_golden_node_is_verified(self):
        self.assertEqual(dcj.reference_node(CLUSTER, '10.0.0.12'), ('10.0.0.12', 'golden_node', True))

    def test_default_is_the_first_node_unverified(self):
        self.assertEqual(dcj.reference_node(CLUSTER), ('10.0.0.11', 'head_node', False))

    def test_golden_node_must_be_in_the_cluster_file(self):
        with self.assertRaises(dcj.DetectionError):
            dcj.reference_node(CLUSTER, '10.9.9.9')

    def test_cluster_without_nodes(self):
        for cluster in ({}, {'node_dict': {}}, {'node_dict': [{'mgmt_ip': '10.0.0.11'}]}):
            with self.subTest(cluster=cluster), self.assertRaises(dcj.DetectionError):
                dcj.reference_node(cluster)

    def test_node_address_prefers_vpc_ip(self):
        self.assertEqual(dcj.node_address(CLUSTER, '10.0.0.11'), '10.1.0.11')
        self.assertEqual(dcj.node_address(CLUSTER, '10.0.0.12'), '10.0.0.12')
        for unset in (None, '', 'NA'):
            with self.subTest(vpc_ip=unset):
                cluster = {'node_dict': {'10.0.0.11': {'vpc_ip': unset}}}
                self.assertEqual(dcj.node_address(cluster, '10.0.0.11'), '10.0.0.11')

    def test_head_address_and_host(self):
        self.assertEqual(dcj.head_address(CLUSTER), ['10.1.0.11'])
        self.assertEqual(dcj.head_host(CLUSTER), ['10.0.0.11'])
        self.assertEqual(dcj.head_address({'node_dict': {}}), [])
        self.assertEqual(dcj.head_host({'node_dict': {}}), [])


class TestNodeLookup(unittest.TestCase):
    def test_cluster_facts_and_unknown_keys(self):
        lookup = dcj.node_lookup(reader=None, cluster=CLUSTER)
        self.assertEqual(lookup('MASTER_ADDR'), ['10.1.0.11'])
        self.assertEqual(lookup('master_addr'), ['10.0.0.11'])
        with self.assertRaises(KeyError):
            lookup('image')


class TestDetectFromCluster(unittest.TestCase):
    CLUSTER_BYTES = json.dumps(CLUSTER).encode()

    def _detect(self, orch, template, golden_node=None):
        with patch.object(dcj, 'connect', return_value=orch) as connect:
            result = dcj.detect_from_cluster(CLUSTER, self.CLUSTER_BYTES, template, golden_node)
        return result, connect

    def test_reads_the_reference_node_and_records_provenance(self):
        orch = FakeOrchestrator(
            '10.0.0.11', [(dcj._REACHABLE_MARK, dcj._REACHABLE_MARK), ('uname -r', '6.8.0-60-generic')]
        )
        template = {'kernel_version': dcj.DETECT, 'MASTER_ADDR': dcj.DETECT, 'master_addr': dcj.DETECT}
        (output, report), connect = self._detect(orch, template)
        connect.assert_called_once_with(CLUSTER, '10.0.0.11')
        self.assertEqual(list(output)[0], '_provenance')
        digest = hashlib.sha256(self.CLUSTER_BYTES).hexdigest()
        prov = output['_provenance']
        self.assertEqual(
            {k: prov[k] for k in ('source_node', 'source', 'verified', 'cluster_file_sha256')},
            {'source_node': '10.0.0.11', 'source': 'head_node', 'verified': False, 'cluster_file_sha256': digest},
        )
        self.assertRegex(prov['generated_at'], r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$')
        self.assertEqual(output['kernel_version'], '6.8.0-60-generic')
        self.assertEqual(output['MASTER_ADDR'], '10.1.0.11')
        self.assertEqual(output['master_addr'], '10.0.0.11')
        self.assertEqual(report.detected, ['kernel_version', 'MASTER_ADDR', 'master_addr'])
        self.assertTrue(orch.closed)

    def test_unreachable_node_stops_detection_and_closes(self):
        orch = FakeOrchestrator('10.0.0.12', [('echo', 'ssh: connect to host 10.0.0.12 port 22: No route to host')])
        with self.assertRaisesRegex(dcj.DetectionError, 'did not answer'):
            self._detect(orch, {'kernel_version': dcj.DETECT}, golden_node='10.0.0.12')
        self.assertTrue(orch.closed)

    def test_reader_uses_the_address_other_nodes_reach(self):
        orch = FakeOrchestrator('10.0.0.11', [(dcj._REACHABLE_MARK, dcj._REACHABLE_MARK)])
        with patch.object(dcj.host_facts, 'FactReader', wraps=host_facts.FactReader) as reader_cls:
            self._detect(orch, {})
        self.assertEqual(reader_cls.call_args.kwargs, {'node_address': '10.1.0.11'})

    def test_connect_reads_only_the_reference_node_on_the_host(self):
        cluster = dict(CLUSTER, orchestrator='container', container={'image': 'rocm/cvs:latest'})
        with patch.object(dcj.OrchestratorFactory, 'create_orchestrator') as create:
            dcj.connect(cluster, '10.0.0.12')
        config = create.call_args.args[1]
        self.assertEqual(config.orchestrator, 'baremetal')
        self.assertEqual(config.node_dict, {'10.0.0.12': CLUSTER['node_dict']['10.0.0.12']})
        self.assertEqual(config.username, 'cvsuser')

    def test_connect_reports_a_cluster_file_without_credentials(self):
        cluster = {k: v for k, v in CLUSTER.items() if k != 'username'}
        with self.assertRaisesRegex(dcj.DetectionError, 'cannot be used to reach 10.0.0.11'):
            dcj.connect(cluster, '10.0.0.11')


class TestGeneratorCli(unittest.TestCase):
    def setUp(self):
        self.generator = dcj.DetectedConfigJsonGenerator()
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_name_and_parser_defaults(self):
        self.assertEqual(self.generator.get_name(), 'detected_config_json')
        args = self.generator.get_parser().parse_args(['--cluster_file', 'c.json'])
        self.assertEqual((args.golden_node, args.template, args.output), (None, None, dcj.DEFAULT_OUTPUT))

    def _exit_message(self, argv):
        args = self.generator.get_parser().parse_args(argv)
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as exit_info:
            self.generator.generate(args)
        self.assertEqual(exit_info.exception.code, 1)
        return stderr.getvalue()

    def _write(self, name, content):
        path = os.path.join(self.tmp.name, name)
        with open(path, 'w') as f:
            f.write(content)
        return path

    def test_missing_cluster_file_exits_1(self):
        message = self._exit_message(['--cluster_file', os.path.join(self.tmp.name, 'none.json')])
        self.assertIn('Cluster file not found', message)

    def test_cluster_file_that_is_not_an_object_exits_1(self):
        cluster = self._write('cluster.json', '["10.0.0.11"]')
        out = os.path.join(self.tmp.name, 'out.json')
        self.assertIn('must hold a JSON object', self._exit_message(['--cluster_file', cluster, '-o', out]))
        self.assertFalse(os.path.exists(out))

    def test_output_may_not_be_a_hard_link_to_an_input(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        link = os.path.join(self.tmp.name, 'out.json')
        os.link(cluster, link)
        self.assertIn('would overwrite', self._exit_message(['--cluster_file', cluster, '-o', link]))

    def test_output_may_not_overwrite_an_input(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        self.assertIn('would overwrite', self._exit_message(['--cluster_file', cluster, '-o', cluster]))
        with open(cluster) as f:
            self.assertEqual(json.load(f), CLUSTER)

    def test_read_json_object_returns_the_bytes_it_parsed(self):
        raw = json.dumps(CLUSTER).encode()
        path = self._write('cluster.json', raw.decode())
        self.assertEqual(dcj.read_json_object(path, 'Cluster file'), (CLUSTER, raw))

    def _configured_logger(self, verbose):
        logger = logging.getLogger(f'{__name__}.{self.id()}')
        self.addCleanup(logger.handlers.clear)
        stderr = io.StringIO()
        with patch.object(dcj, 'log', logger), patch.object(dcj, 'set_log_level', logger.setLevel):
            with redirect_stderr(stderr):
                dcj.configure_logging(verbose)
            logger.debug('cmd = uname -r')
        return logger, stderr.getvalue()

    def test_verbose_shows_the_command_log(self):
        logger, stderr = self._configured_logger(verbose=True)
        self.assertEqual(logger.level, logging.DEBUG)
        self.assertIn('DEBUG cmd = uname -r', stderr)

    def test_quiet_by_default(self):
        logger, stderr = self._configured_logger(verbose=False)
        self.assertEqual((logger.level, logger.handlers, stderr), (logging.ERROR, [], ''))

    def test_writes_the_output_and_a_summary(self):
        out_path = os.path.join(self.tmp.name, 'facts.json')
        cluster_path = os.path.join(self.tmp.name, 'cluster.json')
        with open(cluster_path, 'w') as f:
            json.dump(CLUSTER, f)
        detected = {'_provenance': {'source_node': '10.0.0.11', 'verified': False}, 'gid_index': '<ambiguous 1|3>'}
        report = dcj.Report()
        report.ambiguous['gid_index'] = '<ambiguous 1|3>'
        args = self.generator.get_parser().parse_args(['--cluster_file', cluster_path, '-o', out_path])
        stdout = io.StringIO()
        with patch.object(dcj, 'detect_from_cluster', return_value=(detected, report)), redirect_stdout(stdout):
            self.generator.generate(args)
        with open(out_path) as f:
            self.assertEqual(json.load(f), detected)
        self.assertIn('gid_index: <ambiguous 1|3>', stdout.getvalue())
        self.assertIn('WARNING: no --golden_node', stdout.getvalue())


def _placeholder_paths(config_root):
    """Yield ``(config file, dotted path)`` for every placeholder value in the shipped configs."""
    for dirpath, _, files in os.walk(config_root):
        for name in files:
            if not name.endswith('.json'):
                continue
            path = os.path.join(dirpath, name)
            with open(path) as f:
                config = json.load(f)
            yield from ((path, p) for p in _walk_placeholders(config, ''))


def _walk_placeholders(node, path):
    if isinstance(node, dict):
        for key, value in node.items():
            if not str(key).startswith('_'):
                yield from _walk_placeholders(value, f'{path}.{key}' if path else str(key))
    elif isinstance(node, list):
        for value in node:
            yield from _walk_placeholders(value, path)
    elif isinstance(node, str) and MARKER_RE.search(node):
        yield path


def _config_keys(config_root):
    """Every dotted key path in the shipped configs, placeholder or not."""
    keys = set()

    def walk(node, path):
        if isinstance(node, dict):
            for key, value in node.items():
                if not str(key).startswith('_'):
                    child = f'{path}.{key}' if path else str(key)
                    keys.add(child)
                    walk(value, child)

    for dirpath, _, files in os.walk(config_root):
        for name in files:
            if name.endswith('.json'):
                with open(os.path.join(dirpath, name)) as f:
                    walk(json.load(f), '')
    return keys


def _matches(template_path, template_key, config_path):
    """Whether a template entry names a config field.

    A top-level key with no dots names a field by its leaf name; a top-level dotted key
    is an exact path. A key inside a block such as fw_dict names that block's field
    wherever the block sits (``fw_dict.CP_MEC1`` fills ``host.fw_dict.CP_MEC1``).
    Inside _measured_only, keys are leaf names.
    """
    if template_path and template_path[0] != dcj.MEASURED_ONLY:
        return config_path == template_key or config_path.endswith(f'.{template_key}')
    if '.' in template_key:
        return config_path == template_key
    return config_path.rsplit('.', 1)[-1] == template_key


class TestShippedTemplate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template, _ = dcj.read_json_object(dcj.default_template_path(), 'Template')
        cls.entries = [(path, key, value) for path, _, key, value in dcj._walk_template(cls.template)]
        cls.not_detected = {k for keys in cls.template['_not_detected'].values() for k in keys}
        cls.placeholders = list(_placeholder_paths(CONFIG_ROOT))

    def test_every_directive_has_a_reader(self):
        for _, key, value in self.entries:
            with self.subTest(key=key):
                self.assertIn(value, (dcj.DETECT, dcj.DETECT_AMBIGUOUS))
                self.assertTrue(host_facts.has_probe(key) or key in dcj.CLUSTER_FACTS)

    def test_every_config_placeholder_is_accounted_for(self):
        uncovered = []
        for config, path in self.placeholders:
            leaf = path.rsplit('.', 1)[-1]
            if leaf in self.not_detected or any(_matches(tpath, key, path) for tpath, key, _ in self.entries):
                continue
            uncovered.append(f'{os.path.relpath(config, CONFIG_ROOT)}: {path}')
        self.assertEqual(
            uncovered,
            [],
            'Placeholder keys missing from detected_config_template.json: add each as <detect> or '
            '<detect-ambiguous> (with a probe in cvs/lib/host_facts.py), or list it under _not_detected',
        )

    def test_every_template_key_is_used_by_a_config(self):
        placeholder_paths = [path for _, path in self.placeholders]
        config_keys = _config_keys(CONFIG_ROOT)
        unused = []
        for path, key, _ in self.entries:
            candidates = config_keys if path[:1] == [dcj.MEASURED_ONLY] else placeholder_paths
            if not any(_matches(path, key, p) for p in candidates):
                unused.append(key)
        unused += [k for k in self.not_detected if not any(p.rsplit('.', 1)[-1] == k for p in placeholder_paths)]
        self.assertEqual(unused, [], 'Template keys no shipped config uses: remove them from the template')

    def test_not_detected_keys_are_not_also_detected(self):
        detected = {key.rsplit('.', 1)[-1] for _, key, _ in self.entries}
        self.assertEqual(sorted(self.not_detected & detected), [])


if __name__ == '__main__':
    unittest.main()
