import hashlib
import io
import json
import logging
import os
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from cvs.input.generate import detected_config_json as dcj
from cvs.lib import detected_config_template as template_lib
from cvs.lib import host_facts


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
        args = self.generator.get_parser().parse_args(['--template', 't.json'])
        self.assertEqual((args.cluster_file, args.golden_node, args.output), (None, None, dcj.DEFAULT_OUTPUT))

    def test_is_a_beta_generator(self):
        self.assertEqual(self.generator.get_cli_status(), 'beta')

    def test_template_is_mandatory(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_info:
            self.generator.get_parser().parse_args(['--cluster_file', 'c.json'])
        self.assertEqual(exit_info.exception.code, 2)

    def test_template_path_defaults_to_the_template_name(self):
        args = self.generator.get_parser().parse_args(['--template'])
        self.assertEqual(args.template, dcj.DEFAULT_TEMPLATE)

    def test_shipped_template_path(self):
        self.assertTrue(os.path.isfile(dcj.default_template_path()))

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

    def _run(self, argv, built=None):
        """Run the generator with detection faked; return ``(detect mock, stdout)``."""
        args = self.generator.get_parser().parse_args(argv)
        detected = ({'_provenance': {'source_node': '10.0.0.11', 'verified': True}}, dcj.Report())
        stdout = io.StringIO()
        with (
            patch.object(dcj, 'built_template', return_value=built or self.BUILT),
            patch.object(dcj, 'detect_from_cluster', return_value=detected) as detect,
            redirect_stdout(stdout),
        ):
            self.generator.generate(args)
        return detect, stdout.getvalue()

    BUILT = (
        {
            '_comment': 'built',
            'os_version': dcj.DETECT,
            'NCCL_IB_HCA': dcj.DETECT_AMBIGUOUS,
            '_measured_only': {'nic_link_speed': dcj.DETECT},
            '_not_detected': {'_containers': ['image']},
        },
        {},
    )

    def test_a_template_path_with_no_file_gets_a_new_template_that_is_followed(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        path = os.path.join(self.tmp.name, 'template.json')
        out = os.path.join(self.tmp.name, 'out.json')
        detect, stdout = self._run(['--cluster_file', cluster, '--template', path, '-o', out])
        written = {'_built_from': 'the installed configs', **self.BUILT[0]}
        with open(path) as f:
            self.assertEqual(json.load(f), written)
        self.assertEqual(detect.call_args.args[2], written)
        self.assertTrue(os.path.exists(out))
        self.assertIn('detect: 1  detect-ambiguous: 1  measured only: 1  not detected: 1', stdout)
        self.assertLess(stdout.index(f'Wrote a new template {path}'), stdout.index(f'Wrote {out}'))

    def test_an_existing_template_is_followed_and_never_rewritten(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        template = self._write('template.json', '{"os_version": "pinned"}')
        out = os.path.join(self.tmp.name, 'out.json')
        detect, stdout = self._run(['--cluster_file', cluster, '--template', template, '-o', out])
        self.assertEqual(detect.call_args.args[2], {'os_version': 'pinned'})
        self.assertNotIn('new template', stdout)
        with open(template) as f:
            self.assertEqual(json.load(f), {'os_version': 'pinned'})

    def test_unclassified_placeholders_are_listed_and_detection_goes_on(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        path = os.path.join(self.tmp.name, 'template.json')
        built = ({'_unclassified': {'new_knob': ['a.json']}}, {'new_knob': ['a.json']})
        out = os.path.join(self.tmp.name, 'out.json')
        detect, stdout = self._run(['--cluster_file', cluster, '--template', path, '-o', out], built=built)
        self.assertIn('new_knob: a.json', stdout)
        detect.assert_called_once()

    def test_without_a_cluster_file_only_the_new_template_is_written(self):
        path = os.path.join(self.tmp.name, 'template.json')
        out = os.path.join(self.tmp.name, 'out.json')
        detect, stdout = self._run(['--template', path, '-o', out])
        detect.assert_not_called()
        with open(path) as f:
            self.assertEqual(json.load(f), {'_built_from': 'the installed configs', **self.BUILT[0]})
        self.assertFalse(os.path.exists(out))
        self.assertIn(f'Wrote a new template {path}', stdout)

    def test_without_a_cluster_file_an_existing_template_is_left_alone(self):
        template = self._write('template.json', '{"os_version": "pinned"}')
        self.assertIn('already exists; pass --cluster_file', self._exit_message(['--template', template]))
        with open(template) as f:
            self.assertEqual(json.load(f), {'os_version': 'pinned'})

    def test_golden_node_needs_a_cluster_file(self):
        path = os.path.join(self.tmp.name, 'template.json')
        message = self._exit_message(['--template', path, '--golden_node', '10.0.0.11'])
        self.assertIn('--golden_node needs --cluster_file', message)
        self.assertFalse(os.path.exists(path))

    def _suite_config(self):
        return self._write(
            'rccl_config.json', json.dumps({'_comment': 'x', 'env': {'NCCL_IB_HCA': '<changeme>'}, 'image': 'rocm/x'})
        )

    def test_config_file_builds_the_template_from_that_config_only(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        config = self._suite_config()
        path = os.path.join(self.tmp.name, 'template.json')
        out = os.path.join(self.tmp.name, 'out.json')
        args = self.generator.get_parser().parse_args(
            ['--cluster_file', cluster, '--template', path, '--config_file', config, '-o', out]
        )
        detected = ({'_provenance': {'source_node': '10.0.0.11', 'verified': True}}, dcj.Report())
        stdout = io.StringIO()
        with (
            patch.object(dcj, 'find_config_roots') as roots,
            patch.object(dcj, 'detect_from_cluster', return_value=detected) as detect,
            redirect_stdout(stdout),
        ):
            self.generator.generate(args)
        roots.assert_not_called()
        with open(path) as f:
            written = json.load(f)
        self.assertEqual(written['_built_from'], config)
        self.assertEqual(
            {k: v for k, v in written.items() if not k.startswith('_')}, {'NCCL_IB_HCA': dcj.DETECT_AMBIGUOUS}
        )
        self.assertEqual(detect.call_args.args[2], written)
        self.assertIn(f'Wrote a new template {path}, built from {config}', stdout.getvalue())

    def test_config_file_without_a_cluster_file_only_writes_its_template(self):
        config = self._suite_config()
        path = os.path.join(self.tmp.name, 'template.json')
        with redirect_stdout(io.StringIO()), patch.object(dcj, 'detect_from_cluster') as detect:
            self.generator.generate(
                self.generator.get_parser().parse_args(['--template', path, '--config_file', config])
            )
        detect.assert_not_called()
        with open(path) as f:
            self.assertEqual(json.load(f)['NCCL_IB_HCA'], dcj.DETECT_AMBIGUOUS)

    def test_a_config_with_no_placeholder_says_there_is_nothing_to_detect(self):
        config = self._write('filled.json', json.dumps({'env': {'NCCL_IB_HCA': 'rdma0'}}))
        path = os.path.join(self.tmp.name, 'template.json')
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.generator.generate(
                self.generator.get_parser().parse_args(['--template', path, '--config_file', config])
            )
        self.assertIn('there is nothing to detect', stdout.getvalue())
        with open(path) as f:
            self.assertEqual([k for k in json.load(f) if not k.startswith('_')], [])

    def test_an_existing_template_is_followed_and_config_file_is_not_scanned(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        template = self._write('template.json', '{"os_version": "<detect>"}')
        config = self._suite_config()
        out = os.path.join(self.tmp.name, 'out.json')
        with patch.object(dcj.detected_config_template, 'build_template') as build:
            detect, stdout = self._run(
                ['--cluster_file', cluster, '--template', template, '--config_file', config, '-o', out]
            )
        build.assert_not_called()
        self.assertEqual(detect.call_args.args[2], {'os_version': '<detect>'})
        self.assertIn(f'--config_file {config} is not scanned', stdout)

    def test_an_unusable_config_file_stops_before_anything_is_written(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        path = os.path.join(self.tmp.name, 'template.json')
        cases = (
            (os.path.join(self.tmp.name, 'none.json'), 'Config file not found'),
            (self._write('bad.json', '{"a": '), 'Config file is not valid JSON'),
            (self._write('list.json', '[1]'), 'Config file must hold a JSON object'),
        )
        for config, expected in cases:
            for argv in (
                ['--template', path, '--config_file', config],
                ['--cluster_file', cluster, '--template', path, '--config_file', config],
            ):
                with self.subTest(config=config, argv=len(argv)):
                    self.assertIn(expected, self._exit_message(argv))
                    self.assertFalse(os.path.exists(path))

    def test_output_may_not_overwrite_the_config_file(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        config = self._suite_config()
        path = os.path.join(self.tmp.name, 'template.json')
        self.assertIn(
            'would overwrite',
            self._exit_message(['--cluster_file', cluster, '--template', path, '--config_file', config, '-o', config]),
        )

    def test_a_config_that_cannot_be_scanned_stops_before_any_node(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        path = os.path.join(self.tmp.name, 'template.json')
        failure = dcj.detected_config_template.TemplateError('cannot read config broken.json')
        with (
            patch.object(dcj.detected_config_template, 'build_template', side_effect=failure),
            patch.object(dcj, 'detect_from_cluster') as detect,
        ):
            message = self._exit_message(['--cluster_file', cluster, '--template', path])
        self.assertIn('cannot read config broken.json', message)
        detect.assert_not_called()
        self.assertFalse(os.path.exists(path))

    def test_an_unusable_cluster_file_stops_before_the_template_is_written(self):
        path = os.path.join(self.tmp.name, 'template.json')
        without_user = {k: v for k, v in CLUSTER.items() if k != 'username'}
        cases = (
            ({**CLUSTER, 'node_dict': {}}, [], 'no nodes in node_dict'),
            (CLUSTER, ['--golden_node', '10.9.9.9'], 'is not a node in the cluster file'),
            (without_user, [], 'cannot be used to reach 10.0.0.11'),
        )
        for cluster, extra, expected in cases:
            with self.subTest(expected=expected):
                cluster_file = self._write('cluster.json', json.dumps(cluster))
                with patch.object(dcj, 'built_template', return_value=self.BUILT):
                    message = self._exit_message(['--cluster_file', cluster_file, '--template', path, *extra])
                self.assertIn(expected, message)
                self.assertFalse(os.path.exists(path))

    def test_a_new_template_never_replaces_a_file_that_appeared(self):
        path = self._write('template.json', '{"os_version": "pinned"}')
        with self.assertRaisesRegex(dcj.DetectionError, 'already exists'):
            dcj.write_output(path, {'os_version': dcj.DETECT}, new_file=True)
        with open(path) as f:
            self.assertEqual(json.load(f), {'os_version': 'pinned'})

    def test_output_that_cannot_be_serialized_leaves_the_file_alone(self):
        path = self._write('out.json', '{"kept": true}')
        with self.assertRaises(TypeError):
            dcj.write_output(path, {'bad': object()})
        with open(path) as f:
            self.assertEqual(json.load(f), {'kept': True})

    def test_a_missing_cluster_file_stops_before_the_template_is_written(self):
        path = os.path.join(self.tmp.name, 'template.json')
        missing = os.path.join(self.tmp.name, 'none.json')
        self.assertIn('Cluster file not found', self._exit_message(['--cluster_file', missing, '--template', path]))
        self.assertFalse(os.path.exists(path))

    def test_cluster_file_that_is_not_an_object_exits_1(self):
        cluster = self._write('cluster.json', '["10.0.0.11"]')
        out = os.path.join(self.tmp.name, 'out.json')
        message = self._exit_message(['--cluster_file', cluster, '--template', dcj.default_template_path(), '-o', out])
        self.assertIn('must hold a JSON object', message)
        self.assertFalse(os.path.exists(out))

    def test_output_may_not_be_a_hard_link_to_an_input(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        link = os.path.join(self.tmp.name, 'out.json')
        os.link(cluster, link)
        message = self._exit_message(['--cluster_file', cluster, '--template', dcj.default_template_path(), '-o', link])
        self.assertIn('would overwrite', message)

    def test_output_may_not_overwrite_an_input_or_the_new_template(self):
        cluster = self._write('cluster.json', json.dumps(CLUSTER))
        out = os.path.join(self.tmp.name, 'out.json')
        for argv in (
            ['--cluster_file', cluster, '--template', dcj.default_template_path(), '-o', cluster],
            ['--cluster_file', cluster, '--template', out, '-o', out],
        ):
            with self.subTest(argv=argv):
                self.assertIn('would overwrite', self._exit_message(argv))
        with open(cluster) as f:
            self.assertEqual(json.load(f), CLUSTER)
        self.assertFalse(os.path.exists(out))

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
        argv = ['--cluster_file', cluster_path, '--template', dcj.default_template_path(), '-o', out_path]
        args = self.generator.get_parser().parse_args(argv)
        stdout = io.StringIO()
        with patch.object(dcj, 'detect_from_cluster', return_value=(detected, report)), redirect_stdout(stdout):
            self.generator.generate(args)
        with open(out_path) as f:
            self.assertEqual(json.load(f), detected)
        self.assertIn('gid_index: <ambiguous 1|3>', stdout.getvalue())
        self.assertIn('WARNING: no --golden_node', stdout.getvalue())


class TestBuiltTemplate(unittest.TestCase):
    """The template the shipped configs build: written at a --template path with no file, and matched by the shipped one."""

    @classmethod
    def setUpClass(cls):
        cls.template, cls.unclassified = dcj.built_template()
        cls.entries = [(path, key, value) for path, _, key, value in dcj._walk_template(cls.template)]

    def test_every_shipped_placeholder_is_classified(self):
        self.assertEqual(
            self.unclassified,
            {},
            'Placeholders no rule covers: add a probe in cvs/lib/host_facts.py for a node fact, '
            'or list the key in NOT_DETECTED_KEYS in cvs/lib/detected_config_template.py',
        )

    def test_every_directive_has_a_reader(self):
        for _, key, value in self.entries:
            with self.subTest(key=key):
                self.assertIn(value, (dcj.DETECT, dcj.DETECT_AMBIGUOUS))
                self.assertTrue(host_facts.has_probe(key) or key in dcj.CLUSTER_FACTS)

    def test_every_rule_is_used_by_a_config(self):
        built = {key for _, key, _ in self.entries}
        not_detected = {k for keys in self.template[template_lib.NOT_DETECTED].values() for k in keys}
        unused = [key for key in dcj.fact_keys() if key not in built]
        unused += [k for keys in template_lib.NOT_DETECTED_KEYS.values() for k in keys if k not in not_detected]
        self.assertEqual(unused, [], 'Keys no shipped config uses: remove the probe or the NOT_DETECTED_KEYS entry')

    def test_shipped_template_is_in_step_with_the_configs(self):
        shipped, _ = dcj.read_json_object(dcj.default_template_path(), 'Template')

        def directives(template):
            return {(tuple(path), key, value) for path, _, key, value in dcj._walk_template(template)}

        def not_detected(template):
            return {group: sorted(keys) for group, keys in template.get(template_lib.NOT_DETECTED, {}).items()}

        message = (
            'cvs/input/generate/detected_config_template.json differs from the template the configs build: '
            'run cvs generate detected_config_json --template <new path> and copy the changed keys'
        )
        self.assertEqual(
            {
                'only in shipped': sorted(directives(shipped) - directives(self.template)),
                'only in built': sorted(directives(self.template) - directives(shipped)),
            },
            {'only in shipped': [], 'only in built': []},
            message,
        )
        self.assertEqual(not_detected(shipped), not_detected(self.template), message)

    def test_catalog_names_only_keys_with_readers(self):
        keys = set(dcj.fact_keys())
        self.assertEqual(sorted((template_lib.AMBIGUOUS_FACTS | template_lib.MEASURED_ONLY_FACTS) - keys), [])
        not_detected = {k for group in template_lib.NOT_DETECTED_KEYS.values() for k in group}
        self.assertEqual(sorted(not_detected & {key.rsplit('.', 1)[-1] for key in keys}), [])


class TestLocal(unittest.TestCase):
    STEP_ENV = {
        'CVS_SCHEDULER': 'slurm',
        'SLURM_JOB_ID': '4813',
        'SLURM_STEP_ID': '3',
        'SLURM_PROCID': '1',
        'SLURM_NTASKS': '2',
        'SLURM_NODELIST': 'tus1-p3-g[38-39]',
        'SLURMD_NODENAME': 'tus1-p3-g39',
    }

    def setUp(self):
        self.generator = dcj.DetectedConfigJsonGenerator()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.template = os.path.join(self.tmp.name, 'template.json')
        with open(self.template, 'w') as f:
            json.dump({'MASTER_ADDR': dcj.DETECT, 'os_version': 'pinned'}, f)

    def run_local(self, argv, env):
        args = self.generator.get_parser().parse_args(argv)
        stdout, stderr = io.StringIO(), io.StringIO()
        code = None
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(dcj.socket, 'gethostname', return_value='plainhost'),
            patch.object(dcj.socket, 'gethostbyname', side_effect=OSError('no DNS in tests')),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            try:
                self.generator.generate(args)
            except SystemExit as exc:
                code = exc.code
        return code, stdout.getvalue(), stderr.getvalue()

    def test_flag_rules(self):
        missing = os.path.join(self.tmp.name, 'none.json')
        for argv, text in (
            (['--template', self.template, '--output_dir', self.tmp.name], '--output_dir needs --local'),
            (
                ['--template', self.template, '--local', '--cluster_file', 'c.json'],
                '--cluster_file does not go with --local',
            ),
            (['--template', self.template, '--local', '--golden_node', 'n1'], '--golden_node does not go with --local'),
            (['--template', missing, '--local'], '--local needs --template to name an existing template'),
            (
                ['--template', self.template, '--local', '--config_file', 'x.json'],
                'write one first with --template alone',
            ),
        ):
            with self.subTest(argv=argv):
                code, _, err = self.run_local(argv, {'CVS_SCHEDULER': 'bare_metal'})
                self.assertEqual(code, 1)
                self.assertIn(text, err)

    def test_outside_a_step_reads_this_node(self):
        out = os.path.join(self.tmp.name, 'out.json')
        code, stdout, _ = self.run_local(
            ['--template', self.template, '--local', '-o', out], {'CVS_SCHEDULER': 'bare_metal'}
        )
        self.assertIsNone(code)
        with open(out) as f:
            written = json.load(f)
        prov = written['_provenance']
        self.assertEqual((prov['source_node'], prov['source'], prov['verified']), ('plainhost', 'local', False))
        self.assertNotIn('job_id', prov)
        self.assertEqual((written['MASTER_ADDR'], written['os_version']), ('plainhost', 'pinned'))
        self.assertIn(f'Wrote {out} from plainhost (this node)', stdout)
        self.assertNotIn('WARNING', stdout)

    def test_in_a_job_step_every_node_writes_its_own_file(self):
        folder = os.path.join(self.tmp.name, 'facts')
        code, _, _ = self.run_local(['--template', self.template, '--local', '--output_dir', folder], self.STEP_ENV)
        self.assertIsNone(code)
        with open(os.path.join(folder, 'tus1-p3-g39.json')) as f:
            written = json.load(f)
        prov = written['_provenance']
        self.assertEqual((prov['source_node'], prov['scheduler'], prov['job_id']), ('tus1-p3-g39', 'slurm', '4813'))
        self.assertEqual(prov['node_list_sha256'], hashlib.sha256(b'tus1-p3-g38\ntus1-p3-g39').hexdigest())
        self.assertEqual(written['MASTER_ADDR'], 'tus1-p3-g38')

    def test_the_reader_uses_the_local_handle_and_the_resolved_address(self):
        with (
            patch.dict(os.environ, {'CVS_SCHEDULER': 'bare_metal'}, clear=True),
            patch.object(dcj.socket, 'gethostname', return_value='n1'),
            patch.object(dcj.socket, 'gethostbyname', return_value='10.1.0.11'),
            patch.object(dcj.host_facts, 'FactReader', wraps=host_facts.FactReader) as reader,
        ):
            node, output, _ = dcj.detect_local({'os_version': 'pinned'})
        self.assertEqual(node, 'n1')
        handle = reader.call_args.args[0]
        self.assertIsInstance(handle, host_facts.LocalHandle)
        self.assertEqual(reader.call_args.kwargs['node_address'], '10.1.0.11')
        self.assertEqual(output['os_version'], 'pinned')


if __name__ == '__main__':
    unittest.main()
