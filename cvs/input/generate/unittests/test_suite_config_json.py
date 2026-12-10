import io
import json
import os
import stat
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib import resources
from unittest.mock import patch

from cvs.cli_plugins.generate_plugin import _run_generator
from cvs.input.generate import suite_config_json as scj
from cvs.input.generate.detected_config_json import build_detected_config, default_template_path
from cvs.lib import detected_config_template as template_lib
from cvs.lib.utils.placeholders import ListIndex, find_placeholders, is_placeholder, iter_placeholders

BASE = {
    '_comment': 'Replace every <changeme>.',
    'threshold_json': 'sample_threshold.json',
    'host': {
        'os_version': '<changeme>',
        '_example_os_version': 'Ubuntu 24.04',
        'nic_link_interfaces': ['<changeme>'],
        'nic_link_speed': '400000',
        'backend_nic_count': '<changeme>',
        'fw_dict': {'CP_MEC1': '<changeme>', 'PM': '<changeme>'},
    },
    'rvs': {'path': '<changeme>/bin'},
    'container': {
        'image': '<changeme>',
        'env': {'NCCL_SOCKET_IFNAME': 'eno0 <changeme>', 'NCCL_IB_GID_INDEX': '<changeme>'},
        'runtime': {'args': {'volumes': ['/dev/infiniband:/dev/infiniband', '<changeme-models-mount>:/models:ro']}},
    },
    'server_params': {'model': '<changeme>', 'limit_mm_per_prompt': {'image': 4}},
}

DETECTED = {
    '_provenance': {'source_node': '10.0.0.11', 'verified': True},
    'os_version': 'Ubuntu 22.04.5 LTS',
    'rvs.path': '/opt/rocm',
    'fw_dict': {'CP_MEC1': '194', 'PM': '07.85.22.02'},
    'nic_link_interfaces': ['eth0', 'eth1'],
    'NCCL_SOCKET_IFNAME': 'enp49s0',
    'NCCL_IB_GID_INDEX': '<ambiguous 3|1>',
    'gpu_name': 'MI325X',
    '_measured_only': {'backend_nic_count': '8', 'nic_link_speed': '200000'},
    '_unavailable': {'ifoe_fw_version': 'not measured on the reference node'},
}


class TestParseKey(unittest.TestCase):
    def test_names_and_indices(self):
        self.assertEqual(scj.parse_key('container.image'), ['container', 'image'])
        self.assertEqual(
            scj.parse_key('container.runtime.args.volumes[1]'), ['container', 'runtime', 'args', 'volumes', 1]
        )
        self.assertEqual(scj.parse_key('grid[0][2].name'), ['grid', 0, 2, 'name'])

    def test_malformed_keys(self):
        for spec in ('a..b', '.', '..a', 'a.', '[0].a', '.[0]', 'a[x]', 'a]', 'a[1]b'):
            with self.subTest(spec=spec), self.assertRaisesRegex(scj.GenerationError, 'not a valid path'):
                scj.parse_key(spec)

    def test_list_positions_are_marked(self):
        self.assertIsInstance(scj.parse_key('v[1]')[1], ListIndex)

    def test_a_leading_dot_anchors_at_the_top(self):
        self.assertEqual(scj.parse_key('.model'), ['model'])
        self.assertEqual(scj.parse_key('.host.fw_dict'), ['host', 'fw_dict'])

    def test_an_index_too_long_for_an_int(self):
        with self.assertRaisesRegex(scj.GenerationError, 'list index that is too long'):
            scj.parse_key('v[' + '9' * 5000 + ']')


class TestResolvePath(unittest.TestCase):
    def test_exact_field_and_list_element(self):
        self.assertEqual(scj.resolve_path(BASE, scj.parse_key('container.image')), ('container', 'image'))
        self.assertEqual(
            scj.resolve_path(BASE, scj.parse_key('container.runtime.args.volumes[1]')),
            ('container', 'runtime', 'args', 'volumes', 1),
        )

    def test_names_nothing(self):
        for spec in (
            'container.missing',
            'container.runtime.args.volumes[2]',
            'container.image[0]',
            'host.os_version.x',
        ):
            with self.subTest(spec=spec):
                self.assertIsNone(scj.resolve_path(BASE, scj.parse_key(spec)))

    def test_documentation_keys_never_match(self):
        self.assertIsNone(scj.resolve_path(BASE, scj.parse_key('host._example_os_version')))

    def test_config_keys_with_dots(self):
        config = {'training_overrides': {'profiling.active': 5, 'training': {'max_steps': 1}}}
        self.assertEqual(
            scj.resolve_path(config, scj.parse_key('training_overrides.profiling.active')),
            ('training_overrides', 'profiling.active'),
        )
        self.assertEqual(
            scj.resolve_path(config, scj.parse_key('training_overrides.training.max_steps')),
            ('training_overrides', 'training', 'max_steps'),
        )

    def test_a_shorter_key_is_tried_when_the_dotted_key_leads_nowhere(self):
        config = {'a.b': {'x': 1}, 'a': {'b': {'c': 2}}}
        self.assertEqual(scj.resolve_path(config, scj.parse_key('a.b.c')), ('a', 'b', 'c'))
        self.assertEqual(scj.resolve_path(config, scj.parse_key('a.b.x')), ('a.b', 'x'))


class TestFindKey(unittest.TestCase):
    def test_every_depth_including_lists_of_objects(self):
        config = {'image': 'a', 'profiles': [{'container': {'image': 'b'}}], 'x': {'_image': {'image': 'c'}}}
        self.assertEqual(scj.find_key(config, 'image'), [('image',), ('profiles', 0, 'container', 'image')])

    def test_no_match(self):
        self.assertEqual(scj.find_key(BASE, 'missing'), [])


class TestSubstitute(unittest.TestCase):
    def test_bare_marker(self):
        self.assertEqual(scj.substitute('<changeme>', 'enp49s0'), 'enp49s0')

    def test_marker_separated_by_whitespace_replaces_the_hint(self):
        self.assertEqual(scj.substitute('eno0 <changeme>', 'enp49s0'), 'enp49s0')
        self.assertEqual(scj.substitute('<changeme> /opt/rocm', '/opt/rocm-7.0'), '/opt/rocm-7.0')

    def test_glued_marker_is_spliced(self):
        self.assertEqual(scj.substitute('<changeme>/bin', '/opt/rocm'), '/opt/rocm/bin')
        self.assertEqual(
            scj.substitute('<changeme-models-mount>:/models:ro', '/shared/models'), '/shared/models:/models:ro'
        )
        self.assertEqual(scj.substitute('/<changeme>/aorta/{user-id}', 'nfs'), '/nfs/aorta/{user-id}')
        self.assertEqual(scj.substitute('x <changeme>/bin', '/opt/rocm'), 'x /opt/rocm/bin')

    def test_several_markers_are_replaced_whole(self):
        self.assertEqual(scj.substitute('<changeme>:<changeme>', '/data:/data'), '/data:/data')

    def test_values_that_are_not_text_replace_the_field(self):
        self.assertEqual(scj.substitute('<changeme>/bin', 8), 8)
        self.assertEqual(scj.substitute(['<changeme>'], 'eth0'), 'eth0')
        self.assertEqual(scj.substitute('<changeme>', ['eth0', 'eth1']), ['eth0', 'eth1'])

    def test_concrete_value_is_replaced(self):
        self.assertEqual(scj.substitute('400000', '200000'), '200000')

    def test_a_list_answer_is_copied(self):
        answer = ['eth0']
        result = scj.substitute('<changeme>', answer)
        self.assertEqual(result, answer)
        self.assertIsNot(result, answer)


class TestOverrides(unittest.TestCase):
    def apply(self, config, overrides):
        planned = scj.match_overrides(config, overrides)
        scj.apply_overrides(config, planned)
        return planned

    def config(self):
        return json.loads(json.dumps(BASE))

    def test_flat_key_sets_every_field_of_that_name(self):
        config = {'container': {'env': {'GPUS': '<changeme>'}}, 'server': {'env': {'GPUS': '4'}}, '_doc': {'GPUS': 'x'}}
        planned = self.apply(config, {'GPUS': '8'})
        self.assertEqual(planned, [('GPUS', [('container', 'env', 'GPUS'), ('server', 'env', 'GPUS')], '8')])
        self.assertEqual(config['container']['env']['GPUS'], '8')
        self.assertEqual(config['server']['env']['GPUS'], '8')
        self.assertEqual(config['_doc']['GPUS'], 'x')

    def test_dotted_key_sets_one_field(self):
        config = self.config()
        self.apply(config, {'container.image': 'rocm/vllm:latest'})
        self.assertEqual(config['container']['image'], 'rocm/vllm:latest')
        self.assertEqual(config['server_params']['limit_mm_per_prompt']['image'], 4)

    def test_nested_object_means_its_dotted_path(self):
        nested, dotted = self.config(), self.config()
        self.apply(
            nested, {'server_params': {'model': 'llama'}, 'container': {'runtime': {'args': {'volumes[1]': '/m'}}}}
        )
        self.apply(dotted, {'server_params.model': 'llama', 'container.runtime.args.volumes[1]': '/m'})
        self.assertEqual(nested, dotted)
        self.assertEqual(nested['container']['runtime']['args']['volumes'][1], '/m:/models:ro')

    def test_null_deletes_the_key(self):
        config = self.config()
        self.apply(config, {'host.nic_link_speed': None, 'image': None})
        self.assertNotIn('nic_link_speed', config['host'])
        self.assertNotIn('image', config['container'])
        self.assertEqual(config['server_params']['limit_mm_per_prompt'], {})

    def test_null_on_a_list_element_is_rejected(self):
        with self.assertRaisesRegex(
            scj.GenerationError, r"null on the list element container\.runtime\.args\.volumes\[1\]"
        ):
            self.apply(self.config(), {'container.runtime.args.volumes[1]': None})

    def test_list_replaces_the_whole_list(self):
        config = self.config()
        self.apply(config, {'nic_link_interfaces': ['eth0', 'eth1']})
        self.assertEqual(config['host']['nic_link_interfaces'], ['eth0', 'eth1'])

    def test_override_replaces_a_concrete_value(self):
        config = self.config()
        self.apply(config, {'nic_link_speed': '200000'})
        self.assertEqual(config['host']['nic_link_speed'], '200000')

    def test_override_follows_replace_or_splice(self):
        config = self.config()
        self.apply(config, {'rvs.path': '/opt/rocm-7.0', 'NCCL_SOCKET_IFNAME': 'enp49s0'})
        self.assertEqual(config['rvs']['path'], '/opt/rocm-7.0/bin')
        self.assertEqual(config['container']['env']['NCCL_SOCKET_IFNAME'], 'enp49s0')

    def test_key_that_matches_nothing_is_an_error(self):
        for overrides in ({'NCCL_SOCKET_IFNAM': 'x'}, {'container.imag': 'x'}, {'container': {'env': {'X': 'y'}}}):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(scj.GenerationError, 'matches no field in the base config'):
                    self.apply(self.config(), overrides)

    def test_documentation_keys_are_skipped(self):
        config = self.config()
        self.assertEqual(
            self.apply(config, {'_comment': 'mine', 'host': {'_note': 'x', 'os_version': 'u'}})[0][0], 'host.os_version'
        )
        self.assertEqual(config['_comment'], BASE['_comment'])

    def test_dotted_key_wins_over_flat_key_on_the_same_field(self):
        config = {'a': {'image': '<changeme>'}, 'b': {'image': '<changeme>'}}
        planned = self.apply(config, {'a.image': 'specific', 'image': 'general'})
        self.assertEqual(config, {'a': {'image': 'specific'}, 'b': {'image': 'general'}})
        self.assertEqual(planned[0], ('image', [('b', 'image')], 'general'))

    def test_flat_key_fully_covered_by_dotted_keys_is_not_an_error(self):
        config = {'a': {'image': '<changeme>'}}
        self.apply(config, {'image': 'general', 'a.image': 'specific'})
        self.assertEqual(config['a']['image'], 'specific')

    def test_a_field_set_twice_is_an_error(self):
        with self.assertRaisesRegex(scj.GenerationError, "both set container.image"):
            self.apply(self.config(), {'container.image': 'a', 'container': {'image': 'b'}})

    def test_overlapping_fields_are_an_error(self):
        with self.assertRaisesRegex(scj.GenerationError, r'overlap: host\.fw_dict\.PM is inside host\.fw_dict'):
            self.apply(self.config(), {'host.fw_dict': ['x'], 'host.fw_dict.PM': '1'})

    def test_flat_key_matching_an_object_and_a_value_is_an_error(self):
        config = {'model': {'id': 'x', 'remote': 0}, 'server_params': {'model': '<changeme>'}}
        with self.assertRaisesRegex(
            scj.GenerationError,
            r"'model' matches both an object and a value \(model, server_params\.model\).*'\.model'",
        ):
            self.apply(config, {'model': 'llama'})
        self.assertEqual(config['model'], {'id': 'x', 'remote': 0})

    def test_a_leading_dot_sets_only_the_top_level_field(self):
        config = {'model': '<changeme>', 'server_params': {'model': 'kept'}}
        self.apply(config, {'.model': 'llama'})
        self.assertEqual(config, {'model': 'llama', 'server_params': {'model': 'kept'}})

    def test_the_dotted_form_of_a_shadowed_field_sets_only_that_field(self):
        config = {'model': {'id': 'x'}, 'server_params': {'model': '<changeme>'}}
        self.apply(config, {'server_params.model': 'llama'})
        self.assertEqual(config, {'model': {'id': 'x'}, 'server_params': {'model': 'llama'}})

    def test_overlap_under_an_empty_key(self):
        with self.assertRaisesRegex(scj.GenerationError, 'overlap'):
            self.apply({'': {'image': '<detect>'}}, {'': None, 'image': 'x'})

    def test_empty_object_is_an_error(self):
        with self.assertRaisesRegex(scj.GenerationError, "'container.env' is an empty object"):
            self.apply(self.config(), {'container': {'env': {}}})


class TestFacts(unittest.TestCase):
    def apply(self, config, detected=None):
        return scj.apply_facts(config, scj.fact_table(DETECTED if detected is None else detected))

    def config(self):
        return json.loads(json.dumps(BASE))

    def test_fact_table_skips_underscore_blocks_and_flattens_nested_ones(self):
        table = scj.fact_table(DETECTED)
        self.assertEqual(table['fw_dict.CP_MEC1'], '194')
        self.assertEqual(table['rvs.path'], '/opt/rocm')
        self.assertNotIn('backend_nic_count', table)
        self.assertFalse([key for key in table if key.startswith('_')])
        self.assertEqual(scj.fact_table({'a': None, 'b': '1'}), {'b': '1'})

    def test_fills_placeholders_by_leaf_name_dotted_key_and_firmware_block(self):
        config = self.config()
        filled = self.apply(config)
        self.assertEqual(config['host']['os_version'], 'Ubuntu 22.04.5 LTS')
        self.assertEqual(config['host']['fw_dict'], {'CP_MEC1': '194', 'PM': '07.85.22.02'})
        self.assertEqual(config['rvs']['path'], '/opt/rocm/bin')
        self.assertEqual(config['container']['env']['NCCL_SOCKET_IFNAME'], 'enp49s0')
        self.assertIn((('host', 'fw_dict', 'PM'), 'fw_dict.PM'), filled)

    def test_a_list_fact_replaces_the_list(self):
        config = self.config()
        filled = self.apply(config)
        self.assertEqual(config['host']['nic_link_interfaces'], ['eth0', 'eth1'])
        self.assertIn((('host', 'nic_link_interfaces'), 'nic_link_interfaces'), filled)

    def test_a_list_fact_is_applied_once_to_a_list_with_several_placeholders(self):
        config = {'nic_link_interfaces': ['<changeme>', '<changeme>']}
        self.assertEqual(len(self.apply(config)), 1)
        self.assertEqual(config['nic_link_interfaces'], ['eth0', 'eth1'])

    def test_a_list_fact_never_replaces_a_list_holding_a_value(self):
        config = {'nic_link_interfaces': ['eth-fixed', '<changeme>']}
        self.assertEqual(self.apply(config), [])
        self.assertEqual(config['nic_link_interfaces'], ['eth-fixed', '<changeme>'])

    def test_an_indexed_override_survives_a_list_fact(self):
        config = {'nic_link_interfaces': ['<changeme>', '<changeme>']}
        scj.apply_overrides(config, scj.match_overrides(config, {'nic_link_interfaces[0]': 'eth-fixed'}))
        self.apply(config)
        self.assertEqual(config['nic_link_interfaces'], ['eth-fixed', '<changeme>'])

    def test_a_value_with_several_markers_is_left_for_an_override(self):
        config = {'rvs': {'path': '<changeme>:<changeme>'}}
        self.assertEqual(self.apply(config), [])
        self.assertEqual(config['rvs']['path'], '<changeme>:<changeme>')

    def test_a_text_fact_fills_one_list_element(self):
        config = {'NCCL_SOCKET_IFNAME': ['lo', '<changeme>']}
        self.apply(config)
        self.assertEqual(config['NCCL_SOCKET_IFNAME'], ['lo', 'enp49s0'])

    def test_concrete_values_are_never_replaced(self):
        config = {'os_version': 'Ubuntu 24.04', 'nic_link_speed': '400000'}
        self.assertEqual(self.apply(config, {'os_version': 'x', 'nic_link_speed': '200000'}), [])
        self.assertEqual(config, {'os_version': 'Ubuntu 24.04', 'nic_link_speed': '400000'})

    def test_measured_only_readings_are_never_written(self):
        config = self.config()
        self.apply(config)
        self.assertEqual(config['host']['backend_nic_count'], '<changeme>')
        self.assertEqual(config['host']['nic_link_speed'], '400000')

    def test_an_ambiguous_fact_stays_for_a_human(self):
        config = self.config()
        self.apply(config)
        self.assertEqual(config['container']['env']['NCCL_IB_GID_INDEX'], '<ambiguous 3|1>')
        self.assertIn('container.env.NCCL_IB_GID_INDEX', find_placeholders(config))

    def test_placeholders_without_a_fact_stay(self):
        config = self.config()
        self.apply(config)
        self.assertEqual(config['container']['image'], '<changeme>')
        self.assertEqual(config['server_params']['model'], '<changeme>')

    def test_placeholder_in_a_key_is_left_alone(self):
        config = {'mounts': {'<changeme>': '/models'}}
        self.assertEqual(self.apply(config, {'mounts': 'x'}), [])
        self.assertEqual(config, {'mounts': {'<changeme>': '/models'}})

    def test_documentation_keys_are_not_filled(self):
        config = {'_os_version': '<changeme>', 'os_version': '<changeme>'}
        self.apply(config)
        self.assertEqual(config['_os_version'], '<changeme>')


class GeneratorTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.base_dir = os.path.join(self.dir, 'shipped')
        os.makedirs(self.base_dir)
        self.base = self.write('shipped/sample.json', BASE)
        self.thresholds = {'cell': {'busbw': {'kind': 'min', 'value': 300}}}
        self.write('shipped/sample_threshold.json', self.thresholds)
        self.detected = self.write('detected_config_inputs.json', DETECTED)
        self.output = os.path.join(self.dir, 'out', 'generated.json')
        # The real installed tree must never be the target of a test write.
        installed = patch.object(scj, 'installed_input_dir', return_value=os.path.join(self.dir, 'installed'))
        installed.start()
        self.addCleanup(installed.stop)

    def write(self, name, data):
        path = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(data if isinstance(data, str) else json.dumps(data))
        return path

    def read(self, path):
        with open(path, encoding='utf-8') as f:
            return json.load(f)

    def overrides(self, data):
        return self.write('overrides.json', data)

    def full_overrides(self):
        return self.overrides(
            {
                'backend_nic_count': '8',
                'container.image': 'rocm/vllm:latest',
                'NCCL_IB_GID_INDEX': '3',
                'container.runtime.args.volumes[1]': '/shared/models',
                'server_params': {'model': 'llama'},
            }
        )

    def run_cli(self, *argv):
        generator = scj.SuiteConfigJsonGenerator()
        args = generator.get_parser().parse_args(list(argv))
        out, err = io.StringIO(), io.StringIO()
        code = 0
        with redirect_stdout(out), redirect_stderr(err):
            try:
                generator.generate(args)
            except SystemExit as exc:
                code = exc.code
        return code, out.getvalue(), err.getvalue()


class TestThreshold(GeneratorTestCase):
    def test_copied_next_to_the_output_and_re_pointed(self):
        result = scj.generate_suite_config(self.base, self.detected, self.full_overrides(), self.output)
        copy_path = os.path.join(self.dir, 'out', 'generated_threshold.json')
        self.assertEqual(result.threshold, (os.path.join(self.base_dir, 'sample_threshold.json'), copy_path))
        self.assertEqual(self.read(self.output)['threshold_json'], 'generated_threshold.json')
        self.assertEqual(self.read(copy_path), self.thresholds)

    def test_absolute_threshold_path(self):
        absolute = self.write('elsewhere/t.json', self.thresholds)
        self.overrides({'threshold_json': absolute})
        scj.generate_suite_config(self.base, None, os.path.join(self.dir, 'overrides.json'), self.output)
        self.assertEqual(self.read(os.path.join(self.dir, 'out', 'generated_threshold.json')), self.thresholds)

    def test_override_names_a_sibling_of_the_base_config(self):
        self.write('shipped/mi325x_threshold.json', {'other': 1})
        base = self.write('shipped/needs_threshold.json', {'threshold_json': '<changeme>'})
        scj.generate_suite_config(base, None, self.overrides({'threshold_json': 'mi325x_threshold.json'}), self.output)
        self.assertEqual(self.read(os.path.join(self.dir, 'out', 'generated_threshold.json')), {'other': 1})

    def test_placeholder_is_left_and_reported_and_nothing_is_copied(self):
        base = self.write('shipped/needs_threshold.json', {'threshold_json': '<changeme>', 'os_version': '<changeme>'})
        result = scj.generate_suite_config(base, self.detected, output=self.output)
        self.assertIsNone(result.threshold)
        self.assertEqual(result.unresolved, [(self.output, 'threshold_json', '<changeme>')])
        self.assertEqual(os.listdir(os.path.join(self.dir, 'out')), ['generated.json'])

    def test_config_without_thresholds(self):
        base = self.write('shipped/plain.json', {'os_version': '<changeme>', 'threshold_json': ''})
        result = scj.generate_suite_config(base, self.detected, output=self.output)
        self.assertIsNone(result.threshold)
        self.assertEqual(self.read(self.output)['threshold_json'], '')

    def test_missing_threshold_file_stops_and_writes_nothing(self):
        os.remove(os.path.join(self.base_dir, 'sample_threshold.json'))
        with self.assertRaisesRegex(scj.GenerationError, "threshold_json 'sample_threshold.json' not found"):
            scj.generate_suite_config(self.base, self.detected, output=self.output)
        self.assertFalse(os.path.exists(os.path.join(self.dir, 'out')))

    def test_placeholders_in_the_threshold_copy_are_reported_with_its_file(self):
        self.write('shipped/sample_threshold.json', {'cell': {'busbw': '<changeme>'}})
        result = scj.generate_suite_config(self.base, self.detected, self.full_overrides(), self.output)
        self.assertEqual(
            result.unresolved, [(os.path.join(self.dir, 'out', 'generated_threshold.json'), 'cell.busbw', '<changeme>')]
        )

    def test_output_may_not_overwrite_the_threshold_source(self):
        output = os.path.join(self.base_dir, 'sample_threshold.json')
        with self.assertRaisesRegex(scj.GenerationError, 'would overwrite'):
            scj.generate_suite_config(self.base, self.detected, output=output)
        self.assertEqual(self.read(output), self.thresholds)

    def test_a_copied_config_falls_back_to_the_shipped_threshold_file(self):
        shipped = os.path.join(str(resources.files('cvs.input')), 'config_file', 'inference', 'vllm')
        name = 'mi3xx_vllm_minimax-m3_bf16_single.json'
        with open(os.path.join(shipped, name), encoding='utf-8') as f:
            copied = self.write(f'copied/{name}', f.read())
        result = scj.generate_suite_config(copied, self.detected, output=self.output)
        packaged, _ = result.threshold
        self.assertEqual(os.path.basename(packaged), self.read(copied)['threshold_json'])
        self.assertTrue(packaged.startswith(shipped))
        self.assertTrue(os.path.isfile(os.path.join(self.dir, 'out', 'generated_threshold.json')))

    def test_a_link_to_the_source_is_replaced_by_an_independent_copy(self):
        os.makedirs(os.path.join(self.dir, 'out'))
        source = self.write('elsewhere/t.json', self.thresholds)
        link = os.path.join(self.dir, 'out', 'generated_threshold.json')
        os.symlink(source, link)
        base = self.write(
            'out/generated.json', {'threshold_json': 'generated_threshold.json', 'os_version': '<changeme>'}
        )
        scj.generate_suite_config(base, self.detected)
        self.assertFalse(os.path.islink(link))
        self.assertEqual(self.read(link), self.thresholds)

    def test_copy_is_byte_for_byte(self):
        raw = json.dumps({'cell': {'note': 'caf\u00e9'}}, indent=3).encode('utf-16')
        with open(os.path.join(self.base_dir, 'sample_threshold.json'), 'wb') as f:
            f.write(raw)
        scj.generate_suite_config(self.base, self.detected, self.full_overrides(), self.output)
        with open(os.path.join(self.dir, 'out', 'generated_threshold.json'), 'rb') as f:
            self.assertEqual(f.read(), raw)

    def test_rerun_in_place_keeps_its_own_copy(self):
        scj.generate_suite_config(self.base, self.detected, self.full_overrides(), self.output)
        result = scj.generate_suite_config(self.output, self.detected, self.full_overrides())
        copy_path = os.path.join(self.dir, 'out', 'generated_threshold.json')
        self.assertEqual(result.threshold, (copy_path, copy_path))
        self.assertEqual(self.read(copy_path), self.thresholds)
        self.assertEqual(self.read(self.output)['threshold_json'], 'generated_threshold.json')


class TestGeneratorCli(GeneratorTestCase):
    def test_name_and_parser(self):
        generator = scj.SuiteConfigJsonGenerator()
        self.assertEqual(generator.get_name(), 'suite_config_json')
        args = generator.get_parser().parse_args(['--base_json', 'b.json', '-o', 'o.json'])
        self.assertEqual(
            (args.base_json, args.detected_config, args.override_config, args.output), ('b.json', None, None, 'o.json')
        )

    def test_is_a_beta_generator(self):
        self.assertEqual(scj.SuiteConfigJsonGenerator().get_cli_status(), 'beta')
        with patch.dict(os.environ, {'CVS_BETA': ''}), redirect_stdout(io.StringIO()) as out:
            with self.assertRaises(SystemExit) as ctx:
                _run_generator('suite_config_json', ['-h'])
        self.assertEqual(ctx.exception.code, 1)
        self.assertIn("Generator 'suite_config_json' not found", out.getvalue())

    @patch.dict(os.environ, {'CVS_BETA': '1'})
    def test_usage_errors_exit_1_and_help_exits_0_through_cvs_generate(self):
        for argv, expected in (([], 1), (['--base_json', 'b.json', '--bogus'], 1), (['-h'], 0)):
            with self.subTest(argv=argv):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        _run_generator('suite_config_json', argv)
                self.assertEqual(ctx.exception.code, expected)

    def test_exit_0_when_nothing_is_left(self):
        code, out, err = self.run_cli(
            '--base_json', self.base, '--detected_config', self.detected, '--override_config', self.full_overrides(),
            '--output', self.output,
        )  # fmt: skip
        self.assertEqual((code, err), (0, ''))
        self.assertIn(f'Wrote {self.output} from {self.base}', out)
        self.assertIn('overrides: 5 fields  detected facts: 6 fields', out)
        self.assertIn('thresholds: ', out)
        self.assertNotIn('Unresolved', out)
        generated = self.read(self.output)
        self.assertEqual(find_placeholders(generated), [])
        self.assertEqual(generated['container']['env']['NCCL_IB_GID_INDEX'], '3')
        self.assertEqual(generated['host']['_example_os_version'], 'Ubuntu 24.04')
        self.assertEqual(list(generated), list(BASE))

    def test_exit_2_lists_file_path_and_marker(self):
        code, out, _ = self.run_cli('--base_json', self.base, '--detected_config', self.detected, '-o', self.output)
        self.assertEqual(code, scj.EXIT_UNRESOLVED)
        self.assertIn('Unresolved: 5 fields still hold a placeholder', out)
        self.assertIn(f'  {self.output}  (answer each in --override_config)\n', out)
        lines = [line.split() for line in out.splitlines() if line.startswith('    ')]
        self.assertEqual(
            lines,
            [
                ['host.backend_nic_count', '<changeme>'],
                ['container.image', '<changeme>'],
                ['container.env.NCCL_IB_GID_INDEX', '<ambiguous', '3|1>'],
                ['container.runtime.args.volumes[1]', '<changeme-models-mount>'],
                ['server_params.model', '<changeme>'],
            ],
        )
        self.assertTrue(os.path.exists(self.output))

    def test_reported_paths_are_valid_override_keys(self):
        result = scj.generate_suite_config(self.base, self.detected, output=self.output)
        config = self.read(self.output)
        for _, path, _ in result.unresolved:
            with self.subTest(path=path):
                self.assertIsNotNone(scj.resolve_path(config, scj.parse_key(path)))

    def test_each_reported_path_pasted_back_sets_exactly_that_field(self):
        base = self.write(
            'shipped/shadowed.json',
            {
                'model': '<changeme>',
                'server_params': {'model': 'kept'},
                'image': '<changeme>',
                'container': {'env': {'X': '<changeme>'}},
            },
        )
        first = scj.generate_suite_config(base, self.detected, output=self.output)
        keys = [path for _, path, _ in first.unresolved]
        self.assertEqual(keys, ['.model', 'image', 'container.env.X'])
        second = scj.generate_suite_config(base, None, self.overrides({key: 'answer' for key in keys}), self.output)
        self.assertEqual(second.unresolved, [])
        self.assertEqual(
            self.read(self.output),
            {
                'model': 'answer',
                'server_params': {'model': 'kept'},
                'image': 'answer',
                'container': {'env': {'X': 'answer'}},
            },
        )

    def test_flat_key_with_several_matches_is_listed(self):
        overrides = self.overrides({'image': 'x', 'model': 'm', 'backend_nic_count': '8', 'NCCL_IB_GID_INDEX': '3'})
        _, out, _ = self.run_cli(
            '--base_json',
            self.base,
            '--detected_config',
            self.detected,
            '--override_config',
            overrides,
            '-o',
            self.output,
        )
        self.assertIn('image set 2 fields: container.image, server_params.limit_mm_per_prompt.image', out)

    def test_exit_1_needs_an_input(self):
        code, out, err = self.run_cli('--base_json', self.base, '-o', self.output)
        self.assertEqual((code, out), (1, ''))
        self.assertIn('nothing to apply', err)
        self.assertFalse(os.path.exists(self.output))

    def test_exit_1_writes_nothing(self):
        cases = {
            'typo': self.write('typo.json', {'container.imag': 'x'}),
            'not json': self.write('bad.json', '{"a": '),
            'not an object': self.write('list.json', ['a']),
            'missing': os.path.join(self.dir, 'missing.json'),
        }
        for name, overrides in cases.items():
            with self.subTest(name):
                code, out, err = self.run_cli(
                    '--base_json', self.base, '--override_config', overrides, '-o', self.output
                )
                self.assertEqual((code, out), (1, ''))
                self.assertTrue(err.startswith('ERROR: '))
                self.assertFalse(os.path.exists(os.path.join(self.dir, 'out')))

    def test_bad_base_and_detected_files(self):
        for args in (
            ('--base_json', self.write('b.json', '[1]'), '--detected_config', self.detected),
            ('--base_json', self.base, '--detected_config', self.write('d.json', 'nope')),
        ):
            with self.subTest(args=args):
                self.assertEqual(self.run_cli(*args, '-o', self.output)[0], 1)

    def test_in_place_inside_the_installed_tree_is_refused(self):
        shipped = self.write('installed/config_file/platform/host.json', {'os_version': '<changeme>'})
        code, _, err = self.run_cli('--base_json', shipped, '--detected_config', self.detected)
        self.assertEqual(code, 1)
        self.assertIn('inside the CVS input tree that holds the shipped configs', err)
        self.assertEqual(self.read(shipped), {'os_version': '<changeme>'})
        code, _, _ = self.run_cli('--base_json', self.base, '--detected_config', self.detected, '-o', shipped)
        self.assertEqual(code, 1)

    def test_the_input_tree_of_a_source_checkout_is_refused_too(self):
        shipped = self.write('clone/cvs/input/config_file/platform/host.json', {'os_version': '<changeme>'})
        code, _, err = self.run_cli('--base_json', shipped, '--detected_config', self.detected)
        self.assertEqual(code, 1)
        self.assertIn(os.path.join('clone', 'cvs', 'input'), err)
        self.assertEqual(self.read(shipped), {'os_version': '<changeme>'})

    def test_a_symlink_inside_the_input_tree_is_refused(self):
        outside = self.write('work/host.json', {'os_version': '<changeme>'})
        self.write('clone/cvs/input/config_file/platform/keep.json', {})
        link = os.path.join(self.dir, 'clone', 'cvs', 'input', 'config_file', 'platform', 'host.json')
        os.symlink(outside, link)
        code, _, err = self.run_cli('--base_json', outside, '--detected_config', self.detected, '-o', link)
        self.assertEqual(code, 1)
        self.assertIn('inside the CVS input tree', err)
        self.assertTrue(os.path.islink(link))

    def test_in_place_outside_the_input_tree(self):
        for name in ('work/host.json', 'other/cvs/input/host.json', 'cvs/data/input/config_file/host.json'):
            with self.subTest(name=name):
                working = self.write(name, {'os_version': '<changeme>'})
                self.assertEqual(self.run_cli('--base_json', working, '--detected_config', self.detected)[0], 0)
                self.assertEqual(self.read(working), {'os_version': 'Ubuntu 22.04.5 LTS'})

    def test_output_may_not_overwrite_an_input(self):
        overrides = self.full_overrides()
        for output in (self.detected, overrides):
            with self.subTest(output=output):
                code, _, err = self.run_cli(
                    '--base_json', self.base, '--detected_config', self.detected, '--override_config', overrides, '-o', output
                )  # fmt: skip
                self.assertEqual(code, 1)
                self.assertIn('would overwrite', err)

    def test_unwritable_output_leaves_nothing_behind(self):
        blocker = self.write('blocker', 'a file, not a folder')
        code, _, err = self.run_cli(
            '--base_json', self.base, '--detected_config', self.detected, '-o', os.path.join(blocker, 'x.json')
        )
        self.assertEqual(code, 1)
        self.assertIn('cannot write', err)

    def test_a_failed_move_removes_every_staged_file(self):
        with patch.object(scj.os, 'replace', side_effect=OSError(28, 'No space left on device', self.output)):
            code, _, err = self.run_cli('--base_json', self.base, '--detected_config', self.detected, '-o', self.output)
        self.assertEqual(code, 1)
        self.assertIn('No space left on device', err)
        self.assertEqual(os.listdir(os.path.join(self.dir, 'out')), [])

    def test_a_late_failure_restores_files_already_moved_in(self):
        copy_path = os.path.join(self.dir, 'out', 'generated_threshold.json')
        self.write('out/generated_threshold.json', {'old': 'threshold'})
        self.write('out/generated.json', {'old': 'config'})
        real_replace = os.replace

        def replace(src, dst):
            if dst == self.output and src.endswith('.tmp'):
                raise OSError(28, 'No space left on device', dst)
            real_replace(src, dst)

        with patch.object(scj.os, 'replace', side_effect=replace):
            code, _, _ = self.run_cli(
                '--base_json', self.base, '--detected_config', self.detected, '--override_config', self.full_overrides(),
                '-o', self.output,
            )  # fmt: skip
        self.assertEqual(code, 1)
        self.assertEqual(self.read(copy_path), {'old': 'threshold'})
        self.assertEqual(self.read(self.output), {'old': 'config'})
        self.assertEqual(
            sorted(os.listdir(os.path.join(self.dir, 'out'))), ['generated.json', 'generated_threshold.json']
        )

    def test_writing_no_files_does_nothing(self):
        self.assertIsNone(scj.write_outputs([]))

    def test_an_output_that_is_a_folder_changes_nothing(self):
        os.makedirs(self.output)
        self.write('out/generated_threshold.json', {'old': 'threshold'})
        code, _, err = self.run_cli(
            '--base_json', self.base, '--detected_config', self.detected, '--override_config', self.full_overrides(),
            '-o', self.output,
        )  # fmt: skip
        self.assertEqual(code, 1)
        self.assertIn('it is a folder', err)
        self.assertEqual(self.read(os.path.join(self.dir, 'out', 'generated_threshold.json')), {'old': 'threshold'})

    def test_an_existing_file_keeps_its_mode(self):
        private = self.write('work/private.json', {'os_version': '<changeme>'})
        os.chmod(private, 0o600)
        old = os.umask(0o022)
        try:
            scj.generate_suite_config(private, self.detected)
        finally:
            os.umask(old)
        self.assertEqual(stat.S_IMODE(os.stat(private).st_mode), 0o600)

    def test_written_files_get_the_usual_mode_and_keep_unicode(self):
        base = self.write('shipped/u.json', {'_comment': 'a \u2014 b', 'os_version': '<changeme>'})
        old = os.umask(0o022)
        try:
            scj.generate_suite_config(base, self.detected, output=self.output)
        finally:
            os.umask(old)
        self.assertEqual(stat.S_IMODE(os.stat(self.output).st_mode), 0o644)
        with open(self.output, encoding='utf-8') as f:
            self.assertIn('a \u2014 b', f.read())


class TestInstalledInputDir(unittest.TestCase):
    def test_is_the_package_input_folder_holding_the_shipped_configs(self):
        root = scj.installed_input_dir()
        self.assertTrue(os.path.isfile(os.path.join(root, 'config_file', 'platform', 'host_config.json')))
        self.assertEqual(scj.shipped_input_dir(os.path.join(root, 'config_file', 'platform', 'host_config.json')), root)


def _leaves(node, parts=()):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _leaves(value, parts + (key,))
    elif isinstance(node, list) and node:
        for index, value in enumerate(node):
            yield from _leaves(value, parts + (index,))
    else:
        yield parts, node


def _dotted(parts):
    return '.'.join(part for part in parts if not isinstance(part, int))


class TestShippedConfigs(unittest.TestCase):
    """Every shipped config resolved with a facts file holding every key the shipped template detects."""

    @classmethod
    def setUpClass(cls):
        cls.config_root = str(resources.files('cvs.input').joinpath('config_file'))
        with open(default_template_path(), encoding='utf-8') as f:
            template = json.load(f)
        cls.names = set(scj.fact_table(template))
        # A fact that fills list elements is read as a list on a node, so it is given as one here.
        cls.list_keys = set()
        for _, config in cls.configs(cls):
            for parts, _ in iter_placeholders(config):
                key = template_lib.fact_key(_dotted(parts), cls.names)
                if isinstance(parts[-1], ListIndex) and key:
                    cls.list_keys.add(key)

        def lookup(key):
            return [[f'{key}-0', f'{key}-1']] if key in cls.list_keys else [f'detected-{key}']

        cls.facts, _ = build_detected_config(template, lookup)

    def configs(self):
        for path in template_lib.config_files([self.config_root]):
            with open(path, encoding='utf-8') as f:
                config = json.load(f)
            if isinstance(config, dict) and not path.endswith('threshold.json'):
                yield path, config

    def test_list_facts_are_lists(self):
        self.assertIn('nic_link_interfaces', self.list_keys)
        self.assertEqual(self.facts['nic_link_interfaces'], ['nic_link_interfaces-0', 'nic_link_interfaces-1'])

    def test_only_fields_meant_for_a_human_remain_and_set_values_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            detected = os.path.join(tmp, 'detected.json')
            with open(detected, 'w', encoding='utf-8') as f:
                json.dump(self.facts, f)
            for path, config in self.configs():
                rel = os.path.relpath(path, self.config_root)
                output = os.path.join(tmp, 'out', rel)
                result = scj.generate_suite_config(path, detected, output=output)
                for _, field, _ in result.unresolved:
                    dotted = '.'.join(part for part in field.replace('[', '.[').split('.') if not part.startswith('['))
                    with self.subTest(config=rel, field=field):
                        self.assertIsNone(template_lib.fact_key(dotted, self.names))
                        group, _ = template_lib.not_detected_group(dotted)
                        measured = dotted.rsplit('.', 1)[-1] in template_lib.MEASURED_ONLY_FACTS
                        self.assertTrue(group or measured, f'{field} is neither detected nor meant for a human')
                with open(output, encoding='utf-8') as f:
                    generated = json.load(f)
                for parts, value in _leaves(config):
                    if is_placeholder(value) or parts == ('threshold_json',):
                        continue
                    with self.subTest(config=rel, field=parts):
                        self.assertEqual(scj._parent(generated, parts)[parts[-1]], value)
                for parts, key in result.filled:
                    if key in self.list_keys:
                        with self.subTest(config=rel, field=parts):
                            self.assertEqual(scj._parent(generated, parts)[parts[-1]], self.facts[key])

    def test_every_named_threshold_file_travels_with_its_config(self):
        carried = 0
        with tempfile.TemporaryDirectory() as tmp:
            detected = os.path.join(tmp, 'detected.json')
            with open(detected, 'w', encoding='utf-8') as f:
                json.dump(self.facts, f)
            for path, config in self.configs():
                name = config.get('threshold_json')
                if not isinstance(name, str) or not name or '<' in name:
                    continue
                output = os.path.join(tmp, 'out', f'{carried}.json')
                with self.subTest(config=path):
                    scj.generate_suite_config(path, detected, output=output)
                    copy_path = os.path.join(tmp, 'out', f'{carried}_threshold.json')
                    with open(output, encoding='utf-8') as f:
                        self.assertEqual(json.load(f)['threshold_json'], f'{carried}_threshold.json')
                    with (
                        open(os.path.join(os.path.dirname(path), name), 'rb') as source,
                        open(copy_path, 'rb') as copied,
                    ):
                        self.assertEqual(source.read(), copied.read())
                carried += 1
        self.assertGreater(carried, 0)


if __name__ == '__main__':
    unittest.main()
