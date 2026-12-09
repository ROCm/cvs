import json
import os
import tempfile
import unittest

from cvs.lib import detected_config_template as tpl

FACT_KEYS = ['os_version', 'kernel_version', 'NCCL_IB_HCA', 'rvs.path', 'nic_link_speed', 'backend_nic_count']

PLATFORM = {
    '_comment': 'comments are never fields <changeme>',
    'host': {
        'os_version': '<changeme>',
        'fw_dict': {'PM': '<changeme>', 'VCN': '<changeme>'},
        'nic_link_speed': '400000',
        'nic_list': ['<changeme>'],
        '_example_os_version': '<changeme>',
    },
}
TRAINING = {
    'container': {'image': '<changeme>'},
    'env': {'NCCL_IB_HCA': '<changeme>'},
    'rvs': {'path': '<changeme>/bin'},
    'agfhc': {'path': '<changeme>'},
    'models': [{'models_dir': '<changeme-models-mount>'}],
    'new_knob': '<changeme>',
    'fw_dict': {'VCN': '<changeme>', 'SDMA0': '<changeme>'},
}


class TestBuildTemplate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.platform = self._write('a/platform.json', PLATFORM)
        self.training = self._write('b/training.json', TRAINING)
        self.template, self.unclassified = tpl.build_template([self.tmp.name], FACT_KEYS)

    def _write(self, relpath, content):
        path = os.path.join(self.tmp.name, relpath)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write(content if isinstance(content, str) else json.dumps(content))
        return path

    def _keys(self):
        return self._only_keys(self.template)

    @staticmethod
    def _only_keys(template):
        return {k: v for k, v in template.items() if not k.startswith('_')}

    def test_placeholders_with_a_reader_are_detected(self):
        self.assertEqual(
            self._keys(),
            {
                'os_version': tpl.DETECT,
                'rvs.path': tpl.DETECT,
                'fw_dict': {'PM': tpl.DETECT, 'VCN': tpl.DETECT, 'SDMA0': tpl.DETECT},
                'NCCL_IB_HCA': tpl.DETECT_AMBIGUOUS,
            },
        )

    def test_keys_follow_the_reader_order_and_firmware_ids_their_first_config(self):
        self.assertEqual(list(self._keys()), ['os_version', 'rvs.path', 'fw_dict', 'NCCL_IB_HCA'])
        self.assertEqual(list(self.template['fw_dict']), ['PM', 'VCN', 'SDMA0'])

    def test_expected_value_fields_are_measured_only_placeholder_or_not(self):
        self.assertEqual(self.template[tpl.MEASURED_ONLY], {'nic_link_speed': tpl.DETECT})

    def test_keys_no_config_carries_are_left_out(self):
        self.assertNotIn('kernel_version', self.template)
        self.assertNotIn('backend_nic_count', self.template[tpl.MEASURED_ONLY])

    def test_placeholders_no_node_can_answer(self):
        self.assertEqual(self.template[tpl.NOT_DETECTED], {'_site_paths': ['models_dir'], '_containers': ['image']})

    def test_placeholders_no_rule_covers_are_reported(self):
        expected = {'host.nic_list': [self.platform], 'agfhc.path': [self.training], 'new_knob': [self.training]}
        self.assertEqual(self.unclassified, expected)
        self.assertEqual(self.template[tpl.UNCLASSIFIED], expected)

    def test_comments_describe_the_directives(self):
        self.assertIn('_comment_values', self.template)
        self.assertIn(tpl.DETECT_AMBIGUOUS, self.template['_comment_values'])

    def test_a_single_config_file_is_scanned_alone(self):
        template, unclassified = tpl.build_template([self.training], FACT_KEYS)
        self.assertEqual(
            self._only_keys(template),
            {
                'rvs.path': tpl.DETECT,
                'fw_dict': {'VCN': tpl.DETECT, 'SDMA0': tpl.DETECT},
                'NCCL_IB_HCA': tpl.DETECT_AMBIGUOUS,
            },
        )
        self.assertNotIn('os_version', template)
        self.assertEqual(sorted(unclassified), ['agfhc.path', 'new_knob'])

    def test_config_files_takes_files_and_directories(self):
        self.assertEqual(list(tpl.config_files([self.training])), [self.training])
        self.assertEqual(list(tpl.config_files([self.tmp.name])), [self.platform, self.training])

    def test_a_config_that_is_not_json_names_the_file(self):
        bad = self._write('c/broken.json', '{"os_version": ')
        with self.assertRaisesRegex(tpl.TemplateError, bad):
            tpl.build_template([self.tmp.name], FACT_KEYS)

    def test_key_comment_sits_before_its_key(self):
        self._write('d/mori.json', {'MASTER_ADDR': '<changeme>'})
        template, _ = tpl.build_template([self.tmp.name], FACT_KEYS + ['MASTER_ADDR'])
        keys = list(template)
        self.assertEqual(keys.index('_comment_MASTER_ADDR') + 1, keys.index('MASTER_ADDR'))


class TestFactKey(unittest.TestCase):
    def test_rules(self):
        keys = {'os_version', 'rvs.path'}
        self.assertEqual(tpl.fact_key('host.fw_dict.PM', keys), 'fw_dict.PM')
        self.assertEqual(tpl.fact_key('rvs.path', keys), 'rvs.path')
        self.assertIsNone(tpl.fact_key('agfhc.path', keys))
        self.assertEqual(tpl.fact_key('host.os_version', keys), 'os_version')
        self.assertIsNone(tpl.fact_key('host.image', keys))


class TestSharedMarkers(unittest.TestCase):
    """The scanner uses the markers of cvs.lib.utils.placeholders, so every form a run rejects is scanned."""

    def test_every_marker_form_is_a_placeholder_field(self):
        config = {'a': '<auto-detect>', 'b': '<changeme-x>', 'c': '<ambiguous rdma0|rdma1>', 'd': 'cat < changeme.txt'}
        self.assertEqual(list(tpl._walk_fields(config)), [('a', True), ('b', True), ('c', True), ('d', False)])


class TestWalkFields(unittest.TestCase):
    def test_values_lists_and_comments(self):
        config = {
            'a': {'b': '<changeme>', 'c': 3, '_note': '<changeme>'},
            'hosts': ['x', '<changeme>'],
            'runs': [{'model': '<changeme>'}, {'model': 'llama'}],
            'empty': [],
        }
        self.assertEqual(
            list(tpl._walk_fields(config)),
            [
                ('a.b', True),
                ('a.c', False),
                ('hosts', True),
                ('runs.model', True),
                ('runs.model', False),
                ('empty', False),
            ],
        )


if __name__ == '__main__':
    unittest.main()
