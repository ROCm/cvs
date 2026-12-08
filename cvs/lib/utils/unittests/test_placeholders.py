import unittest

from cvs.lib.utils import placeholders


class TestIsPlaceholder(unittest.TestCase):
    def test_every_marker_form(self):
        for value in (
            '<changeme>',
            '<CHANGEME>',
            '<changeme-models-mount>',
            '<your-changeme>',
            '<changeme>/bin',
            '/x/<changeme>:/models',
            '<auto-detect>',
            '<Auto-Detect>',
            '<detect>',
            '<ambiguous a|b>',
            '<ambiguous no-value-measured>',
            '<ambiguous>',
            '<changeme_ib.hca-1>',
        ):
            with self.subTest(value=value):
                self.assertTrue(placeholders.is_placeholder(value))

    def test_other_values(self):
        for value in (
            'changeme',
            '{user-id}',
            '<key>',
            '<detect-ambiguous>',
            '<autodetect>',
            '<detected>',
            '<ambiguousWidget>',
            '<a title="changeme">',
            'cat < changeme.txt > out.txt',
            '--opt=<changeme me>',
            '',
            None,
            3,
            ['<changeme>'],
            {'a': '<changeme>'},
        ):
            with self.subTest(value=value):
                self.assertFalse(placeholders.is_placeholder(value))


class TestFindPlaceholders(unittest.TestCase):
    def test_paths_in_document_order(self):
        config = {
            'image': '<changeme>',
            'env': {'NCCL_IB_HCA': '<auto-detect>', 'GPUS': '8'},
            'volumes': ['/home:/home', '<changeme-models-mount>:/models:ro'],
            'runs': [{'model': 'llama'}, {'model': '<detect>'}],
            'grid': [['a', '<changeme>']],
        }
        self.assertEqual(
            placeholders.find_placeholders(config),
            ['image', 'env.NCCL_IB_HCA', 'volumes[1]', 'runs[1].model', 'grid[0][1]'],
        )

    def test_a_filled_config_has_none(self):
        self.assertEqual(placeholders.find_placeholders({'a': {'b': ['x', 1, None, True]}}), [])

    def test_documentation_keys_are_skipped_with_everything_under_them(self):
        config = {
            '_comment': 'replace every <changeme>',
            'container': {'_env_comment': '<changeme>', '_examples': {'image': '<changeme>'}, 'image': 'rocm/x'},
        }
        self.assertEqual(placeholders.find_placeholders(config), [])

    def test_placeholder_in_a_key(self):
        self.assertEqual(placeholders.find_placeholders({'mounts': {'<changeme>': '/models'}}), ['mounts.<changeme>'])

    def test_key_and_its_value_are_one_offender(self):
        self.assertEqual(placeholders.find_placeholders({'<changeme>': '<changeme>'}), ['<changeme>'])

    def test_top_level_value_and_list(self):
        self.assertEqual(placeholders.find_placeholders('<changeme>'), [''])
        self.assertEqual(placeholders.find_placeholders('ready'), [])
        self.assertEqual(placeholders.find_placeholders(['ok', '<detect>']), ['[1]'])

    def test_empty_containers_and_non_string_keys(self):
        self.assertEqual(placeholders.find_placeholders({}), [])
        self.assertEqual(placeholders.find_placeholders([]), [])
        self.assertEqual(placeholders.find_placeholders({1: '<changeme>', None: 'x'}), ['1'])

    def test_masked_keys_are_each_reported(self):
        found = placeholders.find_placeholders(
            {'env': {'<detect>': 'a', '<auto-detect>': 'b'}}, format_key=lambda key: '<key>'
        )
        self.assertEqual(found, ['<key>.<key>', '<key>.<key>'])

    def test_dotted_key_and_nested_path_are_both_reported(self):
        self.assertEqual(placeholders.find_placeholders({'a.b': '<changeme>', 'a': {'b': '<detect>'}}), ['a.b', 'a.b'])

    def test_format_key_masks_key_names(self):
        found = placeholders.find_placeholders({'env': {'SECRET_NAME': '<changeme>'}}, format_key=lambda key: '<key>')
        self.assertEqual(found, ['<key>.<key>'])


class TestRejectPlaceholders(unittest.TestCase):
    def test_names_every_path_and_never_the_value(self):
        config = {'auth': {'token': 'hf_SECRET<changeme>'}, 'image': '<detect>'}
        with self.assertRaises(ValueError) as ctx:
            placeholders.reject_placeholders(config)
        message = str(ctx.exception)
        self.assertEqual(message, 'config has unfilled placeholders in: auth.token, image')
        self.assertNotIn('hf_SECRET', message)

    def test_names_what_was_checked_and_a_top_level_value(self):
        with self.assertRaisesRegex(ValueError, r'^threshold_json has unfilled placeholders in: \(top level\)$'):
            placeholders.reject_placeholders('<changeme>', what='threshold_json')

    def test_a_filled_config_passes(self):
        self.assertIsNone(placeholders.reject_placeholders({'image': 'rocm/x', '_comment': '<changeme>'}))


if __name__ == '__main__':
    unittest.main()
