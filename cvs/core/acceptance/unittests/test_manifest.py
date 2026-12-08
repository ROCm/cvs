import copy
import hashlib
import json
import os
import tempfile
import unittest

import cvs
from cvs.core.acceptance import manifest as mf

SUITES = {'suite_a', 'suite_b'}


def base_manifest():
    return {
        'schema_version': 2,
        'guide': {'title': 'Unit guide', 'guide_version': 'custom:unit'},
        'acceptance_check_list': [
            {'REQ_ID': 'R-1', 'enabled': True},
            {'REQ_ID': 'R-2', 'enabled': False, '_reason': 'needs a new test'},
        ],
        'guide_requirements': {
            'R-1': {
                'category': 'Health',
                'title': 'One',
                'kind': 'Required',
                'pass_criterion': 'passes',
                'test_suite_name': 'suite_a',
                'tests': ['test_a'],
                '_notes': 'kept in the block',
            },
            'R-2': {
                'category': 'Health',
                'title': 'Two',
                'kind': 'Required',
                'pass_criterion': 'passes',
                'test_suite_name': 'suite_not_written_yet',
                'tests': [],
            },
        },
        'suite_inputs': {
            'suite_a': {'config_file': 'a_config.json', 'config_overrides': {}, 'threshold_overrides': {}},
        },
    }


class ManifestCase(unittest.TestCase):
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

    def load(self, data, name='manifest.json'):
        return mf.load_manifest(self.write_json(name, data), canonical_dir=self.canonical_dir, suites=SUITES)

    def problems(self, data):
        with self.assertRaises(mf.ManifestError) as ctx:
            self.load(data)
        return '\n'.join(ctx.exception.problems)


class TestLoadValid(ManifestCase):
    def test_custom_manifest_loads_without_canonical(self):
        manifest = self.load(base_manifest())
        self.assertTrue(manifest.is_custom)
        self.assertIsNone(manifest.canonical)
        self.assertEqual([r.req_id for r in manifest.requirements], ['R-1', 'R-2'])
        self.assertEqual([r.req_id for r in manifest.enabled_requirements], ['R-1'])
        self.assertEqual(manifest.requirements[1].reason, 'needs a new test')
        self.assertEqual(manifest.requirements[0].block['_notes'], 'kept in the block')
        self.assertEqual(manifest.config_gen_dir, mf.DEFAULT_CONFIG_GEN_DIR)

    def test_hash_and_raw_are_the_bytes_read(self):
        path = self.write_json('manifest.json', base_manifest())
        manifest = mf.load_manifest(path, canonical_dir=self.canonical_dir, suites=SUITES)
        with open(path, 'rb') as handle:
            raw = handle.read()
        self.assertEqual(manifest.raw, raw)
        self.assertEqual(manifest.sha256, hashlib.sha256(raw).hexdigest())

    def test_canonical_found_by_guide_version_not_file_name(self):
        data = base_manifest()
        data['guide']['guide_version'] = 'UNIT@1'
        with open(os.path.join(self.canonical_dir, 'any_name.json'), 'w', encoding='utf-8') as handle:
            json.dump(data, handle)
        manifest = self.load(data, name='my_copy.json')
        self.assertFalse(manifest.is_custom)
        self.assertEqual(os.path.basename(manifest.canonical.path), 'any_name.json')

    def test_requirement_missing_from_check_list_is_disabled(self):
        data = base_manifest()
        data['acceptance_check_list'].pop()
        manifest = self.load(data)
        self.assertEqual(manifest.requirements[-1].req_id, 'R-2')
        self.assertFalse(manifest.requirements[-1].enabled)
        self.assertEqual(manifest.requirements[-1].reason, 'not in acceptance_check_list')

    def test_disabled_requirement_may_name_a_suite_not_written_yet(self):
        self.assertEqual(len(self.load(base_manifest()).requirements), 2)

    def test_comment_keys_are_ignored(self):
        data = base_manifest()
        data['_comment'] = 'top'
        data['guide']['_comment'] = 'guide'
        data['suite_inputs']['_comment'] = 'inputs'
        data['bkc'] = {'_comment': 'x', 'rocm_version': '6.4'}
        manifest = self.load(data)
        self.assertEqual(manifest.bkc, {'rocm_version': '6.4'})
        self.assertEqual(list(manifest.suite_inputs), ['suite_a'])

    def test_counts_toward_gate_by_kind(self):
        data = base_manifest()
        for kind in ('Record', 'Optional', 'Conditional'):
            data['guide_requirements']['R-1']['kind'] = kind
            manifest = self.load(data)
            self.assertEqual(manifest.requirements[0].counts_toward_gate, kind == 'Conditional')
        self.assertFalse(manifest.requirements[1].counts_toward_gate)

    def test_whole_suite(self):
        data = base_manifest()
        data['guide_requirements']['R-1']['tests'] = ['*']
        self.assertTrue(self.load(data).requirements[0].whole_suite)


class TestRejections(ManifestCase):
    def test_not_json(self):
        path = os.path.join(self.dir, 'bad.json')
        with open(path, 'w', encoding='utf-8') as handle:
            handle.write('{not json')
        with self.assertRaises(mf.ManifestError) as ctx:
            mf.load_manifest(path, canonical_dir=self.canonical_dir, suites=SUITES)
        self.assertIn('not valid JSON', str(ctx.exception))

    def test_missing_file(self):
        with self.assertRaises(mf.ManifestError) as ctx:
            mf.load_manifest(os.path.join(self.dir, 'absent.json'), suites=SUITES)
        self.assertIn('cannot read it', str(ctx.exception))

    def test_not_an_object(self):
        self.assertIn('JSON object', self.problems([]))

    def test_schema_version(self):
        data = base_manifest()
        data['schema_version'] = 1
        self.assertIn('schema_version 1 is not supported', self.problems(data))

    def test_unknown_and_missing_top_keys(self):
        data = base_manifest()
        data['suite_input'] = {}
        del data['guide_requirements']
        text = self.problems(data)
        self.assertIn("unknown key 'suite_input'", text)
        self.assertIn("missing 'guide_requirements'", text)

    def test_guide_version_required(self):
        data = base_manifest()
        data['guide']['guide_version'] = ''
        self.assertIn('guide.guide_version', self.problems(data))

    def test_config_gen_dir_must_stay_inside_the_attempt(self):
        for value in ('/abs', '../out', 'a/../../b'):
            data = base_manifest()
            data['config_gen_dir'] = value
            self.assertIn('config_gen_dir', self.problems(data))

    def test_duplicate_and_unknown_req_ids(self):
        data = base_manifest()
        data['acceptance_check_list'].append({'REQ_ID': 'R-1', 'enabled': True})
        data['acceptance_check_list'].append({'REQ_ID': 'R-9', 'enabled': True})
        text = self.problems(data)
        self.assertIn('R-1 is listed twice', text)
        self.assertIn('R-9 has no guide_requirements entry', text)

    def test_enabled_must_be_boolean(self):
        data = base_manifest()
        data['acceptance_check_list'][0]['enabled'] = 'yes'
        self.assertIn('enabled must be true or false', self.problems(data))

    def test_requirement_fields(self):
        data = base_manifest()
        req = data['guide_requirements']['R-1']
        req['kind'] = 'Mandatory'
        req['owner'] = 'someone'
        text = self.problems(data)
        self.assertIn("kind 'Mandatory'", text)
        self.assertIn("unknown key 'owner'", text)

    def test_missing_requirement_field(self):
        data = base_manifest()
        del data['guide_requirements']['R-1']['pass_criterion']
        self.assertIn("missing 'pass_criterion'", self.problems(data))

    def test_whole_suite_must_stand_alone(self):
        data = base_manifest()
        data['guide_requirements']['R-1']['tests'] = ['*', 'test_a']
        self.assertIn('must be the only entry', self.problems(data))

    def test_tests_must_be_names(self):
        data = base_manifest()
        data['guide_requirements']['R-1']['tests'] = 'test_a'
        self.assertIn('tests must be a list', self.problems(data))

    def test_enabled_requirement_checks(self):
        cases = {
            'unknown to cvs list': {'test_suite_name': 'suite_z'},
            'names no tests': {'tests': []},
            'names no test_suite_name': {'test_suite_name': None},
            'test_suites': {'test_suites': [{'test_suite_name': 'suite_a', 'tests': ['test_a']}]},
            'is not supported yet': {'config_file': 'other.json'},
            'has no suite_inputs entry': {'test_suite_name': 'suite_b'},
        }
        for expected, change in cases.items():
            data = base_manifest()
            data['guide_requirements']['R-1'].update(change)
            self.assertIn(expected, self.problems(data), expected)

    def test_requirement_config_file_equal_to_the_suites_is_fine(self):
        data = base_manifest()
        data['guide_requirements']['R-1']['config_file'] = 'a_config.json'
        self.assertEqual(len(self.load(data).enabled_requirements), 1)

    def test_unknown_guide_version(self):
        data = base_manifest()
        data['guide']['guide_version'] = 'AMD-XYZ@1'
        self.assertIn("matches no shipped canonical manifest", self.problems(data))

    def test_every_problem_reported_at_once(self):
        data = base_manifest()
        data['guide_requirements']['R-1']['kind'] = 'Bogus'
        data['acceptance_check_list'].append({'REQ_ID': 'R-7', 'enabled': True})
        with self.assertRaises(mf.ManifestError) as ctx:
            self.load(data)
        self.assertEqual(len(ctx.exception.problems), 2)
        self.assertIn('manifest.json is not valid', str(ctx.exception))

    def test_suite_inputs_shape(self):
        data = base_manifest()
        data['suite_inputs']['suite_a']['config_override'] = {}
        data['suite_inputs']['suite_a']['config_overrides'] = []
        text = self.problems(data)
        self.assertIn("unknown key 'config_override'", text)
        self.assertIn('config_overrides: must be an object', text)


class TestCheckSuiteInputs(ManifestCase):
    def check(self, data, names=('suite_a',)):
        manifest = self.load(data)
        with self.assertRaises(mf.ManifestError) as ctx:
            manifest.check_suite_inputs(names)
        return '\n'.join(ctx.exception.problems)

    def test_valid_overrides_pass(self):
        data = base_manifest()
        data['suite_inputs']['suite_a']['config_overrides'] = {'a.path': '/opt/x', 'level': 3}
        self.load(data).check_suite_inputs(['suite_a'])

    def test_missing_entry_or_config_file(self):
        self.assertIn('suite_inputs.suite_b: needs a config_file', self.check(base_manifest(), ['suite_b']))

    def test_unreadable_and_bad_config(self):
        data = base_manifest()
        data['suite_inputs']['suite_a']['config_file'] = 'absent.json'
        self.assertIn('cannot read', self.check(data))
        with open(os.path.join(self.dir, 'broken.json'), 'w', encoding='utf-8') as handle:
            handle.write('{')
        data['suite_inputs']['suite_a']['config_file'] = 'broken.json'
        self.assertIn('is not valid JSON', self.check(data))
        self.write_json('list.json', [1])
        data['suite_inputs']['suite_a']['config_file'] = 'list.json'
        self.assertIn('does not hold a JSON object', self.check(data))

    def test_override_key_that_matches_nothing(self):
        data = base_manifest()
        data['suite_inputs']['suite_a']['config_overrides'] = {'a.missing': 1}
        self.assertIn("'a.missing' matches no field", self.check(data))

    def test_threshold_overrides_need_a_threshold_file(self):
        data = base_manifest()
        data['suite_inputs']['suite_a']['threshold_overrides'] = {'cell': {'metric': {'value': 1}}}
        self.assertIn('names no threshold file', self.check(data))

    def test_threshold_file_set_by_an_override_counts(self):
        self.write_json('a_config.json', {'threshold_json': '<changeme>', 'a': {'level': 1}})
        data = base_manifest()
        data['suite_inputs']['suite_a']['config_overrides'] = {'threshold_json': 'mine_threshold.json'}
        data['suite_inputs']['suite_a']['threshold_overrides'] = {'cell': {'metric': {'value': 1}}}
        self.load(data).check_suite_inputs(['suite_a'])

    def test_shared_config_conflict_names_both_suites(self):
        data = base_manifest()
        data['suite_inputs']['suite_b'] = {'config_file': 'a_config.json', 'config_overrides': {'a.level': 5}}
        data['suite_inputs']['suite_a']['config_overrides'] = {'a.level': 4}
        text = self.check(data, ['suite_a', 'suite_b'])
        self.assertIn('suite_a and suite_b share a_config.json but set a.level to 4 and 5', text)

    def test_shared_config_same_value_is_fine(self):
        data = base_manifest()
        data['suite_inputs']['suite_b'] = {'config_file': 'a_config.json', 'config_overrides': {'a.level': 4}}
        data['suite_inputs']['suite_a']['config_overrides'] = {'level': 4}
        self.load(data).check_suite_inputs(['suite_a', 'suite_b'])


class TestHelpers(unittest.TestCase):
    def test_is_pending(self):
        self.assertTrue(mf.is_pending('<amd-pending: BKC ROCm version>'))
        self.assertTrue(mf.is_pending(' <amd-pending> '))
        self.assertFalse(mf.is_pending('<changeme>'))
        self.assertFalse(mf.is_pending('6.4 <amd-pending: x>'))
        self.assertFalse(mf.is_pending(None))
        self.assertFalse(mf.is_pending(['<amd-pending: x>']))

    def test_strip_comments(self):
        self.assertEqual(mf.strip_comments({'_a': 1, 'b': [{'_c': 2, 'd': 3}]}), {'b': [{'d': 3}]})

    def test_resolve_config_file(self):
        package_parent = os.path.dirname(os.path.dirname(os.path.abspath(cvs.__file__)))
        self.assertEqual(mf.resolve_config_file('/x/y.json', '/m'), '/x/y.json')
        self.assertEqual(
            mf.resolve_config_file('cvs/input/config_file/platform/host_config.json', '/m'),
            os.path.join(package_parent, 'cvs/input/config_file/platform/host_config.json'),
        )
        self.assertEqual(mf.resolve_config_file('mine.json', '/m'), '/m/mine.json')


class TestShippedManifests(unittest.TestCase):
    def test_every_shipped_manifest_loads_with_a_unique_guide_version(self):
        folder = mf.shipped_manifest_dir()
        versions = []
        names = sorted(n for n in os.listdir(folder) if n.endswith('.json'))
        self.assertIn('mi325x_acceptance_manifest_v1.json', names)
        for name in names:
            manifest = mf.load_manifest(os.path.join(folder, name))
            self.assertEqual(os.path.realpath(manifest.canonical.path), os.path.realpath(manifest.path))
            versions.append(manifest.guide_version)
            used = {req.suite for req in manifest.enabled_requirements}
            manifest.check_suite_inputs(sorted(used))
            ids = [entry['REQ_ID'] for entry in manifest.data['acceptance_check_list']]
            self.assertEqual(sorted(ids), sorted(k for k in manifest.data['guide_requirements']))
        self.assertEqual(len(versions), len(set(versions)))

    def test_mi325x_counts(self):
        manifest = mf.load_manifest(os.path.join(mf.shipped_manifest_dir(), 'mi325x_acceptance_manifest_v1.json'))
        self.assertEqual(len(manifest.requirements), 41)
        self.assertEqual(len(manifest.enabled_requirements), 26)
        self.assertTrue(all(req.reason for req in manifest.requirements if not req.enabled))

    def test_copy_keeps_its_canonical(self):
        shipped = os.path.join(mf.shipped_manifest_dir(), 'mi325x_acceptance_manifest_v1.json')
        with open(shipped, encoding='utf-8') as handle:
            data = json.load(handle)
        copied = copy.deepcopy(data)
        copied['acceptance_check_list'][0]['enabled'] = False
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'site.json')
            with open(path, 'w', encoding='utf-8') as handle:
                json.dump(copied, handle)
            manifest = mf.load_manifest(path)
        self.assertEqual(os.path.realpath(manifest.canonical.path), os.path.realpath(shipped))
        self.assertEqual(len(manifest.enabled_requirements), 25)


if __name__ == '__main__':
    unittest.main()
