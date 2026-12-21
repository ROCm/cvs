import copy
import json
import os
import unittest

from cvs.core.acceptance import labeling as lb
from cvs.core.acceptance import manifest as mf
from cvs.core.acceptance.plan import build_plan
from cvs.core.acceptance.unittests.fixtures import AcceptanceCase, base_manifest, requirement

CONFIG = {
    'threshold_json': 'c_threshold.json',
    'x': {
        'path': '<changeme>',
        'other': '<changeme>',
        'script': '/home/{user-id}/env.sh',
        'level': 1,
        'speed': '400',
        'blank': '',
        'image': 'img <changeme>',
    },
}


def canonical_manifest():
    data = base_manifest()
    data['guide']['guide_version'] = 'UNIT@1'
    data['acceptance_check_list'].append({'REQ_ID': 'R-3', 'enabled': False, '_reason': 'optional'})
    data['guide_requirements']['R-3'] = requirement('suite_a', ['test_b'])
    data['suite_inputs']['suite_a'] = {
        'config_file': 'c.json',
        'config_overrides': {'x.level': 5, 'x.path': '<changeme>', 'x.image': '<amd-pending: an image>'},
        'threshold_overrides': {},
    }
    data['bkc'] = {'rocm_version': '6.4.1', 'sbios': '<amd-pending: s>'}
    return data


class LabelingCase(AcceptanceCase):
    def setUp(self):
        super().setUp()
        self.write_json('c.json', CONFIG)
        self.write_json('other.json', CONFIG)
        self.write_json('c_threshold.json', {'CELL': {'m': {'kind': 'min', 'value': 1}}})
        with open(os.path.join(self.canonical_dir, 'unit.json'), 'w', encoding='utf-8') as handle:
            json.dump(canonical_manifest(), handle)

    def label(self, change=None, overrides=None):
        data = canonical_manifest()
        if overrides is not None:
            data['suite_inputs']['suite_a']['config_overrides'] = overrides
        if change:
            change(data)
        return lb.label_plan(build_plan(self.load(data)))


class TestLabels(LabelingCase):
    def test_copy_of_canonical(self):
        result = self.label()
        self.assertEqual(result.label, lb.AMD_ACCEPTANCE)
        self.assertTrue(all(not v for v in result.deviations.values()))
        self.assertEqual(result.describe(), 'AMD Acceptance')

    def test_answers_never_change_the_label(self):
        result = self.label(
            overrides={
                'x.level': 5,
                'x.path': '/opt/x',
                'x.script': '/shared/env.sh',
                'x.other': None,
                'x.image': 'registry/image@sha256:abc',
                'x.speed': '400',
            }
        )
        self.assertEqual(result.label, lb.AMD_ACCEPTANCE, result.deviations)

    def test_a_flat_key_on_the_same_field_matches_canonical(self):
        self.assertEqual(self.label(overrides={'level': 5, 'x.path': '/opt/x'}).label, lb.AMD_ACCEPTANCE)

    def test_changing_or_dropping_a_canonical_value(self):
        changed = self.label(overrides={'x.level': 6})
        self.assertEqual(changed.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertEqual(
            changed.deviations['bar_changing_overrides'],
            [{'suite': 'suite_a', 'key': 'x.level', 'canonical': 5, 'supplied': 6, 'shipped': 1}],
        )
        dropped = self.label(overrides={})
        self.assertEqual(dropped.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertEqual(dropped.deviations['bar_changing_overrides'][0]['supplied'], None)

    def test_replacing_a_concrete_shipped_value(self):
        for key, value in (('x.speed', '200'), ('x.blank', 'set'), ('x.speed', None)):
            result = self.label(overrides={'x.level': 5, key: value})
            self.assertEqual(result.label, lb.CUSTOMER_ACCEPTANCE, (key, value))
            self.assertEqual(result.deviations['bar_changing_overrides'][0]['key'], key)

    def test_disabled_requirement_is_modified_with_its_reason(self):
        def disable(data):
            data['acceptance_check_list'][0]['enabled'] = False
            data['acceptance_check_list'][0]['_reason'] = 'no such hardware'

        result = self.label(disable)
        self.assertEqual(result.label, lb.MODIFIED_ACCEPTANCE)
        self.assertEqual(result.deviations['disabled_requirements'], [{'REQ_ID': 'R-1', 'reason': 'no such hardware'}])
        self.assertEqual(result.describe(), 'Modified Acceptance (1 disabled requirements)')

    def test_removed_requirement_is_disabled(self):
        def remove(data):
            del data['acceptance_check_list'][0]
            del data['guide_requirements']['R-1']
            data['acceptance_check_list'][1]['enabled'] = True

        result = self.label(remove)
        self.assertEqual(
            result.deviations['disabled_requirements'], [{'REQ_ID': 'R-1', 'reason': 'removed from the manifest'}]
        )

    def test_additional_requirement_is_listed_but_keeps_the_label(self):
        def enable(data):
            data['acceptance_check_list'][2]['enabled'] = True

        result = self.label(enable)
        self.assertEqual(result.label, lb.AMD_ACCEPTANCE)
        self.assertEqual(result.deviations['additional_requirements'], [{'REQ_ID': 'R-3', 'title': 'suite_a test_b'}])

    def test_changed_mapping(self):
        def narrow(data):
            data['guide_requirements']['R-1']['tests'] = ['test_other']

        result = self.label(narrow)
        self.assertEqual(result.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertEqual(
            result.deviations['changed_mappings'],
            [{'REQ_ID': 'R-1', 'field': 'tests', 'canonical': ['test_a'], 'supplied': ['test_other']}],
        )

    def test_changing_a_kind_changes_the_bar(self):
        def optional(data):
            data['guide_requirements']['R-1']['kind'] = 'Optional'

        result = self.label(optional)
        self.assertEqual(result.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertEqual(result.deviations['changed_mappings'][0]['field'], 'kind')

    def test_a_dotted_key_wins_over_a_flat_key_as_in_generation(self):
        self.assertEqual(self.label(overrides={'level': 6, 'x.level': 5}).label, lb.AMD_ACCEPTANCE)
        self.assertEqual(self.label(overrides={'level': 5, 'x.level': 6}).label, lb.CUSTOMER_ACCEPTANCE)

    def test_an_added_suite_on_a_shared_config_is_compared(self):
        def add(data):
            data['acceptance_check_list'].append({'REQ_ID': 'R-4', 'enabled': True})
            data['guide_requirements']['R-4'] = requirement('suite_b', ['test_b'])
            data['suite_inputs']['suite_b'] = {'config_file': 'c.json', 'config_overrides': {'x.speed': '200'}}

        result = self.label(add)
        self.assertEqual(result.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertEqual(result.deviations['bar_changing_overrides'][0]['suite'], 'suite_a, suite_b')

    def test_an_added_suite_on_its_own_config_is_not_compared(self):
        def add(data):
            data['acceptance_check_list'].append({'REQ_ID': 'R-4', 'enabled': True})
            data['guide_requirements']['R-4'] = requirement('suite_b', ['test_b'])
            data['suite_inputs']['suite_b'] = {'config_file': 'other.json', 'config_overrides': {'x.speed': '200'}}

        result = self.label(add)
        self.assertEqual(result.label, lb.AMD_ACCEPTANCE)
        self.assertEqual(result.deviations['additional_requirements'][0]['REQ_ID'], 'R-4')

    def test_a_requirement_with_its_own_config_is_compared_on_that_config(self):
        def own(data):
            data['guide_requirements']['R-1']['config_file'] = 'other.json'

        result = self.label(own)
        self.assertEqual(result.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertEqual(result.deviations['changed_mappings'][0]['field'], 'config_file')

    def test_test_order_is_not_a_change(self):
        def reorder(data):
            data['guide_requirements']['R-1']['tests'] = ['test_a']

        self.assertEqual(self.label(reorder).label, lb.AMD_ACCEPTANCE)

    def test_swapped_config(self):
        def swap(data):
            data['suite_inputs']['suite_a']['config_file'] = 'other.json'

        result = self.label(swap)
        self.assertEqual(result.label, lb.MODIFIED_ACCEPTANCE)
        self.assertEqual(
            result.deviations['swapped_configs'],
            [{'suite': 'suite_a', 'canonical': 'c.json', 'supplied': 'other.json'}],
        )

    def test_threshold_override(self):
        def lower(data):
            data['suite_inputs']['suite_a']['threshold_overrides'] = {'CELL': {'m': {'kind': 'min', 'value': 0.5}}}

        result = self.label(lower)
        self.assertEqual(result.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertEqual(result.deviations['threshold_overrides'][0]['metric'], 'm')

    def test_thresholds_merge_by_metric_and_null_is_a_value(self):
        def two_suites(data, second):
            data['acceptance_check_list'].append({'REQ_ID': 'R-4', 'enabled': True})
            data['guide_requirements']['R-4'] = requirement('suite_b', ['test_b'])
            data['suite_inputs']['suite_a']['threshold_overrides'] = {'CELL': {'m': {'kind': 'min', 'value': 0.5}}}
            data['suite_inputs']['suite_b'] = {'config_file': 'c.json', 'threshold_overrides': second}

        hidden = self.label(lambda data: two_suites(data, {'CELL': {}}))
        self.assertEqual(hidden.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertEqual(hidden.deviations['threshold_overrides'][0]['supplied'], {'kind': 'min', 'value': 0.5})

        def null_metric(data):
            data['suite_inputs']['suite_a']['threshold_overrides'] = {'CELL': {'m': None}}

        self.assertEqual(self.label(null_metric).deviations['threshold_overrides'][0]['metric'], 'm')

    def test_a_supplied_pending_value_is_not_a_change(self):
        self.assertEqual(
            self.label(overrides={'x.level': 5, 'x.speed': '<amd-pending: later>'}).label, lb.AMD_ACCEPTANCE
        )

    def test_pending_thresholds_set_no_bar(self):
        canonical = canonical_manifest()
        canonical['suite_inputs']['suite_a']['threshold_overrides'] = {
            'CELL': {'m': '<amd-pending: bar>', 'n': {'kind': 'min', 'value': '<amd-pending: n>'}}
        }
        self.write_json(os.path.join(self.canonical_dir, 'unit.json'), canonical)

        def supply(thresholds):
            return lambda data: data['suite_inputs']['suite_a'].update(threshold_overrides=thresholds)

        for kept in (canonical['suite_inputs']['suite_a']['threshold_overrides'], {}, {'CELL': {'m': '<amd-pending>'}}):
            with self.subTest(supplied=kept):
                self.assertEqual(self.label(supply(kept)).label, lb.AMD_ACCEPTANCE)
        answered = self.label(supply({'CELL': {'m': {'kind': 'min', 'value': 2}}}))
        self.assertEqual(answered.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertEqual(answered.deviations['threshold_overrides'][0]['canonical'], None)

    def test_a_dotted_key_still_wins_when_another_key_matches_nothing(self):
        config = {'x': {k: v for k, v in CONFIG['x'].items() if k != 'image'}}
        for overrides in ({'level': 6, 'x.level': 5, 'x.image': 'i'}, {'x.image': 'i', 'x.level': 5, 'level': 6}):
            with self.subTest(order=list(overrides)):
                fields = lb._fields(config, overrides)
                self.assertEqual(fields[('x', 'level')], ('x.level', 5))
                self.assertEqual(fields[('x.image',)], ('x.image', 'i'))

    def test_an_unmatched_canonical_key_does_not_spoil_the_others(self):
        def swap(data):
            data['suite_inputs']['suite_a']['config_file'] = 'other.json'

        self.write_json(
            'other.json',
            {'threshold_json': 'c_threshold.json', 'x': {k: v for k, v in CONFIG['x'].items() if k != 'image'}},
        )
        result = self.label(swap, overrides={'x.level': 5, 'x.path': '/opt/x'})
        self.assertEqual(result.label, lb.MODIFIED_ACCEPTANCE)
        self.assertEqual(result.deviations['bar_changing_overrides'], [])
        self.assertEqual(len(result.deviations['swapped_configs']), 1)

    def test_bkc_change(self):
        def change(data):
            data['bkc']['rocm_version'] = '6.3.0'

        result = self.label(change)
        self.assertEqual(result.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertEqual(
            result.deviations['bkc_changes'], [{'field': 'rocm_version', 'canonical': '6.4.1', 'supplied': '6.3.0'}]
        )

    def test_customer_takes_precedence_and_both_are_listed(self):
        def both(data):
            data['acceptance_check_list'][0]['enabled'] = False
            data['bkc']['rocm_version'] = '6.3.0'

        result = self.label(both)
        self.assertEqual(result.label, lb.CUSTOMER_ACCEPTANCE)
        self.assertTrue(result.deviations['disabled_requirements'])
        self.assertTrue(result.deviations['bkc_changes'])

    def test_custom_manifest_has_no_baseline(self):
        result = lb.label_plan(build_plan(self.load(base_manifest())))
        self.assertEqual((result.label, result.deviations), (lb.CUSTOMER_ACCEPTANCE, {'no_canonical_baseline': True}))


class TestClassify(unittest.TestCase):
    def test_rows(self):
        missing = lb._MISSING
        self.assertFalse(lb.classify_override('<changeme>', 'site', '<changeme>'))
        self.assertFalse(lb.classify_override(5, 5, 1))
        self.assertTrue(lb.classify_override(5, 6, 1))
        self.assertTrue(lb.classify_override(5, missing, 1))
        self.assertFalse(lb.classify_override('<amd-pending: x>', 'site', 'img <changeme>'))
        self.assertFalse(lb.classify_override(missing, 'site', '<changeme>'))
        self.assertFalse(lb.classify_override(missing, 'site', '/home/{user-id}/x'))
        self.assertFalse(lb.classify_override(missing, '400', '400'))
        self.assertTrue(lb.classify_override(missing, '200', '400'))
        self.assertTrue(lb.classify_override(missing, 'x', ''))
        self.assertFalse(lb.classify_override(missing, None, '<changeme>'))
        self.assertTrue(lb.classify_override(missing, None, '400'))
        self.assertFalse(lb.classify_override(missing, missing, '400'))
        self.assertTrue(lb.classify_override(missing, 'x', missing))


class TestShippedManifest(AcceptanceCase):
    def test_mi325x_copy_with_its_answers_is_amd_acceptance(self):
        shipped = os.path.join(mf.shipped_manifest_dir(), 'mi325x_acceptance_manifest_v1.json')
        with open(shipped, encoding='utf-8') as handle:
            data = json.load(handle)
        site = copy.deepcopy(data)
        inputs = site['suite_inputs']
        inputs['host_configs_cvs']['config_overrides'].update(
            {
                'host.pci_realloc': 'off',
                'host.backend_nic_count': '8',
                'host.nic_link_interfaces': ['eth0', 'eth1'],
            }
        )
        inputs['preflight_checks']['config_overrides'].update(
            {
                'preflight.node_check.expected_rocm_version': '6.4.1',
                'preflight.connectivity_check.rdma.gid_index': '3',
                'preflight.connectivity_check.rdma.expected_nic_count': '8',
            }
        )
        inputs['jaxmaxtext_single']['config_overrides'] = {
            'container.image': 'rocm/jax-training@sha256:abc',
            'threshold_json': 'mi300x_jaxmaxtext_llama-3.1-70b_single_threshold.json',
        }
        inputs['jaxmaxtext_distributed']['config_overrides']['container.image'] = 'rocm/jax-training@sha256:abc'
        site['global_config_overrides']['NCCL_IB_HCA'] = 'rdma0,rdma1'
        path = self.write_json('site.json', site)
        result = lb.label_plan(build_plan(mf.load_manifest(path)))
        self.assertEqual(result.label, lb.AMD_ACCEPTANCE, result.deviations)
        unchanged = lb.label_plan(build_plan(mf.load_manifest(shipped)))
        self.assertEqual(unchanged.label, lb.AMD_ACCEPTANCE, unchanged.deviations)


if __name__ == '__main__':
    unittest.main()
