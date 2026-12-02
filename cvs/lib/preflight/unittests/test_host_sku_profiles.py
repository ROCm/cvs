'''Unit tests for SKU profile resolution shared by the inventory check and the drift groups.'''

import unittest

from cvs.lib.preflight.host_sku_profiles import (
    UNMATCHED_GROUP,
    group_resolver_from_config,
    make_group_resolver,
    resolve_profile,
)

PROFILES = [
    {'name': 'gpu-a', 'nodes': ['gpu-a-03'], 'dmi_product_name': ''},
    {'name': 'gpu-b', 'nodes': [], 'dmi_product_name': 'Helios 4x'},
    {'name': 'storage', 'nodes': ['stor-02'], 'dmi_product_name': None},
]


class TestResolveProfile(unittest.TestCase):
    def test_nodes_list_wins_over_product_name(self):
        profile = resolve_profile('gpu-a-03', 'Helios 4x', PROFILES, 'storage')
        self.assertEqual(profile['name'], 'gpu-a')

    def test_product_name_matches_case_insensitively(self):
        profile = resolve_profile('gpu-b-11', 'helios 4X', PROFILES, None)
        self.assertEqual(profile['name'], 'gpu-b')

    def test_default_profile_is_the_last_resort(self):
        profile = resolve_profile('other', 'Unknown', PROFILES, 'gpu-a')
        self.assertEqual(profile['name'], 'gpu-a')

    def test_no_match_without_default_is_none(self):
        self.assertIsNone(resolve_profile('other', 'Unknown', PROFILES, None))

    def test_empty_default_profile_does_not_match(self):
        self.assertIsNone(resolve_profile('other', 'Unknown', PROFILES, ''))

    def test_empty_product_name_never_matches_an_empty_dmi_field(self):
        self.assertIsNone(resolve_profile('other', '', PROFILES, None))


class TestGroupResolver(unittest.TestCase):
    def test_no_profiles_is_one_group(self):
        group_of = make_group_resolver([], None)
        self.assertIsNone(group_of('n1', 'anything'))

    def test_group_is_the_profile_name(self):
        group_of = make_group_resolver(PROFILES, 'gpu-a')
        self.assertEqual(group_of('stor-02', ''), 'storage')
        self.assertEqual(group_of('x', 'nothing'), 'gpu-a')

    def test_unmatched_nodes_share_a_group(self):
        group_of = make_group_resolver(PROFILES, None)
        self.assertEqual(group_of('x', 'nothing'), UNMATCHED_GROUP)

    def test_resolver_reads_the_inventory_section_even_when_disabled(self):
        config = {
            'host_readiness': {
                'inventory': {'enabled': False, 'sku_profiles': [{'name': 'gpu-a', 'nodes': ['n1']}]},
            }
        }
        group_of = group_resolver_from_config(config)
        self.assertEqual(group_of('n1', ''), 'gpu-a')

    def test_resolver_without_inventory_section_is_one_group(self):
        self.assertIsNone(group_resolver_from_config({})('n1', ''))
        self.assertIsNone(group_resolver_from_config({'host_readiness': {}})('n1', ''))

    def test_malformed_inventory_section_falls_back_to_one_group(self):
        config = {'host_readiness': {'inventory': {'sku_profiles': [{'nodes': ['n1']}]}}}
        self.assertIsNone(group_resolver_from_config(config)('n1', ''))


if __name__ == '__main__':
    unittest.main()
