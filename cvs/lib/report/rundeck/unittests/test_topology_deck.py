"""Topology Run Deck profile and render integration tests."""

import json
import unittest

from jsonschema import Draft202012Validator

from cvs.lib.report.profile import load_json_profile, profile_json_path
from cvs.lib.report.rundeck.payload import build_rundeck_payload
from cvs.lib.report.rundeck.render import render_rundeck_html
from cvs.lib.topology import pairing, rails, report, settings
from cvs.lib.topology.unittests.test_rails import rail_inventory, rail_links
from cvs.lib.topology.unittests.test_pairing import inventory


class TestTopologyDeck(unittest.TestCase):
    def test_profile_and_render(self):
        profile = load_json_profile('topology_validation')
        schema = json.loads(profile_json_path('schema').read_text(encoding='utf-8'))
        Draft202012Validator(schema).validate(profile)
        self.assertEqual(profile['sources']['results'], 'topology_res_dict')
        self.assertEqual(profile['report_basename'], 'topology_run_deck')
        binds = [card.get('bind') for card in profile['cards']]
        self.assertIn('datasets.status_matrix.tables.resolved_settings', binds)
        self.assertIn('datasets.status_matrix.tables.gpu_nic_pairing', binds)
        self.assertIn('datasets.status_matrix', binds)
        inv = inventory(['a'])
        state = {
            'inventory': inv,
            'pairing': pairing.evaluate_pairing(inv),
            'reachability': {'a': True},
            'settings': settings.resolve_settings(settings.load_topology_config({}), {'NICS': ['ionic_0']}, inv),
        }
        deck = report.build_topology_deck(state, {'name': 'cluster'})
        payload = build_rundeck_payload(
            profile=profile, store={'cvs_results_dict': deck}, provenance={}, cvs_version='dev'
        )
        html = render_rundeck_html(payload)
        self.assertIn('Resolved settings', html)
        self.assertIn('GPU-NIC pairing', html)
        self.assertIn('ionic_0', html)
        self.assertIn('CVS_TOPO_NICS', html)
        self.assertIn('GPU 0', html)
        rail_inv = rail_inventory(['nodeA', 'nodeB'])
        state['inventory'] = rail_inv
        links = rail_links(['nodeA', 'nodeB'], multi=True)
        links['nodeB']['neighbors']['benic1']['sysname'] = 'leaf-0'
        links['nodeB']['neighbors']['benic1']['chassis_id'] = 'aa:bb:cc:00'
        state['rails'] = rails.evaluate_rails(rail_inv, links)
        deck = report.build_topology_deck(state, {'name': 'cluster'})
        payload = build_rundeck_payload(
            profile=profile, store={'cvs_results_dict': deck}, provenance={}, cvs_version='dev'
        )
        html = render_rundeck_html(payload)
        for label in ('Rail findings', 'GPU rail wiring', 'GPU rail by node', 'leaf-0'):
            self.assertIn(label, html)
