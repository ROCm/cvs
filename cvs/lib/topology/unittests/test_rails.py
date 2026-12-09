"""Synthetic LLDP rail validation tests."""

import unittest
from unittest.mock import MagicMock

from cvs.lib.topology import rails
from cvs.lib.topology.unittests.fixtures import (
    SINGLE_SWITCH_CHASSIS,
    SINGLE_SWITCH_NAME,
    link_probe_output,
    lldp_interface,
    lldp_json,
)
from cvs.lib.topology.unittests.test_pairing import inventory


def rail_inventory(nodes):
    """Return DPX inventory with four backend netdevs per node."""
    data = inventory(nodes)
    for record in data['nodes'].values():
        record['backend_nics'] = [f'ionic_{index}' for index in range(4)]
        record['nic_net'] = {f'ionic_{index}': {'netdev': f'benic{index}', 'ipv4': ''} for index in range(4)}
    return data


def rail_links(nodes, multi=False):
    """Return observed links for single-switch or four-switch DPX nodes."""
    result = {}
    for node in nodes:
        entries, addresses = [], []
        for index in range(4):
            name = f'leaf-{index}' if multi else SINGLE_SWITCH_NAME
            chassis = f'aa:bb:cc:{index:02x}' if multi else SINGLE_SWITCH_CHASSIS
            entries.append(lldp_interface(f'benic{index}', name, chassis, f'{node}-Eth{index}'))
            subnet = index + 1 if node == 'nodeA' or index == 0 or multi else index + 11
            addresses.append(f'benic{index} UP 10.{subnet}.0.{1 if node == "nodeA" else 2}/24')
        result[node] = rails.parse_link_probe_output(link_probe_output(lldp_json(entries), '\n'.join(addresses)))
    return result


class TestRailProbe(unittest.TestCase):
    def test_parse_probe_variants(self):
        output = link_probe_output(lldp_json([lldp_interface('benic0', 'leaf', 'aa', '1')]), 'benic0 UP 10.1.2.3/24')
        parsed = rails.parse_link_probe_output(output)
        self.assertEqual(parsed['neighbors']['benic0']['port_id'], '1')
        self.assertEqual(parsed['ip_brief']['benic0'], ['10.1.2.3/24'])
        missing = rails.parse_link_probe_output(link_probe_output('CVS_LLDPCLI_MISSING', 'benic0 UP 10.1.2.3/24'))
        self.assertFalse(missing['lldpcli'])
        self.assertIn('benic0', missing['ip_brief'])
        self.assertFalse(rails.parse_link_probe_output(rails.UNREACHABLE)['reachable'])
        self.assertIn(
            'printed no neighbour JSON', rails.parse_link_probe_output(link_probe_output('bad json', ''))['error']
        )
        self.assertIn('printed no output', rails.parse_link_probe_output('')['error'])

    def test_collect_on_host(self):
        orch = MagicMock()
        orch.sudo_prefix.return_value = 'sudo -n '
        orch.exec_on_host.return_value = {'nodeA': link_probe_output(lldp_json([]), 'benic0 UP 10.1.2.3/24')}
        result = rails.collect_links(orch)
        self.assertIn('benic0', result['nodeA']['ip_brief'])
        call = orch.exec_on_host.call_args
        self.assertIn('sudo -n ', call.args[0])
        self.assertIn('ip', call.args[0])
        self.assertFalse(call.kwargs['print_console'])
        orch.exec.assert_not_called()


class TestRails(unittest.TestCase):
    def test_single_switch_advisories(self):
        nodes = ['nodeA', 'nodeB']
        result = rails.evaluate_rails(rail_inventory(nodes), rail_links(nodes))
        self.assertEqual(result['mode'], 'single_switch')
        self.assertEqual([result['nodes'][node]['status'] for node in nodes], ['pass', 'pass'])
        for node in nodes:
            findings = result['nodes'][node]['findings']
            self.assertEqual({finding['check'] for finding in findings}, {'gpu_subnet_advisory'})
            self.assertEqual({finding['gpu'] for finding in findings}, set(range(2, 8)))
            self.assertTrue(all(finding['severity'] == rails.ADVISORY for finding in findings))
        self.assertEqual(result['rails'][0]['chassis_id'], SINGLE_SWITCH_CHASSIS)

    def test_multiswitch_majority_and_tie(self):
        nodes = ['nodeA', 'nodeB', 'nodeC']
        links = rail_links(nodes, multi=True)
        links['nodeC']['neighbors']['benic1']['sysname'] = 'leaf-0'
        links['nodeC']['neighbors']['benic1']['chassis_id'] = 'aa:bb:cc:00'
        result = rails.evaluate_rails(rail_inventory(nodes), links)
        self.assertEqual(result['mode'], 'multi_switch')
        self.assertEqual(result['nodes']['nodeC']['status'], 'fail')
        self.assertTrue(
            any(
                'Node nodeC: GPU 2' in item['message'] and item['severity'] == rails.FAIL
                for item in result['nodes']['nodeC']['findings']
            )
        )
        self.assertEqual(result['nodes']['nodeA']['status'], 'pass')
        self.assertEqual(result['nodes']['nodeB']['status'], 'pass')
        tied = rails.evaluate_rails(
            rail_inventory(['nodeA', 'nodeC']), {'nodeA': links['nodeA'], 'nodeC': links['nodeC']}
        )
        self.assertTrue(
            all(
                any('no majority' in item['message'] for item in tied['nodes'][node]['findings'])
                for node in ('nodeA', 'nodeC')
            )
        )

    def test_missing_neighbor_duplicate_port_and_shared_rail(self):
        nodes = ['nodeA', 'nodeB']
        links = rail_links(nodes, multi=True)
        del links['nodeA']['neighbors']['benic3']
        result = rails.evaluate_rails(rail_inventory(nodes), links)
        self.assertIn(
            'Node nodeA: NIC ionic_3 (netdev benic3) has no LLDP neighbour',
            result['nodes']['nodeA']['findings'][0]['message'],
        )
        self.assertEqual(result['nodes']['nodeB']['status'], 'pass')
        links = rail_links(nodes, multi=True)
        links['nodeB']['neighbors']['benic0']['port_id'] = links['nodeA']['neighbors']['benic0']['port_id']
        duplicate = rails.evaluate_rails(rail_inventory(nodes), links)
        for node in nodes:
            self.assertTrue(any(item['check'] == 'duplicate_port' for item in duplicate['nodes'][node]['findings']))
        self.assertTrue(any('nodeB/ionic_0' in item['message'] for item in duplicate['nodes']['nodeA']['findings']))
        links = rail_links(nodes, multi=True)
        links['nodeA']['neighbors']['benic1']['sysname'] = 'leaf-0'
        links['nodeA']['neighbors']['benic1']['chassis_id'] = 'aa:bb:cc:00'
        shared = rails.evaluate_rails(rail_inventory(nodes), links)
        self.assertTrue(any(item['check'] == 'shared_rail' for item in shared['nodes']['nodeA']['findings']))

    def test_missing_lldpcli_and_no_nics(self):
        data = rail_inventory(['nodeA', 'nodeB'])
        links = rail_links(['nodeA', 'nodeB'])
        links['nodeA']['lldpcli'] = False
        self.assertIsNone(rails.skip_reason(data, links))
        result = rails.evaluate_rails(data, links)
        self.assertEqual(result['nodes']['nodeA']['status'], 'fail')
        self.assertIn('lldpcli not found', result['nodes']['nodeA']['findings'][0]['message'])
        self.assertEqual(result['nodes']['nodeB']['status'], 'pass')
        links['nodeB']['lldpcli'] = False
        self.assertIn('not found on any node', rails.skip_reason(data, links))
        self.assertIn('lldpd', rails.skip_reason(data, links))
        no_nics = inventory(['nodeA'])
        reason = rails.skip_reason(no_nics, {})
        self.assertIn('test_gpu_nic_pairing', reason)
        self.assertEqual(rails.skipped_result(no_nics, reason)['nodes']['nodeA']['status'], 'na')

    def test_unusable_lldpd_and_no_neighbors(self):
        nodes = ['nodeA', 'nodeB']
        data = rail_inventory(nodes)
        links = rail_links(nodes)
        links['nodeA']['error'] = 'lldpcli printed no neighbour JSON: unable to connect to lldpd'
        result = rails.evaluate_rails(data, links)
        self.assertEqual(result['nodes']['nodeA']['status'], 'fail')
        self.assertIn('unable to connect to lldpd', result['nodes']['nodeA']['findings'][0]['message'])
        self.assertEqual(result['nodes']['nodeB']['status'], 'pass')
        links = rail_links(nodes)
        for link in links.values():
            link['neighbors'] = {}
        result = rails.evaluate_rails(data, links)
        self.assertEqual(result['mode'], 'none')
        self.assertEqual(result['legend'], [])
        self.assertTrue(all(not record['gpus'] for record in result['nodes'].values()))
        self.assertEqual({item['check'] for item in result['nodes']['nodeA']['findings']}, {'missing_neighbor'})

    def test_no_netdev_na_and_helpers(self):
        data = rail_inventory(['nodeA', 'nodeB'])
        del data['nodes']['nodeA']['nic_net']['ionic_0']
        links = rail_links(['nodeA', 'nodeB'], multi=True)
        result = rails.evaluate_rails(data, links)
        self.assertTrue(any(item['check'] == 'no_netdev' for item in result['nodes']['nodeA']['findings']))
        data['nodes']['nodeA']['topology_error'] = 'no table'
        data['nodes']['nodeA']['backend_nics'] = []
        result = rails.evaluate_rails(data, links)
        self.assertEqual(result['nodes']['nodeA']['reason'], 'no table')
        self.assertEqual(result['nodes']['nodeA']['status'], 'na')
        del links['nodeB']
        self.assertEqual(rails.evaluate_rails(data, links)['nodes']['nodeB']['status'], 'na')
        data = rail_inventory(['nodeA'])['nodes']['nodeA']
        data['pairing_nics'].append({'name': 'bng_re0', 'closest_gpus': [0]})
        self.assertEqual(rails.gpu_nics(data)[0], ['ionic_0'])
        self.assertEqual(rails.rail_label(('leaf', 'aa')), 'leaf (aa)')
        self.assertEqual(rails.rail_label(('', 'aa')), 'aa')
        self.assertEqual(rails.rail_label(('leaf', '')), 'leaf')
        self.assertEqual(rails.subnet_of('10.1.2.3/24'), '10.1.2.0/24')
        self.assertEqual(rails.subnet_of(''), '')
        self.assertEqual(rails.subnet_of('invalid'), '')

    def test_truncated_lldp_section_is_an_error(self):
        parsed = rails.parse_link_probe_output(f'{rails.LLDP_BEGIN}\n{{"lldp": {{"interface": ')
        self.assertEqual(parsed['error'], 'LLDP probe output was truncated')
        self.assertEqual(parsed['neighbors'], {})
