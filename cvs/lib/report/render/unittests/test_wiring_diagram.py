'''Unit tests for the node -> NIC -> switch-port drawing.'''

import unittest

from cvs.lib.report.render import wiring_diagram


def diagram(nodes=2, nics=4, switches=1):
    switch_labels = [f'leaf-{index}' for index in range(switches)]
    return {
        'mode': 'single_switch' if switches == 1 else 'multi_switch',
        'nodes': [
            {
                'node': f'10.0.0.{node}',
                'label': f'node{node}',
                'links': [
                    {
                        'nic': f'ionic_{nic}',
                        'gpu': nic,
                        'netdev': f'eth{nic}',
                        'ipv4': f'10.1.{nic}.{node}',
                        'switch': switch_labels[nic % switches],
                        'port': f'Eth{nic}/1 (Ethernet{nic * 8})',
                    }
                    for nic in range(nics)
                ],
            }
            for node in range(nodes)
        ],
        'switches': [{'label': label, 'links': nodes * nics // switches} for label in switch_labels],
    }


class TestRender(unittest.TestCase):
    def test_nothing_to_draw_renders_nothing(self):
        self.assertEqual(wiring_diagram.render({}), '')
        self.assertEqual(wiring_diagram.render({'nodes': [], 'switches': []}), '')

    def test_a_switch_with_no_nodes_renders_nothing(self):
        self.assertEqual(wiring_diagram.render({'nodes': [], 'switches': [{'label': 'leaf-0', 'links': 0}]}), '')

    def test_every_node_switch_and_port_appears(self):
        html = wiring_diagram.render(diagram())
        self.assertIn('<svg', html)
        for expected in ('node0', 'node1', 'leaf-0', 'Eth0/1 (Ethernet0)', 'GPU 3'):
            self.assertIn(expected, html)

    def test_one_edge_is_drawn_per_link(self):
        self.assertEqual(wiring_diagram.render(diagram(nodes=2, nics=4)).count("class='wd-edge'"), 8)

    def test_a_link_to_an_unknown_switch_draws_no_edge_but_keeps_its_row(self):
        # A NIC whose LLDP neighbour went missing still belongs on the node;
        # dropping the row would hide the NIC rather than the missing cable.
        data = diagram(nodes=1, nics=1)
        data['nodes'][0]['links'][0]['switch'] = ''
        html = wiring_diagram.render(data)
        self.assertNotIn("class='wd-edge'", html)
        self.assertIn('ionic_0', html)

    def test_a_link_with_no_port_says_so_rather_than_leaving_a_gap(self):
        data = diagram(nodes=1, nics=1)
        data['nodes'][0]['links'][0]['port'] = ''
        self.assertIn('no port', wiring_diagram.render(data))

    def test_a_nic_with_no_gpu_omits_the_gpu_prefix(self):
        data = diagram(nodes=1, nics=1)
        data['nodes'][0]['links'][0]['gpu'] = None
        html = wiring_diagram.render(data)
        self.assertIn('ionic_0', html)
        self.assertNotIn('GPU', html)

    def test_gpu_zero_is_labelled_and_not_mistaken_for_absent(self):
        html = wiring_diagram.render(diagram(nodes=1, nics=1))
        self.assertIn('GPU 0', html)

    def test_multi_switch_puts_every_switch_on_the_drawing(self):
        html = wiring_diagram.render(diagram(nodes=2, nics=4, switches=4))
        for index in range(4):
            self.assertIn(f'leaf-{index}', html)

    def test_a_dense_cluster_falls_back_to_a_table(self):
        # Past the cut-off the drawing is a thicket; the table carries the
        # same facts and stays readable.
        html = wiring_diagram.render(diagram(nodes=32, nics=8))
        self.assertNotIn('<svg', html)
        self.assertIn('<table', html)
        self.assertIn('Too many links to draw', html)

    def test_the_cut_off_is_on_links_not_nodes(self):
        self.assertEqual(wiring_diagram.edge_count(diagram(nodes=2, nics=16)), 32)
        self.assertIn('<svg', wiring_diagram.render(diagram(nodes=2, nics=16)))

    def test_a_label_cannot_inject_markup(self):
        data = diagram(nodes=1, nics=1)
        data['nodes'][0]['label'] = '<script>x</script>'
        self.assertNotIn('<script>', wiring_diagram.render(data))

    def test_a_label_cannot_inject_markup_through_the_table_fallback(self):
        data = diagram(nodes=32, nics=8)
        data['nodes'][0]['label'] = '<script>x</script>'
        self.assertNotIn('<script>', wiring_diagram.render(data))


if __name__ == '__main__':
    unittest.main()
