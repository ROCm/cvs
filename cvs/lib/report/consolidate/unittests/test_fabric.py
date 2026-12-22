'''Unit tests for the consolidated report fabric and rail summary.'''

import unittest

from cvs.lib.report.consolidate.fabric import build_fabric


def _topo_suite(rail_rows, nic_rows, nic_cols, nic_values, grid=None, headers=None, threshold=90):
    if headers is None:
        headers = ["Node", "GPU", "NIC", "Netdev", "IPv4", "Switch", "Chassis ID", "Port", "Rail #"]
    return {
        "suite_id": "topology_validation",
        "suiteUrl": "suites/topology_validation.html",
        "status": "pass",
        "_deck": {
            "suite_id": "topology_validation",
            "datasets": {
                "status_matrix": {
                    "grid": grid or {},
                    "tables": {"rail_map": {"headers": headers, "rows": rail_rows}},
                    "meta": {
                        "nic_grid": {
                            "heatmaps": [
                                {
                                    "name": "NIC to NIC bandwidth",
                                    "unit": "% of median",
                                    "threshold": threshold,
                                    "rows": nic_rows,
                                    "cols": nic_cols,
                                    "values": nic_values,
                                }
                            ]
                        }
                    },
                }
            },
        },
    }


class TestBuildFabric(unittest.TestCase):
    def test_returns_none_without_topology_suite(self):
        self.assertIsNone(build_fabric([{"suite_id": "rvs_cvs", "_deck": {}}]))

    def test_attributes_slow_nic_to_its_own_node_not_healthy_peer(self):
        # 2 nodes, 3 rails each. node-01:ionic_1 is slow (65%), all other NICs are 100%.
        nodes = ["node-01", "node-02"]
        nics = ["ionic_0", "ionic_1", "ionic_2"]
        rail_rows = [
            [n, i, nic, nic, "10.0.0.%d" % (ni + 1), "leaf-%d" % i, "aa:%d" % i, "Eth1/%d" % i, i + 1]
            for ni, n in enumerate(nodes)
            for i, nic in enumerate(nics)
        ]
        eps = ["%s:%s" % (n, nic) for n in nodes for nic in nics]
        values = []
        for src in eps:
            row = []
            for dst in eps:
                if src.split(":")[0] == dst.split(":")[0]:
                    row.append(None)
                elif src == "node-01:ionic_1" or dst == "node-01:ionic_1":
                    row.append(65.0)
                else:
                    row.append(100.0)
            values.append(row)
        grid = {
            n: {"rail_validation": {"status": "pass", "items": []}, "nic_bandwidth": {"status": "pass", "items": []}}
            for n in nodes
        }
        result = build_fabric([_topo_suite(rail_rows, eps, eps, values, grid=grid)])
        self.assertEqual(result["rails"], ["R1", "R2", "R3"])
        by_node = {row["node"]: row for row in result["nodes"]}
        self.assertEqual(by_node["node-01"]["status"], "fail")
        self.assertEqual(by_node["node-01"]["rails"]["R2"]["status"], "fail")
        self.assertEqual(by_node["node-01"]["rails"]["R2"]["bw_pct"], 65.0)
        # node-02's R2 has median 100% across its peers (100, 65, 100), so it stays healthy.
        self.assertEqual(by_node["node-02"]["status"], "pass")
        self.assertEqual(by_node["node-02"]["rails"]["R2"]["status"], "pass")
        self.assertEqual(by_node["node-02"]["rails"]["R2"]["bw_pct"], 100.0)

    def test_unmeasured_link_is_na_never_pass(self):
        rail_rows = [["node-01", 0, "ionic_0", "eth0", "10.0.0.1", "leaf-0", "aa:0", "Eth1/1", 1]]
        grid = {
            "node-01": {
                "rail_validation": {"status": "pass", "items": []},
                "nic_bandwidth": {
                    "status": "na",
                    "items": [{"name": "ionic_0 excluded", "status": "na", "message": "port down"}],
                },
            }
        }
        result = build_fabric([_topo_suite(rail_rows, [], [], [], grid=grid)])
        cell = result["nodes"][0]["rails"]["R1"]
        self.assertEqual(cell["status"], "na")
        self.assertIsNone(cell["bw_pct"])
        self.assertIn("port down", cell["reason"])

    def test_supports_eight_column_rail_map_without_chassis_id(self):
        headers = ["Node", "GPU", "NIC", "Netdev", "IPv4", "Switch", "Port", "Rail #"]
        rail_rows = [["node-01", 0, "ionic_0", "eth0", "10.0.0.1", "leaf-0", "Eth1/1", 1]]
        result = build_fabric(
            [_topo_suite(rail_rows, ["node-01:ionic_0"], ["node-02:ionic_0"], [[98.5]], headers=headers)]
        )
        self.assertEqual(result["nodes"][0]["rails"]["R1"]["status"], "pass")
        self.assertEqual(result["nodes"][0]["rails"]["R1"]["bw_pct"], 98.5)
        self.assertEqual(result["nodes"][0]["rails"]["R1"]["switch"], "leaf-0")


if __name__ == "__main__":
    unittest.main()
