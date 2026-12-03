'''Unit tests for the ibperf Run Deck run card.'''

import unittest

from cvs.lib.ibperf_reporting import OUTLIER_RULE
from cvs.lib.report.profiles.hooks.ibperf_run_card import ibperf_run_card_display


class TestIbperfRunCard(unittest.TestCase):
    def test_shows_ibperf_run_fields(self):
        rows = ibperf_run_card_display(
            {
                "node_count": 2,
                "hosts": ["host-a", "host-b"],
                "nic_count": 8,
                "ib_bw_test_list": ["ib_write_bw", "ib_send_bw"],
                "ib_lat_test_list": ["ib_write_lat"],
                "msg_size_list": [8388608, 2, 65536],
                "qp_count_list": ["8", "16"],
                "duration": "30",
                "dmabuf": False,
                "expected_results": {"ib_write_bw": {"8388608": {"8": "280"}, "8192": {"8": "180"}}},
                "verify_bw": "True",
            },
            {"pytest_html_href": "ibperf.html"},
        )

        display = {label: value for label, value, _is_link in rows}
        self.assertEqual(display["Nodes"], "2 (1 server/client pair)")
        self.assertEqual(display["Node names"], "node00 = host-a, node01 = host-b")
        self.assertEqual(display["BW tests"], "ib_write_bw, ib_send_bw")
        self.assertEqual(display["Message sizes"], "2 B – 8 MiB · 3 sizes")
        self.assertEqual(display["dmabuf"], "off")
        self.assertEqual(display["BW thresholds"], "ib_write_bw at 8 KiB, 8 MiB")
        self.assertEqual(display["Outlier rule"], OUTLIER_RULE)
        self.assertEqual(display["verify_bw"], "True")
        self.assertEqual(display["Pytest report"], "ibperf.html")

    def test_path_rows_appear_only_when_the_run_has_path_settings(self):
        base = {"node_count": 2, "hosts": ["a", "b"], "verify_bw": "True"}
        plain = {label for label, _v, _l in ibperf_run_card_display(base, {})}
        self.assertNotIn("Path types", plain)
        rows = ibperf_run_card_display(
            {
                **base,
                "path_type_list": ["loopback", "gpu_switch_gpu"],
                "sweep_mode": "all",
                "path_bars": {"loopback": {400000: 390.0}, "gpu_switch_gpu": {400000: 770.0}},
            },
            {},
        )
        display = {label: value for label, value, _l in rows}
        self.assertEqual(display["Path types"], "loopback, gpu_switch_gpu")
        self.assertEqual(display["Sweep mode"], "all")
        self.assertEqual(
            display["Path bars (ib_write_bw)"],
            "loopback on 400G NICs: 390 Gbit/s; gpu_switch_gpu on 400G NICs: 770 Gbit/s",
        )

    def test_no_bars_configured(self):
        rows = ibperf_run_card_display({"path_type_list": ["loopback"], "path_bars": {}}, {})
        self.assertEqual({label: value for label, value, _l in rows}["Path bars (ib_write_bw)"], "none configured")


if __name__ == "__main__":
    unittest.main()
