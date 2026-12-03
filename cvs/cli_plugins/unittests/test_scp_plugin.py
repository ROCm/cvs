import json
import os
import unittest
from unittest.mock import MagicMock, mock_open, patch

from cvs.cli_plugins.scp_plugin import ScpPlugin


CLUSTER = {
    "username": "root",
    "priv_key_file": "/home/user/.ssh/id_rsa",
    "node_dict": {
        "10.0.0.2": {"bmc_ip": "NA", "vpc_ip": "10.0.0.2"},
        "10.0.0.3": {"bmc_ip": "NA", "vpc_ip": "10.0.0.3"},
    },
}


class TestScpPluginRun(unittest.TestCase):
    def setUp(self):
        self.plugin = ScpPlugin()
        exists = patch("cvs.cli_plugins.scp_plugin.os.path.exists", return_value=True)
        exists.start()
        self.addCleanup(exists.stop)

    def _make_args(self):
        args = MagicMock()
        args.cluster_file = "/fake/cluster.json"
        args.file = "/tmp/payload.txt"
        args.dest = None
        args.recurse = False
        args.parallel = 2
        return args

    def _run(self, cluster, key_exists=True):
        with (
            patch("builtins.open", mock_open(read_data=json.dumps(cluster))),
            patch("cvs.cli_plugins.scp_plugin.os.path.isfile", return_value=key_exists),
            patch.object(self.plugin, "copy_file_to_host", return_value="host: SUCCESS") as mock_copy,
            patch("builtins.print") as mock_print,
        ):
            self.plugin.run(self._make_args())
        return mock_copy, mock_print

    def test_copies_to_every_node(self):
        mock_copy, _ = self._run(CLUSTER)
        hosts = sorted(call.args[1] for call in mock_copy.call_args_list)
        self.assertEqual(hosts, ["10.0.0.2", "10.0.0.3"])

    def test_user_id_placeholder_resolved(self):
        cluster = dict(CLUSTER, username="{user-id}", priv_key_file="/home/{user-id}/.ssh/id_rsa")
        with patch.dict(os.environ, {"USER": "jdoe"}):
            mock_copy, _ = self._run(cluster)
        _, _, username, pkey, *_ = mock_copy.call_args.args
        self.assertEqual(username, "jdoe")
        self.assertEqual(pkey, "/home/jdoe/.ssh/id_rsa")

    def test_changeme_host_exits_before_copy(self):
        cluster = dict(CLUSTER, node_dict={"<changeme>-node-1": {"bmc_ip": "NA", "vpc_ip": "<changeme>-node-1"}})
        with self.assertRaises(SystemExit) as cm:
            self._run(cluster)
        self.assertEqual(cm.exception.code, 1)

    def test_missing_key_file_exits_with_message(self):
        with (
            patch("builtins.open", mock_open(read_data=json.dumps(CLUSTER))),
            patch("cvs.cli_plugins.scp_plugin.os.path.isfile", return_value=False),
            patch.object(self.plugin, "copy_file_to_host") as mock_copy,
            patch("builtins.print") as mock_print,
        ):
            with self.assertRaises(SystemExit) as cm:
                self.plugin.run(self._make_args())
        self.assertEqual(cm.exception.code, 1)
        mock_copy.assert_not_called()
        printed = " ".join(str(c) for c in mock_print.call_args_list)
        self.assertIn("priv_key_file '/home/user/.ssh/id_rsa' does not exist", printed)


if __name__ == "__main__":
    unittest.main()
