'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import unittest
from unittest.mock import MagicMock, patch

from cvs.core import gpu_sku

# The asic section amd-smi printed on an MI450X node, whose market_name names no SKU.
MI450X_ASIC = {
    "market_name": "AMD Radeon Graphics",
    "vendor_id": "0x1002",
    "device_id": "0x75c7",
    "subsystem_id": "0x75c1",
    "rev_id": "0x00",
    "target_graphics_version": "gfx1250",
}


def _amd_smi(asic, wrapped=True):
    gpus = [{"gpu": 0, "asic": asic}]
    return json.dumps({"gpu_data": gpus} if wrapped else gpus)


class TestParseAsic(unittest.TestCase):
    def test_gpu_data_form(self):
        self.assertEqual(gpu_sku.parse_asic(_amd_smi(MI450X_ASIC)), {"device_id": "0x75c7", "subsystem_id": "0x75c1"})

    def test_bare_list_form_after_warning_lines(self):
        text = "WARNING: User is missing the following required groups: render\n" + _amd_smi(MI450X_ASIC, False)
        self.assertEqual(gpu_sku.parse_asic(text)["device_id"], "0x75c7")

    def test_ids_are_lowercased_and_ints_formatted(self):
        ids = gpu_sku.parse_asic(_amd_smi({"device_id": "0X75A3", "subsystem_id": 0x75A3}))
        self.assertEqual(ids, {"device_id": "0x75a3", "subsystem_id": "0x75a3"})

    def test_missing_or_unreadable_gives_none(self):
        empty = {"device_id": None, "subsystem_id": None}
        for text in ("", None, "amd-smi: command not found", "{not json", '{"gpu_data": []}', "[1]"):
            with self.subTest(text=text):
                self.assertEqual(gpu_sku.parse_asic(text), empty)
        self.assertEqual(gpu_sku.parse_asic(_amd_smi({"device_id": "N/A", "subsystem_id": "N/A"})), empty)


class TestSku(unittest.TestCase):
    def test_mi45xx_by_device_and_subsystem(self):
        self.assertEqual(gpu_sku.sku({"device_id": "0x75c7", "subsystem_id": "0x75c1"}), "mi45xx")

    def test_shared_device_id_with_other_subsystem_is_unknown(self):
        self.assertIsNone(gpu_sku.sku({"device_id": "0x75c7", "subsystem_id": "0x75c2"}))

    def test_device_id_alone_names_mi3xx(self):
        for device, name in (
            ("0x74a1", "mi300x"),
            ("0x74a9", "mi300x"),
            ("0x74b5", "mi300x"),
            ("0x74bd", "mi300x"),
            ("0x74a5", "mi325x"),
            ("0x74b9", "mi325x"),
            ("0x75a0", "mi350x"),
            ("0x75a3", "mi355x"),
        ):
            with self.subTest(device=device):
                self.assertEqual(gpu_sku.sku({"device_id": device, "subsystem_id": "0xffff"}), name)

    def test_unknown_or_missing(self):
        for device in ("0x74a0", "0x74a2", "0x75a8", "0x1234"):
            with self.subTest(device=device):
                self.assertIsNone(gpu_sku.sku({"device_id": device, "subsystem_id": None}))
        self.assertIsNone(gpu_sku.sku({}))


class TestDescribe(unittest.TestCase):
    def test_names_the_ids(self):
        self.assertEqual(
            gpu_sku.describe({"device_id": "0x75c7", "subsystem_id": "0x75c1"}), "device 0x75c7, subsystem 0x75c1"
        )
        self.assertEqual(gpu_sku.describe({"device_id": "0x75c7"}), "device 0x75c7, subsystem unknown")

    def test_no_ids(self):
        self.assertEqual(gpu_sku.describe({}), "amd-smi reported no device ID")


class TestIdentify(unittest.TestCase):
    def test_every_host_gets_its_sku_and_ids(self):
        handle = MagicMock()
        handle.exec.return_value = {"node0": _amd_smi(MI450X_ASIC), "node1": ""}
        self.assertEqual(
            gpu_sku.identify(handle, timeout=30),
            {
                "node0": {"sku": "mi45xx", "device_id": "0x75c7", "subsystem_id": "0x75c1"},
                "node1": {"sku": None, "device_id": None, "subsystem_id": None},
            },
        )
        handle.exec.assert_called_once_with(gpu_sku.PROBE, timeout=30, print_console=False)

    def test_no_output(self):
        handle = MagicMock()
        handle.exec.return_value = None
        self.assertEqual(gpu_sku.identify(handle), {})

    def test_shell_probe_runs_the_same_command(self):
        self.assertIn(" ".join(gpu_sku.PROBE_ARGS), gpu_sku.PROBE)
        self.assertIn(gpu_sku.ROCM_BIN, gpu_sku.PROBE)


class TestIdentifyLocal(unittest.TestCase):
    UNKNOWN = {"sku": None, "device_id": None, "subsystem_id": None}

    def _run(self, which="/opt/rocm/bin/amd-smi", **run):
        with (
            patch.object(gpu_sku.shutil, "which", return_value=which) as found,
            patch.object(gpu_sku.subprocess, "run", **run) as ran,
            patch.object(gpu_sku.socket, "gethostname", return_value="rank0"),
        ):
            return gpu_sku.identify_local(timeout=30), found, ran

    def test_runs_amd_smi_without_a_shell(self):
        result, found, ran = self._run(return_value=MagicMock(stdout=_amd_smi(MI450X_ASIC)))
        self.assertEqual(result, {"rank0": {"sku": "mi45xx", "device_id": "0x75c7", "subsystem_id": "0x75c1"}})
        self.assertIn(gpu_sku.ROCM_BIN, found.call_args.kwargs["path"])
        self.assertEqual(ran.call_args.args[0], ["/opt/rocm/bin/amd-smi", *gpu_sku.PROBE_ARGS[1:]])
        self.assertNotIn("shell", ran.call_args.kwargs)
        self.assertEqual(ran.call_args.kwargs["timeout"], 30)

    def test_no_amd_smi_gives_no_ids(self):
        result, _, ran = self._run(which=None)
        self.assertEqual(result, {"rank0": self.UNKNOWN})
        ran.assert_not_called()

    def test_timeout_gives_no_ids(self):
        result, _, _ = self._run(side_effect=gpu_sku.subprocess.TimeoutExpired("amd-smi", 30))
        self.assertEqual(result, {"rank0": self.UNKNOWN})

    def test_amd_smi_that_cannot_start_gives_no_ids(self):
        result, _, _ = self._run(side_effect=PermissionError("denied"))
        self.assertEqual(result, {"rank0": self.UNKNOWN})


if __name__ == "__main__":
    unittest.main()
