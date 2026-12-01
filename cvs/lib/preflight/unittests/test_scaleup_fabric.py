"""Unit tests for the read-only node-health and MI4XX scale-up fabric gate."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.lib.preflight.scaleup_fabric import (  # noqa: E402
    Mi4xxNodeHealthCheck,
    NodeHealthCheck,
    parse_afmctl_device_json,
    parse_amd_smi_gpu_json,
    parse_station_masks,
)
from cvs.lib.preflight.report import PreflightReportGenerator  # noqa: E402
from cvs.parsers.schemas import PreflightConfigFile  # noqa: E402


HELIOS_P_MASK = "000fff333000fff333"
HELIOS_P_MASK_C = "000fffccc000fffccc"


def _afm_devices(*, phase="ACTIVE", vpod=None):
    membership = list(vpod if vpod is not None else range(4))
    return {
        "devices": [
            {
                "bdf": f"0000:{index + 1:02x}:00.1",
                "accelerator_id": index,
                "config_phase": phase,
                "virtualization_mode": "bare-metal",
                "local_accelerators": list(range(4)),
                "vpod_accelerators": membership,
                "num_network_ports": 36,
            }
            for index in range(4)
        ]
    }


def _gpu_inventory():
    return {"gpus": [{"bdf": f"0000:{index + 1:02x}:00.0", "gpu_id": index} for index in range(4)]}


def _port_inventory(bdfs, down_ports=(), absent_ports=()):
    return {
        "devices": [
            {
                "bdf": bdf,
                "ports": [
                    {
                        "port": port,
                        "state": "DOWN" if port in down_ports else "UP",
                        "spec": {"station_id": port // 2},
                    }
                    for port in range(36)
                    if port not in absent_ports
                ],
            }
            for bdf in bdfs
        ]
    }


def _make_orch(phdl):
    orch = MagicMock()
    orch.all = phdl
    return orch


class FakePssh:
    """Small command-aware PSSH substitute; no host actions are performed."""

    def __init__(
        self,
        hosts=("nodeA", "nodeB"),
        *,
        phase_by_host=None,
        vpod_by_host=None,
        station_mask='f' * 18,
        down_ports_by_host=None,
        absent_ports_by_host=None,
        agent_running=True,
        mask_attribute="stations/lane_en_bitmap",
    ):
        self.reachable_hosts = list(hosts)
        self.phase_by_host = dict(phase_by_host or {})
        self.vpod_by_host = dict(vpod_by_host or {})
        # ``None`` reproduces a driver that exposes the UALink attribute but
        # leaves it empty, so the probe prints the BDF with no mask after it.
        self.station_mask = station_mask
        self.down_ports_by_host = {host: set(ports) for host, ports in (down_ports_by_host or {}).items()}
        self.absent_ports_by_host = {host: set(ports) for host, ports in (absent_ports_by_host or {}).items()}
        self.agent_running = agent_running
        self.mask_attribute = mask_attribute
        self.commands = []

    def exec(self, command, **_kwargs):
        self.commands.append(command)
        result = {}
        for host in self.reachable_hosts:
            if "/sys/module/amdgpu" in command or "/sys/module/ifoe" in command:
                output = "1"
            elif "/dev/kfd" in command:
                output = "1"
            elif "pgrep -af" in command:
                output = "102 inb-node-agent --slot-id 4\n" if self.agent_running else ""
            elif "journalctl -k" in command:
                output = "amdgpu: initialized\n"
            elif "amd-smi" in command and " list " in f" {command} ":
                output = json.dumps(_gpu_inventory())
            elif "afmctl" in command and "show device" in command:
                output = json.dumps(
                    _afm_devices(
                        phase=self.phase_by_host.get(host, "ACTIVE"),
                        vpod=self.vpod_by_host.get(host),
                    )
                )
            elif "lane_en_bitmap" in command:
                # The node only answers when the probe names the attribute this
                # driver actually exposes, so a probe that stopped trying both
                # spellings would read as "no UALink at all".
                if self.mask_attribute not in command:
                    output = ""
                else:
                    mask = "" if self.station_mask is None else self.station_mask
                    output = "\n".join(f"0000:{index + 1:02x}:00.0 {mask}" for index in range(4))
            elif "afmctl" in command and "show port" in command:
                match = re.search(r"-b\s+([0-9a-f:.,]+)", command)
                bdfs = match.group(1).split(',') if match else ["0000:01:00.1"]
                output = json.dumps(
                    _port_inventory(
                        bdfs, self.down_ports_by_host.get(host, set()), self.absent_ports_by_host.get(host, set())
                    )
                )
            else:
                output = ""
            result[host] = output
        return result


class TestMi4xxParsers(unittest.TestCase):
    def test_amd_smi_gpu_inventory_requires_four_descriptors(self):
        gpus, errors = parse_amd_smi_gpu_json(json.dumps(_gpu_inventory()))
        self.assertEqual(len(gpus), 4)
        self.assertEqual(errors, [])

        gpus, errors = parse_amd_smi_gpu_json("not json")
        self.assertEqual(gpus, [])
        self.assertTrue(errors)

    def test_amd_smi_gpu_inventory_ignores_concatenated_ai_nic_document(self):
        # Some amd-smi builds print the GPU array and an AI-NIC array as two
        # back-to-back JSON documents on one `list --json` call. The NIC
        # record has a function-.0 BDF but no GPU identifier and must not be
        # counted as a 5th GPU.
        gpu_json = json.dumps(_gpu_inventory()["gpus"])
        ai_nic_json = json.dumps(
            [
                {
                    "ai_nic": 0,
                    "bdf": "0005:01:00.0",
                    "permanent_address": "04:90:81:ad:bd:b8",
                    "product_name": "Salina 2x400G QSFP112",
                    "part_number": "DSC3-2Q400-64S64E64P",
                    "serial_number": "FPK260701BCEC0V2",
                    "vendor_name": "AMD Pensando Systems, Inc.",
                }
            ]
        )
        gpus, errors = parse_amd_smi_gpu_json(f"{gpu_json}\n{ai_nic_json}")
        self.assertEqual(errors, [])
        self.assertEqual(len(gpus), 4)
        self.assertEqual({gpu["bdf"] for gpu in gpus}, {f"0000:{i + 1:02x}:00.0" for i in range(4)})

    def test_afm_device_json_preserves_accelerator_zero_and_vpod(self):
        devices, errors = parse_afmctl_device_json(json.dumps(_afm_devices()))
        self.assertEqual(errors, [])
        self.assertEqual(len(devices), 4)
        self.assertEqual(devices[0]["accelerator_id"], 0)
        self.assertEqual(devices[0]["config_phase"], "ACTIVE")
        self.assertEqual(devices[0]["virtualization_mode"], "BARE-METAL")
        self.assertEqual(devices[0]["vpod_accelerators"], [0, 1, 2, 3])

    def test_afm_device_json_accepts_live_singular_network_port_field(self):
        payload = _afm_devices()
        for device in payload['devices']:
            device.pop('num_network_ports')
            device['capability'] = {'num_network_port': '36'}
        devices, errors = parse_afmctl_device_json(json.dumps(payload))
        self.assertEqual(errors, [])
        self.assertTrue(all(device['num_network_ports'] == 36 for device in devices))

    def test_station_masks_allow_intentional_disablement_and_reject_partial(self):
        masks, unpublished, unreadable, errors = parse_station_masks("0000:01:00.0 f0f0f0f0f0f0f0f0f0\n")
        self.assertEqual(errors, [])
        self.assertEqual(unpublished, [])
        self.assertEqual(masks["0000:01:00.0"], "f0f0f0f0f0f0f0f0f0")

        masks, unpublished, unreadable, errors = parse_station_masks("0000:01:00.0 f0c0f0f0f0f0f0f0f0\n")
        self.assertEqual(errors, [])
        self.assertEqual(unpublished, [])
        self.assertIn("c", masks["0000:01:00.0"])

    def test_station_masks_report_an_empty_bitmap_as_unpublished_not_malformed(self):
        # A driver that exposes lane_en_bitmap but never writes it leaves the
        # probe printing the BDF alone.  That is an absent value, not a corrupt
        # record, and must not be reported as a parse failure.
        masks, unpublished, unreadable, errors = parse_station_masks(
            "0001:01:00.0 \n0002:01:00.0 \n0003:01:00.0 \n0004:01:00.0 \n"
        )
        self.assertEqual(masks, {})
        self.assertEqual(unpublished, ["0001:01:00.0", "0002:01:00.0", "0003:01:00.0", "0004:01:00.0"])
        self.assertEqual(errors, [])

    def test_station_masks_still_reject_a_genuinely_corrupt_record(self):
        masks, unpublished, unreadable, errors = parse_station_masks("0000:01:00.0 ffff extra\n")
        self.assertEqual(masks, {})
        self.assertEqual(unpublished, [])
        self.assertTrue(any("Malformed station-mask record" in error for error in errors))

    def test_station_masks_reject_a_non_bdf_device_name(self):
        masks, unpublished, unreadable, errors = parse_station_masks("amdgpu_xcp_0 f0f0f0f0f0f0f0f0f0\n")
        self.assertEqual(masks, {})
        self.assertEqual(unpublished, [])
        self.assertTrue(any("Malformed GPU BDF" in error for error in errors))

    def test_station_masks_report_no_records_when_no_gpu_exposes_ualink(self):
        masks, unpublished, unreadable, errors = parse_station_masks("")
        self.assertEqual(masks, {})
        self.assertEqual(unpublished, [])
        self.assertEqual(errors, ["station-mask command returned no records"])


class TestMi4xxNodeHealthCheck(unittest.TestCase):
    def _check(self, phdl, **kwargs):
        return Mi4xxNodeHealthCheck(
            _make_orch(phdl),
            use_sudo=False,
            readiness_timeout_seconds=0,
            poll_interval_seconds=1,
            **kwargs,
        )

    def test_run_passes_when_platform_and_afm_admission_are_healthy(self):
        check = self._check(FakePssh())
        results = check.run()

        self.assertEqual(results["status"], "PASS")
        self.assertEqual(results["vpod_membership"]["status"], "PASS")
        self.assertEqual(results["vpod_membership"]["vpod_accelerators"], [0, 1, 2, 3])
        for node in ("nodeA", "nodeB"):
            self.assertEqual(results["node_results"][node]["status"], "PASS")
            self.assertEqual(len(results["node_results"][node]["afm_port_inventory"]), 4)

    def test_generic_mode_runs_only_generation_independent_gpu_checks(self):
        phdl = FakePssh()
        check = self._check(phdl, fabric_checks=False)

        results = check.run()

        self.assertEqual(results["status"], "PASS")
        self.assertFalse(results["fabric_checks"])
        self.assertEqual(results["vpod_membership"]["status"], "SKIPPED")
        commands = "\n".join(phdl.commands)
        self.assertIn("/sys/module/amdgpu", commands)
        self.assertIn("/dev/kfd", commands)
        self.assertIn("amd-smi", commands)
        self.assertNotIn("/sys/module/ifoe", commands)
        self.assertNotIn("pgrep -af", commands)
        self.assertNotIn("afmctl", commands)
        self.assertNotIn("lane_en_bitmap", commands)

    def test_expected_afm_device_count_is_derived_from_gpu_count(self):
        check = self._check(FakePssh(hosts=("nodeA",)), expected_gpus_per_node=3)

        _devices, errors = check._evaluate_afm_devices(json.dumps(_afm_devices()))

        self.assertTrue(any("Expected 3 AFM devices, found 4" in error for error in errors))

    def test_provider_phase_fails_the_admission_gate(self):
        check = self._check(FakePssh(phase_by_host={"nodeB": "PROVIDER"}))
        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["node_results"]["nodeB"]["status"], "FAIL")
        self.assertTrue(
            any("config_phase is PROVIDER" in error for error in results["node_results"]["nodeB"]["errors"])
        )

    def test_cluster_vpod_membership_mismatch_fails(self):
        check = self._check(FakePssh(vpod_by_host={"nodeB": [4, 5, 6, 7]}))
        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        self.assertTrue(any("same AFM vPOD membership" in error for error in results["vpod_membership"]["errors"]))

    def test_host_prerequisite_detects_agent_slot_and_kernel_failure(self):
        check = self._check(FakePssh(hosts=("nodeA",)), agent_slot_ids={"nodeA": 9})
        check.results = {"nodeA": {"status": "PASS", "errors": []}}
        check._evaluate_host_prerequisites(
            {
                "nodeA": {
                    "amdgpu": "1",
                    "kfd": "1",
                    "module:ifoe": "1",
                    "agent": "102 inb-node-agent --slot-id 4\n",
                    "kernel": "amdgpu: Fatal error during GPU init\n",
                }
            }
        )
        errors = check.results["nodeA"]["errors"]
        self.assertTrue(any("slot-id 9" in error for error in errors))
        self.assertTrue(any("Current-boot amdgpu initialization failures" in error for error in errors))

    def test_agent_probe_does_not_match_its_own_remote_shell_command(self):
        command = Mi4xxNodeHealthCheck._agent_command('inb-node-agent')
        self.assertIn('[i]nb\\-node\\-agent', command)
        self.assertNotIn("'inb-node-agent'", command)

    def test_kernel_command_filters_journal_on_node_before_transfer(self):
        without_sudo = self._check(FakePssh(hosts=("nodeA",)))._kernel_command()
        self.assertIn("journalctl -k -b --no-pager", without_sudo)
        self.assertIn("grep -Ei", without_sudo)
        self.assertIn("Fatal error during GPU init", without_sudo)
        self.assertNotRegex(without_sudo, r"journalctl[^|]*\s-n\s+[0-9]")

        with_sudo = Mi4xxNodeHealthCheck(
            FakePssh(hosts=("nodeA",)), use_sudo=True, readiness_timeout_seconds=0
        )._kernel_command()
        self.assertIn("sudo -n journalctl -k -b --no-pager", with_sudo)
        self.assertIn("grep -Ei", with_sudo)

    def test_station_mask_command_uses_sudo_when_configured(self):
        command = Mi4xxNodeHealthCheck(
            FakePssh(hosts=('nodeA',)), use_sudo=True, readiness_timeout_seconds=0
        ).build_station_mask_command()
        self.assertIn('sudo -n cat', command)

    def test_gpu_inventory_resolves_absolute_path_before_sudo(self):
        command = Mi4xxNodeHealthCheck(
            FakePssh(hosts=('nodeA',)), use_sudo=True, readiness_timeout_seconds=0
        ).build_gpu_inventory_command()

        self.assertIn('_cvs_amd_smi="$(command -v amd-smi)"', command)
        self.assertIn('case "$_cvs_amd_smi" in /*)', command)
        self.assertIn('sudo -n "$_cvs_amd_smi" list --json', command)

    def test_gpu_inventory_uses_resolved_path_without_sudo(self):
        command = Mi4xxNodeHealthCheck(
            FakePssh(hosts=('nodeA',)), use_sudo=False, readiness_timeout_seconds=0
        ).build_gpu_inventory_command()

        self.assertIn('_cvs_amd_smi="$(command -v amd-smi)"', command)
        self.assertIn('"$_cvs_amd_smi" list --json', command)
        self.assertNotIn('sudo -n "$_cvs_amd_smi"', command)

    def test_partial_station_is_rejected_by_strict_policy(self):
        check = self._check(FakePssh(hosts=("nodeA",)), reject_partial_stations=True)
        check.results = {"nodeA": {"status": "PASS", "errors": []}}
        check._exec_all = lambda _command: {
            "nodeA": "\n".join(
                ["0000:01:00.0 f0c0f0f0f0f0f0f0f0"] + [f"0000:{index + 1:02x}:00.0 {'f' * 18}" for index in range(1, 4)]
            )
        }
        check._evaluate_station_masks()
        self.assertEqual(check.results["nodeA"]["status"], "FAIL")
        self.assertTrue(any("partial IFoE station" in error for error in check.results["nodeA"]["errors"]))

    def test_half_station_mask_passes_by_default_and_counts_half_ports(self):
        # The programmed Helios-P mask: six full stations, six half stations.
        check = self._check(FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK))
        results = check.run()

        self.assertEqual(results["status"], "PASS")
        node = results["node_results"]["nodeA"]
        self.assertEqual(node["errors"], [])
        self.assertTrue(any("18/36 scale-up ports" in warning for warning in node["warnings"]))
        self.assertTrue(any("6 full, 6 half, 6 disabled of 18" in warning for warning in node["warnings"]))
        inventory = node["afm_port_inventory"]["0000:01:00.1"]
        self.assertEqual(inventory["expected_enabled_ports"], 18)
        self.assertEqual(inventory["enabled_station_up_ports"], 18)
        self.assertIn(12, inventory["mask_enabled_port_ids"])
        self.assertNotIn(13, inventory["mask_enabled_port_ids"])

    def test_per_bdf_expected_mask_accepts_gpu_and_ifoe_function_bdfs(self):
        # The mask is read per GPU (.0); afmctl names the same card by its IFoE function (.1).
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK),
            expected_station_masks={
                "0000:01:00.0": HELIOS_P_MASK,
                "0000:02:00.1": "f" * 18,
                "0000:03:00.1": HELIOS_P_MASK,
            },
        )
        results = check.run()

        errors = results["node_results"]["nodeA"]["errors"]
        mismatches = [error for error in errors if "does not match configured" in error]
        self.assertEqual(len(mismatches), 1)
        self.assertTrue(mismatches[0].startswith("0000:02:00.0:"))

    def test_lane_mask_that_splits_a_port_fails(self):
        check = self._check(FakePssh(hosts=("nodeA",)))
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": []}}
        check._exec_all = lambda _command: {
            "nodeA": "\n".join(f"0000:{index + 1:02x}:00.0 {'f' * 17 + '7'}" for index in range(4))
        }
        check._evaluate_station_masks()
        self.assertEqual(check.results["nodeA"]["status"], "FAIL")
        self.assertTrue(any("not port-aligned: 7" in error for error in check.results["nodeA"]["errors"]))

    def test_disabled_station_fails_when_disablement_is_not_allowed(self):
        check = self._check(FakePssh(hosts=("nodeA",)), allow_disabled_stations=False)
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": []}}
        check._exec_all = lambda _command: {
            "nodeA": "\n".join(f"0000:{index + 1:02x}:00.0 {'f' * 17 + '0'}" for index in range(4))
        }
        check._evaluate_station_masks()
        self.assertEqual(check.results["nodeA"]["status"], "FAIL")
        self.assertTrue(any("disabled IFoE station" in error for error in check.results["nodeA"]["errors"]))

    def test_half_station_3_passes_when_disabled_odd_port_is_down(self):
        # Port 13 is mask-disabled even when AFM reports it.
        check = self._check(FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK, down_ports_by_host={"nodeA": [13]}))
        results = check.run()

        self.assertEqual(results["status"], "PASS")
        inventory = results["node_results"]["nodeA"]["afm_port_inventory"]["0000:01:00.1"]
        self.assertIn(12, inventory["mask_enabled_port_ids"])
        self.assertNotIn(13, inventory["mask_enabled_port_ids"])
        self.assertEqual(inventory["enabled_station_up_ports"], 18)

    def test_half_station_with_no_up_port_fails_the_gate(self):
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK, down_ports_by_host={"nodeA": [12, 13]})
        )
        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        self.assertTrue(
            any(
                "half-enabled station 6 (mask nibble 3) needs its even port (lanes 0-1) UP; "
                "even port: 12 (DOWN); other port: 13 (DOWN)" in error
                for error in results["node_results"]["nodeA"]["errors"]
            )
        )

    def test_half_station_3_fails_when_even_port_down_and_odd_port_up(self):
        check = self._check(FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK, down_ports_by_host={"nodeA": [12]}))
        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        node = results["node_results"]["nodeA"]
        self.assertTrue(
            any(
                "half-enabled station 6 (mask nibble 3) needs its even port (lanes 0-1) UP; "
                "even port: 12 (DOWN); other port: 13 (UP)" in error
                for error in node["errors"]
            )
        )
        inventory = node["afm_port_inventory"]["0000:01:00.1"]
        self.assertNotIn(13, inventory["mask_enabled_port_ids"])

    def test_half_station_c_fails_when_odd_port_down_and_even_port_up(self):
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK_C, down_ports_by_host={"nodeA": [13]})
        )
        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        self.assertTrue(
            any(
                "half-enabled station 6 (mask nibble c) needs its odd port (lanes 2-3) UP; "
                "odd port: 13 (DOWN); other port: 12 (UP)" in error
                for error in results["node_results"]["nodeA"]["errors"]
            )
        )

    def test_half_station_c_passes_when_odd_port_up_and_even_port_down(self):
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK_C, down_ports_by_host={"nodeA": [12]})
        )
        results = check.run()

        self.assertEqual(results["status"], "PASS")
        node = results["node_results"]["nodeA"]
        self.assertEqual(node["errors"], [])
        inventory = node["afm_port_inventory"]["0000:01:00.1"]
        self.assertIn(13, inventory["mask_enabled_port_ids"])
        self.assertNotIn(12, inventory["mask_enabled_port_ids"])
        self.assertEqual(inventory["enabled_station_up_ports"], 18)

    def test_half_station_fails_when_afm_omits_enabled_port(self):
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK, absent_ports_by_host={"nodeA": [12]})
        )
        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        self.assertTrue(
            any(
                "even port: not reported by AFM; other port: 13 (UP)" in error
                for error in results["node_results"]["nodeA"]["errors"]
            )
        )

    def test_half_station_passes_when_afm_omits_disabled_port(self):
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK, absent_ports_by_host={"nodeA": [13]})
        )
        results = check.run()

        self.assertEqual(results["status"], "PASS")
        node = results["node_results"]["nodeA"]
        self.assertEqual(node["errors"], [])
        inventory = node["afm_port_inventory"]["0000:01:00.1"]
        self.assertIn(12, inventory["mask_enabled_port_ids"])

    def test_full_station_still_requires_both_ports_up(self):
        check = self._check(FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK, down_ports_by_host={"nodeA": [6]}))
        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        self.assertTrue(
            any(
                "enabled station 3 has non-UP port(s): 6 (DOWN)" in error
                for error in results["node_results"]["nodeA"]["errors"]
            )
        )

    def test_disabled_station_ports_are_ignored(self):
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=HELIOS_P_MASK, down_ports_by_host={"nodeA": [0, 1]})
        )
        results = check.run()

        self.assertEqual(results["status"], "PASS")
        node = results["node_results"]["nodeA"]
        self.assertEqual(node["errors"], [])
        inventory = node["afm_port_inventory"]["0000:01:00.1"]
        self.assertNotIn(0, inventory["mask_enabled_port_ids"])
        self.assertNotIn(1, inventory["mask_enabled_port_ids"])

    def test_split_half_station_ports_uses_port_parity(self):
        from cvs.lib.preflight.scaleup_fabric import _describe_ports, _split_half_station_ports

        ports = [{"port": 12}, {"port": 13}]
        enabled, disabled = _split_half_station_ports("3", ports)
        self.assertEqual([port["port"] for port in enabled], [12])
        self.assertEqual([port["port"] for port in disabled], [13])
        enabled, disabled = _split_half_station_ports("c", ports)
        self.assertEqual([port["port"] for port in enabled], [13])
        self.assertEqual([port["port"] for port in disabled], [12])
        self.assertEqual(_describe_ports([]), "")
        self.assertEqual(
            _describe_ports([{"port": 13, "state": "UP"}, {"port": 12, "state": "DOWN"}]), "12 (DOWN), 13 (UP)"
        )

    def test_all_dark_station_mask_fails_by_default(self):
        check = self._check(FakePssh(hosts=("nodeA",)))
        check.results = {"nodeA": {"status": "PASS", "errors": []}}
        check._exec_all = lambda _command: {
            "nodeA": "\n".join(f"0000:{index + 1:02x}:00.0 {'0' * 18}" for index in range(4))
        }
        check._evaluate_station_masks()
        self.assertEqual(check.results["nodeA"]["status"], "FAIL")
        self.assertTrue(any("below min_up_ports_per_gpu" in error for error in check.results["nodeA"]["errors"]))

    def test_partial_station_mask_passes_with_degraded_warning(self):
        check = self._check(FakePssh(hosts=("nodeA",)))
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": []}}
        # One enabled station out of 18 -> fit, but degraded.
        check._exec_all = lambda _command: {
            "nodeA": "\n".join(f"0000:{index + 1:02x}:00.0 {'f' + '0' * 17}" for index in range(4))
        }
        check._evaluate_station_masks()
        result = check.results["nodeA"]
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["errors"], [])
        self.assertTrue(result["warnings"])
        self.assertTrue(any("reduced" in warning for warning in result["warnings"]))
        self.assertTrue(any("2/36 scale-up ports" in warning for warning in result["warnings"]))

    def test_fully_enabled_station_mask_has_no_warning(self):
        check = self._check(FakePssh(hosts=("nodeA",)))
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": []}}
        check._exec_all = lambda _command: {
            "nodeA": "\n".join(f"0000:{index + 1:02x}:00.0 {'f' * 18}" for index in range(4))
        }
        check._evaluate_station_masks()
        result = check.results["nodeA"]
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["warnings"], [])

    def test_uniform_station_mask_policy_is_per_node_not_cluster_wide(self):
        mask_a = "f" * 18
        mask_b = "0" * 17 + "f"
        check = self._check(
            FakePssh(hosts=("nodeA", "nodeB")), require_uniform_station_mask=True, min_up_ports_per_gpu=0
        )
        check.results = {
            "nodeA": {"status": "PASS", "errors": [], "warnings": []},
            "nodeB": {"status": "PASS", "errors": [], "warnings": []},
        }
        check._exec_all = lambda _command: {
            "nodeA": "\n".join(f"0000:{index + 1:02x}:00.0 {mask_a}" for index in range(4)),
            "nodeB": "\n".join(f"0000:{index + 1:02x}:00.0 {mask_b}" for index in range(4)),
        }
        check._evaluate_station_masks()
        self.assertEqual(check.results["nodeA"]["status"], "PASS")
        self.assertEqual(check.results["nodeB"]["status"], "PASS")
        self.assertFalse(any("not uniform" in error for error in check.results["nodeA"]["errors"]))
        self.assertFalse(any("not uniform" in error for error in check.results["nodeB"]["errors"]))

    def test_uniform_station_mask_policy_fails_non_uniform_gpus_on_one_node(self):
        check = self._check(
            FakePssh(hosts=("nodeA", "nodeB")), require_uniform_station_mask=True, min_up_ports_per_gpu=0
        )
        check.results = {
            "nodeA": {"status": "PASS", "errors": [], "warnings": []},
            "nodeB": {"status": "PASS", "errors": [], "warnings": []},
        }
        uniform = "f" * 18
        check._exec_all = lambda _command: {
            "nodeA": "\n".join(
                [
                    f"0000:01:00.0 {uniform}",
                    f"0000:02:00.0 {'f' + '0' * 17}",
                    f"0000:03:00.0 {uniform}",
                    f"0000:04:00.0 {uniform}",
                ]
            ),
            "nodeB": "\n".join(f"0000:{index + 1:02x}:00.0 {uniform}" for index in range(4)),
        }
        check._evaluate_station_masks()
        self.assertEqual(check.results["nodeA"]["status"], "FAIL")
        self.assertTrue(
            any("not uniform across GPUs on this node" in error for error in check.results["nodeA"]["errors"])
        )
        self.assertEqual(check.results["nodeB"]["status"], "PASS")

    def test_run_reports_warned_nodes_for_partial_fabric(self):
        check = self._check(FakePssh(hosts=("nodeA",), station_mask="fff000000fff000000"))
        results = check.run()

        self.assertEqual(results["status"], "PASS")
        self.assertEqual(results["warned_nodes"], ["nodeA"])
        self.assertTrue(results["node_results"]["nodeA"]["warnings"])

    def test_diagnostic_profile_admits_all_dark_station_mask_but_warns(self):
        check = self._check(FakePssh(hosts=("nodeA",)), min_up_ports_per_gpu=0)
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": []}}
        check._exec_all = lambda _command: {
            "nodeA": "\n".join(f"0000:{index + 1:02x}:00.0 {'0' * 18}" for index in range(4))
        }
        check._evaluate_station_masks()
        self.assertEqual(check.results["nodeA"]["status"], "PASS")
        self.assertEqual(check.results["nodeA"]["errors"], [])
        # Even a diagnostic admit must surface the degraded signal, never pass silently.
        self.assertTrue(check.results["nodeA"]["warnings"])
        self.assertTrue(any("0/36 scale-up ports" in warning for warning in check.results["nodeA"]["warnings"]))

    def test_run_excludes_failed_node_from_warned_nodes(self):
        # A partial mask raises a warning, but a down enabled-station port makes the
        # node FAIL in a later phase. run() must not advertise it as degraded-but-fit:
        # the returned warned_nodes list is the production contract, asserted directly
        # so that removing the status guard in run() would fail this test.
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask="fff000000fff000000", down_ports_by_host={"nodeA": [0]})
        )
        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["node_results"]["nodeA"]["status"], "FAIL")
        self.assertTrue(results["node_results"]["nodeA"]["warnings"])
        self.assertEqual(results["warned_nodes"], [])

    def test_unpublished_station_mask_is_a_notice_not_a_degraded_warning(self):
        # Sideband AIFM programs the fabric without the host driver, so the
        # bitmap stays empty on a perfectly healthy tray.  It is recorded as a
        # notice: the warning channel means "reduced scale-up throughput", and
        # an invisible mask is no evidence of that.
        check = self._check(FakePssh(hosts=("nodeA",)), expected_gpus_per_node=1)
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": [], "notices": []}}
        check._exec_all = lambda _command: {"nodeA": "0000:01:00.0 \n"}

        check._evaluate_station_masks()

        result = check.results["nodeA"]
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["warnings"], [])
        self.assertEqual(result["unpublished_station_masks"], ["0000:01:00.0"])
        self.assertTrue(any("not published" in notice for notice in result["notices"]))

    def test_healthy_sideband_tray_is_not_reported_as_a_degraded_fabric(self):
        # The warning channel drives three consumers that all say "degraded
        # fabric, reduced throughput": the log banner, the HTML banner and the
        # Run Deck summary.  A tray with every port UP must reach none of them.
        from cvs.lib.preflight import rundeck

        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=None, agent_running=False),
            aifm_mode="sideband",
        )
        results = check.run()

        self.assertEqual(results["status"], "PASS")
        self.assertEqual(results["warned_nodes"], [])

        generator = PreflightReportGenerator(MagicMock(), {"node_health": results}, {})
        summary = generator._summarize_node_health_results(results)
        html_report = generator._generate_node_health_html(results)

        self.assertNotIn("degraded", summary["summary"].lower())
        self.assertNotIn("DEGRADED IFoE FABRIC", html_report)
        self.assertIn("not published", html_report)

        deck_summary = rundeck._health_records({rundeck.NODE_HEALTH: results}, ["nodeA"])
        rendered = str(deck_summary)
        self.assertNotIn("degraded fabric", rendered)
        self.assertIn("not published", rendered)

    def test_unpublished_mask_with_ports_down_raises_the_degraded_fabric_warning(self):
        # Clearing min_up_ports_per_gpu is not a full fabric. Without this the
        # no-mask path is the only one that cannot report measured degradation:
        # a tray with 2 of 36 ports UP passed silently.
        check = self._check(
            FakePssh(
                hosts=("nodeA",),
                station_mask=None,
                agent_running=False,
                down_ports_by_host={"nodeA": range(2, 36)},
            ),
            aifm_mode="sideband",
        )

        results = check.run()
        node = results["node_results"]["nodeA"]

        self.assertEqual(results["status"], "PASS")
        self.assertEqual(node["errors"], [])
        self.assertEqual(results["warned_nodes"], ["nodeA"])
        self.assertTrue(any("2/36 IFoE ports UP" in warning for warning in node["warnings"]))
        self.assertTrue(any("throughput is reduced" in warning for warning in node["warnings"]))

    def test_full_fabric_without_a_mask_raises_no_degraded_warning(self):
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=None, agent_running=False),
            aifm_mode="sideband",
        )

        results = check.run()

        self.assertEqual(results["status"], "PASS")
        self.assertEqual(results["node_results"]["nodeA"]["warnings"], [])
        self.assertEqual(results["warned_nodes"], [])

    def test_unreadable_mask_is_never_described_as_unpublished(self):
        # The port phase sees only "mask is None", which is also true when the
        # read failed. Saying the mask was never published then contradicts the
        # read error raised for the same GPU a phase earlier.
        check = self._check(FakePssh(hosts=("nodeA",), down_ports_by_host={"nodeA": range(2, 36)}))
        check.results = {
            "nodeA": {
                "status": "PASS",
                "errors": [],
                "warnings": [],
                "notices": [],
                "station_masks": {},
                "unreadable_station_masks": ["0000:01:00.0"],
                "afm_devices": [{"bdf": "0000:01:00.1"}],
            }
        }
        check._exec_commands_by_host = lambda commands: {
            "nodeA": json.dumps(_port_inventory(["0000:01:00.1"], down_ports=set(range(2, 36))))
        }

        check._cross_check_port_inventory()

        messages = check.results["nodeA"]["errors"] + check.results["nodeA"]["warnings"]
        self.assertTrue(any("the station mask could not be read" in message for message in messages))
        self.assertFalse(any("published" in message for message in messages))

    def test_notice_does_not_claim_admission_on_a_rejected_node(self):
        # Notices are shown on FAIL rows too, which is where an operator most
        # wants them, so the text must describe how ports are judged rather
        # than assert the node was taken.
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=None, agent_running=False, phase_by_host={"nodeA": "PROVIDER"}),
            aifm_mode="sideband",
        )

        results = check.run()
        node = results["node_results"]["nodeA"]

        self.assertEqual(node["status"], "FAIL")
        notice = node["notices"][0]
        self.assertIn("judged on measured AFM port state", notice)
        self.assertNotIn("admitted", notice)

        html_report = PreflightReportGenerator(MagicMock(), {"node_health": results}, {})._generate_node_health_html(
            results
        )
        self.assertIn("judged on measured AFM port state", html_report)
        self.assertNotIn("are admitted on", html_report)

    def test_unreadable_mask_advice_matches_whether_the_reader_uses_sudo(self):
        # parse_station_masks cannot know how the reader was invoked, so the
        # advice is attached by the caller. Naming sudo when the reader is a
        # plain cat sends the operator after a setting that is not in play.
        for use_sudo, expected, absent in (
            (True, "passwordless sudo", "read permission"),
            (False, "read permission", "passwordless sudo"),
        ):
            with self.subTest(use_sudo=use_sudo):
                check = self._check(FakePssh(hosts=("nodeA",)), expected_gpus_per_node=1)
                check.use_sudo = use_sudo
                check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": [], "notices": []}}
                check._exec_all = lambda _command: {"nodeA": "0000:01:00.0 <unreadable>\n"}

                check._evaluate_station_masks()

                errors = " ".join(check.results["nodeA"]["errors"])
                self.assertIn(expected, errors)
                self.assertNotIn(absent, errors)

    def test_unreadable_mask_does_not_also_claim_the_gpu_is_missing(self):
        # An unreadable GPU still exposes UALink. Counting it as absent produced
        # "found 0" alongside the per-GPU read errors -- the coverage line
        # denying what the errors above it assert.
        check = self._check(FakePssh(hosts=("nodeA",)), expected_gpus_per_node=2)
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": [], "notices": []}}
        check._exec_all = lambda _command: {"nodeA": "0000:01:00.0 <unreadable>\n0000:02:00.0 <unreadable>\n"}

        check._evaluate_station_masks()

        errors = check.results["nodeA"]["errors"]
        self.assertTrue(any("could not be read" in error for error in errors))
        self.assertFalse(any("exposing a UALink station mask" in error for error in errors))

    def test_report_does_not_call_an_unreadable_mask_unpublished(self):
        results = {
            "status": "FAIL",
            "fabric_checks": True,
            "failed_nodes": ["nodeA"],
            "warned_nodes": [],
            "vpod_membership": {"status": "PASS", "vpod_accelerators": [0], "errors": []},
            "coverage": {"missing_nodes": []},
            "node_results": {
                "nodeA": {
                    "status": "FAIL",
                    "errors": ["could not be read"],
                    "warnings": [],
                    "notices": [],
                    "gpu_inventory": [],
                    "afm_devices": [],
                    "station_masks": {},
                    "unpublished_station_masks": [],
                    "unreadable_station_masks": ["0000:01:00.0"],
                    "afm_port_inventory": {"0000:01:00.1": {"up_ports": 36, "station_mask": None}},
                }
            },
        }

        html_report = PreflightReportGenerator(MagicMock(), {"node_health": results}, {})._generate_node_health_html(
            results
        )

        self.assertIn("0000:01:00.0: unreadable", html_report)
        self.assertIn("station mask unavailable", html_report)
        self.assertNotIn("no published station mask", html_report)

    def test_unreadable_station_mask_fails_instead_of_passing_as_unpublished(self):
        # A read that fails (no passwordless sudo, sysfs I/O error) yields an
        # empty value just like an unpublished mask.  Treating it as unpublished
        # would admit the node on port state alone and silently drop the whole
        # station policy, so the probe reports the two differently.
        check = self._check(FakePssh(hosts=("nodeA",)), expected_gpus_per_node=1)
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": [], "notices": []}}
        check._exec_all = lambda _command: {"nodeA": "0000:01:00.0 <unreadable>\n"}

        check._evaluate_station_masks()

        result = check.results["nodeA"]
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["unpublished_station_masks"], [])
        self.assertEqual(result["unreadable_station_masks"], ["0000:01:00.0"])
        self.assertEqual(result["notices"], [])
        self.assertTrue(any("could not be read" in error for error in result["errors"]))

    def test_unpublished_mask_fails_when_the_operator_pinned_a_mask_policy(self):
        # Admitting on port state drops every mask-based rule. A pinned
        # expected mask is an explicit operator requirement, so silently
        # ignoring it would hand back a pass the config did not ask for.
        for kwargs, expected in (
            ({"expected_station_masks": {"0000:01:00.0": "f" * 18}}, "expected_station_masks"),
            ({"require_uniform_station_mask": True}, "require_uniform_station_mask"),
            ({"allow_disabled_stations": False}, "allow_disabled_stations"),
        ):
            with self.subTest(policy=expected):
                check = self._check(FakePssh(hosts=("nodeA",)), expected_gpus_per_node=1, **kwargs)
                check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": []}}
                check._exec_all = lambda _command: {"nodeA": "0000:01:00.0 \n"}

                check._evaluate_station_masks()

                result = check.results["nodeA"]
                self.assertEqual(result["status"], "FAIL")
                self.assertTrue(any(expected in error for error in result["errors"]))

    def test_unpublished_mask_passes_when_only_default_mask_policy_applies(self):
        # The permissive defaults are not an operator requirement, so an
        # unpublished mask must not fail on their account.
        check = self._check(FakePssh(hosts=("nodeA",)), expected_gpus_per_node=1)
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": []}}
        check._exec_all = lambda _command: {"nodeA": "0000:01:00.0 \n"}

        check._evaluate_station_masks()

        self.assertEqual(check.results["nodeA"]["status"], "PASS")
        self.assertEqual(check.results["nodeA"]["errors"], [])

    def test_station_mask_published_for_only_some_gpus_fails(self):
        # Half the GPUs reporting a mask and half reporting nothing is
        # inconsistent driver state that no port reading can reconcile.
        check = self._check(FakePssh(hosts=("nodeA",)), expected_gpus_per_node=2)
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": []}}
        check._exec_all = lambda _command: {"nodeA": "0000:01:00.0 " + "f" * 18 + "\n0000:02:00.0 \n"}

        check._evaluate_station_masks()

        result = check.results["nodeA"]
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(any("missing for 0000:02:00.0" in error for error in result["errors"]))

    def test_no_gpu_exposing_ualink_still_fails_the_station_phase(self):
        # Distinct from an unpublished mask: nothing exposes the attribute at
        # all, so there is no scale-up fabric to admit.
        check = self._check(FakePssh(hosts=("nodeA",)))
        check.results = {"nodeA": {"status": "PASS", "errors": [], "warnings": []}}
        check._exec_all = lambda _command: {"nodeA": ""}

        check._evaluate_station_masks()

        result = check.results["nodeA"]
        self.assertEqual(result["status"], "FAIL")
        self.assertTrue(any("returned no records" in error for error in result["errors"]))
        self.assertTrue(any("found 0" in error for error in result["errors"]))

    def test_unpublished_mask_admits_a_healthy_sideband_tray_on_afm_port_state(self):
        # The AIMVT-579 scenario end to end: ports are UP at the AFM, the host
        # agent is absent by design, and the driver publishes no bitmap.  The
        # tray is healthy and must be admitted.
        phdl = FakePssh(hosts=("nodeA",), station_mask=None, agent_running=False)
        check = self._check(phdl, aifm_mode="sideband")

        results = check.run()

        result = results["node_results"]["nodeA"]
        self.assertEqual(results["status"], "PASS")
        self.assertEqual(result["errors"], [])
        # afmctl show port must actually have been issued, against the BDFs the
        # AFM device inventory reported rather than the (absent) masks.
        port_commands = [command for command in phdl.commands if "show port" in command]
        self.assertEqual(len(port_commands), 1)
        for index in range(4):
            self.assertIn(f"0000:{index + 1:02x}:00.1", port_commands[0])
        self.assertEqual(len(result["afm_port_inventory"]), 4)
        self.assertIsNone(result["afm_port_inventory"]["0000:01:00.1"]["station_mask"])
        self.assertEqual(result["afm_port_inventory"]["0000:01:00.1"]["up_ports"], 36)

    def test_unpublished_mask_leaves_the_l2_ping_port_set_unrestricted(self):
        # _admitted_ifoe_ports narrows the L2 ping to the ports node health
        # admitted from the station policy.  With no mask there is no such
        # subset, so the BDF must be absent from the map: publishing an empty
        # port list instead would silently turn the ping gate into a no-op.
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=None, agent_running=False),
            aifm_mode="sideband",
        )

        results = check.run()

        from cvs.tests.preflight import preflight_checks

        inventory = results["node_results"]["nodeA"]["afm_port_inventory"]["0000:01:00.1"]
        self.assertNotIn("mask_enabled_port_ids", inventory)

        previous_results = dict(preflight_checks.preflight_results)
        try:
            preflight_checks.preflight_results["node_health"] = results
            self.assertEqual(preflight_checks._node_health_admitted_port_ids(), {})
        finally:
            preflight_checks.preflight_results.clear()
            preflight_checks.preflight_results.update(previous_results)

    def test_report_names_an_unpublished_mask_instead_of_printing_none(self):
        # The fabric table quotes "<enabled>/<expected> mask-enabled UP".  With
        # no mask there is no expected count, and the caption must not claim a
        # mask-enabled subset it does not have.
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=None, agent_running=False),
            aifm_mode="sideband",
        )
        results = check.run()

        generator = PreflightReportGenerator(MagicMock(), {"node_health": results}, {})
        html_report = generator._generate_node_health_html(results)

        self.assertIn("0000:01:00.0: not published", html_report)
        self.assertIn("0000:01:00.1: 36 UP (no published station mask)", html_report)
        self.assertNotIn("mask-enabled UP", html_report)
        self.assertNotIn("/None", html_report)

    def test_no_port_bdfs_does_not_invent_an_empty_afmctl_output_error(self):
        # Observed on a node with no afmctl: with neither a mask nor an AFM
        # device list there is nothing to ask afmctl for, and CVS used to
        # report "Empty afmctl show port output" for a command it never ran --
        # the last of the seven lines in the AIMVT-579 log.
        check = self._check(FakePssh(hosts=("nodeA",)))
        check.results = {
            "nodeA": {"status": "PASS", "errors": [], "warnings": [], "station_masks": {}, "afm_devices": []}
        }
        issued = []
        check._exec_commands_by_host = lambda commands: (issued.append(commands), {"nodeA": ""})[1]

        check._cross_check_port_inventory()

        self.assertEqual(issued, [{"nodeA": "true"}])
        self.assertEqual(check.results["nodeA"]["errors"], [])
        self.assertEqual(check.results["nodeA"]["afm_port_inventory"], {})

    def test_unpublished_mask_still_fails_when_the_afm_fabric_is_not_active(self):
        # The guarantee PR #629 added must survive: a fabric that is not
        # provisioned is rejected.  With no mask to judge, the AFM device phase
        # is what carries it.
        check = self._check(
            FakePssh(hosts=("nodeA",), station_mask=None, phase_by_host={"nodeA": "PROVIDER"}),
            aifm_mode="sideband",
        )

        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        self.assertTrue(
            any("config_phase is PROVIDER" in error for error in results["node_results"]["nodeA"]["errors"])
        )

    def test_unpublished_mask_fails_a_tray_whose_ports_are_down(self):
        # Falling back to port state must still be a gate, not a free pass.
        check = self._check(
            FakePssh(
                hosts=("nodeA",),
                station_mask=None,
                down_ports_by_host={"nodeA": range(36)},
            ),
            aifm_mode="sideband",
        )

        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        self.assertTrue(
            any(
                "0 UP IFoE port(s) is below min_up_ports_per_gpu=2 (no station mask is published)" in error
                for error in results["node_results"]["nodeA"]["errors"]
            )
        )

    def test_sideband_mode_skips_the_host_agent_probe_entirely(self):
        phdl = FakePssh(hosts=("nodeA",), agent_running=False)
        check = self._check(phdl, aifm_mode="sideband")

        results = check.run()

        self.assertEqual(results["status"], "PASS")
        self.assertEqual(results["aifm_mode"], "sideband")
        self.assertNotIn("pgrep -af", "\n".join(phdl.commands))

    def test_inband_mode_still_fails_a_node_with_no_agent(self):
        check = self._check(FakePssh(hosts=("nodeA",), agent_running=False))

        results = check.run()

        self.assertEqual(results["status"], "FAIL")
        self.assertEqual(results["aifm_mode"], "inband")
        self.assertTrue(
            any("'inb-node-agent' is not running" in error for error in results["node_results"]["nodeA"]["errors"])
        )

    def test_unknown_aifm_mode_is_rejected_rather_than_silently_defaulted(self):
        with self.assertRaises(ValueError) as caught:
            self._check(FakePssh(hosts=("nodeA",)), aifm_mode="side-band")
        self.assertIn("Unsupported aifm_mode", str(caught.exception))

    def test_station_mask_probe_reads_the_alternate_attribute_spelling(self):
        # Some amdgpu releases expose ualink/station_lane_en_bitmap and leave
        # ualink/stations/ empty; the node must not read as having no fabric.
        phdl = FakePssh(hosts=("nodeA",), mask_attribute="station_lane_en_bitmap")
        check = self._check(phdl)

        results = check.run()

        self.assertEqual(results["status"], "PASS")
        self.assertEqual(len(results["node_results"]["nodeA"]["station_masks"]), 4)

    @unittest.skipIf(shutil.which("sh") is None, "POSIX shell unavailable")
    def test_station_mask_probe_executed_against_a_replica_sysfs_tree(self):
        # The attribute-name fallback and the partition filter live entirely in
        # shell text, so asserting on substrings would not catch a syntax or
        # quoting error. Run the real command against a replica of the layout
        # observed on a HeliosR node and read what it actually emits.
        command = self._check(FakePssh(hosts=("nodeA",))).build_station_mask_command()
        with tempfile.TemporaryDirectory() as root:

            def link_card(card, device):
                os.makedirs(os.path.join(root, "drm", card))
                os.symlink(os.path.join(root, "devices", device), os.path.join(root, "drm", card, "device"))

            # A display adapter: a real BDF, but no UALink at all.
            os.makedirs(os.path.join(root, "devices", "0000:08:00.0"))
            link_card("card0", "0000:08:00.0")

            # The GPU package, on a driver that names the attribute
            # station_lane_en_bitmap and leaves stations/ empty and the value unset.
            ualink = os.path.join(root, "devices", "0001:01:00.0", "ualink")
            os.makedirs(os.path.join(ualink, "stations"))
            with open(os.path.join(ualink, "station_lane_en_bitmap"), "w", encoding="utf-8"):
                pass
            link_card("card1", "0001:01:00.0")

            # Partition DRM nodes, which resolve to amdgpu_xcp_N rather than a BDF.
            for index in range(7):
                os.makedirs(os.path.join(root, "devices", f"amdgpu_xcp_{index}", "ualink"))
                link_card(f"card{index + 2}", f"amdgpu_xcp_{index}")

            # A second GPU on a driver using the stations/lane_en_bitmap spelling.
            legacy = os.path.join(root, "devices", "0002:01:00.0", "ualink", "stations")
            os.makedirs(legacy)
            with open(os.path.join(legacy, "lane_en_bitmap"), "w", encoding="utf-8") as handle:
                handle.write("000fff333000fff333\n")
            link_card("card9", "0002:01:00.0")

            # A third GPU whose attribute exists but cannot be read. A directory
            # makes the reader exit non-zero for any uid, where a mode-000 file
            # would still be readable by root.
            os.makedirs(os.path.join(root, "devices", "0003:01:00.0", "ualink", "station_lane_en_bitmap"))
            link_card("card10", "0003:01:00.0")

            replica = command.replace("/sys/class/drm/card", os.path.join(root, "drm", "card"))
            completed = subprocess.run(["sh", "-c", replica], capture_output=True, text=True, check=True)

        masks, unpublished, unreadable, errors = parse_station_masks(completed.stdout)
        self.assertEqual(errors, [])
        # The display adapter and all seven partition nodes are filtered out.
        self.assertEqual(unpublished, ["0001:01:00.0"])
        self.assertEqual(masks, {"0002:01:00.0": "000fff333000fff333"})
        # An unreadable attribute is its own category, not a third unpublished mask.
        self.assertEqual(unreadable, ["0003:01:00.0"])

    def test_masked_station_links_do_not_fail_the_gate(self):
        # ``afmctl`` may report a physical LINK_UP on a deliberately masked
        # station.  Only the ports belonging to ``f`` stations are admitted.
        check = self._check(FakePssh(hosts=("nodeA",), station_mask='fff000000fff000000'))
        results = check.run()

        self.assertEqual(results['status'], 'PASS')
        inventory = results['node_results']['nodeA']['afm_port_inventory']['0000:01:00.1']
        self.assertEqual(inventory['expected_enabled_ports'], 12)
        self.assertEqual(inventory['enabled_station_up_ports'], 12)
        self.assertEqual(inventory['up_ports'], 36)

    def test_down_port_in_mask_enabled_station_fails_the_gate(self):
        check = self._check(
            FakePssh(
                hosts=("nodeA",),
                station_mask='fff000000fff000000',
                down_ports_by_host={"nodeA": [0]},
            )
        )
        results = check.run()

        self.assertEqual(results['status'], 'FAIL')
        self.assertTrue(
            any(
                'enabled station 0 has non-UP port(s): 0 (DOWN)' in error
                for error in results['node_results']['nodeA']['errors']
            )
        )

    def test_port_inventory_is_batched_once_per_node(self):
        class BatchedPortPssh:
            reachable_hosts = ['nodeA', 'nodeB']

            def __init__(self):
                self.command_lists = []

            def exec_cmd_list(self, commands, **_kwargs):
                self.command_lists.append(commands)
                results = {}
                for host, command in zip(self.reachable_hosts, commands):
                    match = re.search(r"-b\s+([0-9a-f:.,]+)", command)
                    bdfs = match.group(1).split(',') if match else []
                    results[host] = json.dumps(_port_inventory(bdfs))
                return results

        phdl = BatchedPortPssh()
        check = Mi4xxNodeHealthCheck(_make_orch(phdl), use_sudo=False, readiness_timeout_seconds=0)
        masks = {f'0000:{index + 1:02x}:00.0': 'f' * 18 for index in range(4)}
        check.results = {
            host: {
                'status': 'PASS',
                'errors': [],
                'station_masks': dict(masks),
            }
            for host in phdl.reachable_hosts
        }

        check._cross_check_port_inventory()

        self.assertEqual(len(phdl.command_lists), 1)
        self.assertEqual(len(phdl.command_lists[0]), 2)
        for command in phdl.command_lists[0]:
            self.assertIn('-b 0000:01:00.1,0000:02:00.1,0000:03:00.1,0000:04:00.1 --json', command)
        for host in phdl.reachable_hosts:
            self.assertEqual(check.results[host]['status'], 'PASS')
            self.assertEqual(len(check.results[host]['afm_port_inventory']), 4)


class TestNodeHealthConfigContract(unittest.TestCase):
    def test_schema_accepts_documentation_pseudo_fields_without_allowing_typos(self):
        config = PreflightConfigFile.model_validate(
            {
                "_comment": "Preflight settings",
                "node_check": {
                    "_comment": "Node checks",
                    "_example_gpus_per_node": 8,
                    "enabled": True,
                    "gpus_per_node": 4,
                    "expected_rocm_version": "7.15.0",
                },
                "connectivity_check": {
                    "ifoe": {
                        "_comment": "IFoE checks",
                        "l2ping": {
                            "_comment_enabled": "Enable strict L2 validation",
                            "enabled": True,
                        },
                    }
                },
            }
        )

        self.assertEqual(config.node_check.gpus_per_node, 4)
        self.assertTrue(config.connectivity_check.ifoe.l2ping.enabled)
        self.assertNotIn("_comment", config.node_check.model_extra or {})

        with self.assertRaises(ValidationError):
            PreflightConfigFile.model_validate(
                {
                    "node_check": {
                        "enabled": True,
                        "gpus_per_nod": 4,
                    }
                }
            )

    def test_schema_accepts_only_the_three_customer_facing_options(self):
        config = PreflightConfigFile.model_validate(
            {
                "node_check": {
                    "enabled": True,
                    "gpus_per_node": 4,
                    "expected_rocm_version": "7.15.0",
                },
                "connectivity_check": {
                    "ifoe": {
                        "fabric_checks": True,
                    }
                },
            }
        )

        self.assertTrue(config.node_check.enabled)
        self.assertEqual(config.node_check.gpus_per_node, 4)
        self.assertEqual(config.node_check.expected_rocm_version, "7.15.0")
        self.assertTrue(config.connectivity_check.ifoe.fabric_checks)

    def test_schema_accepts_station_policy_knobs(self):
        config = PreflightConfigFile.model_validate(
            {
                "node_check": {
                    "enabled": True,
                    "min_up_ports_per_gpu": 1,
                },
                "connectivity_check": {
                    "ifoe": {
                        "fabric_checks": True,
                        "reject_partial_stations": False,
                        "allow_disabled_stations": False,
                        "require_uniform_station_mask": True,
                        "agent_process_name": "custom-agent",
                        "aifm_mode": "sideband",
                        "expected_station_masks": {"0000:01:00.1": "f" * 18},
                    }
                },
            }
        )

        self.assertFalse(PreflightConfigFile.model_validate({}).connectivity_check.ifoe.reject_partial_stations)
        self.assertEqual(config.node_check.min_up_ports_per_gpu, 1)
        ifoe = config.connectivity_check.ifoe
        self.assertFalse(ifoe.reject_partial_stations)
        self.assertFalse(ifoe.allow_disabled_stations)
        self.assertTrue(ifoe.require_uniform_station_mask)
        self.assertEqual(ifoe.agent_process_name, "custom-agent")
        self.assertEqual(ifoe.aifm_mode, "sideband")
        self.assertEqual(ifoe.expected_station_masks["0000:01:00.1"], "f" * 18)

        with self.assertRaises(ValidationError):
            PreflightConfigFile.model_validate(
                {
                    "node_check": {
                        "enabled": True,
                        "gpus_per_node": 4,
                        "failure_mode": "report",
                    }
                }
            )

        with self.assertRaises(ValidationError):
            PreflightConfigFile.model_validate(
                {
                    "node_health": {
                        "enabled": True,
                        "gpus_per_node": 4,
                        "fabric_checks": True,
                    }
                }
            )

    def test_preflight_entrypoint_wires_the_new_shape(self):
        from cvs.tests.preflight import preflight_checks

        phdl = MagicMock()
        phdl.reachable_hosts = ["nodeA"]
        config = {
            "node_check": {
                "enabled": True,
                "gpus_per_node": 8,
                "expected_rocm_version": "7.15.0",
            },
            "connectivity_check": {
                "ifoe": {
                    "fabric_checks": False,
                }
            },
        }
        cluster = {"node_dict": {"nodeA": {}}}
        checker_results = {
            "status": "PASS",
            "fabric_checks": False,
            "node_results": {"nodeA": {"status": "PASS", "errors": []}},
            "failed_nodes": [],
            "vpod_membership": {"status": "SKIPPED", "errors": []},
            "errors": [],
        }

        previous_results = dict(preflight_checks.preflight_results)
        try:
            with (
                patch.object(preflight_checks, "NodeHealthCheck") as checker_cls,
                patch.object(preflight_checks, "preflight_update_test_result"),
            ):
                checker_cls.return_value.run.return_value = checker_results
                preflight_checks.test_node_health(phdl, config, cluster)

            kwargs = checker_cls.call_args.kwargs
            self.assertEqual(kwargs["expected_gpus_per_node"], 8)
            self.assertFalse(kwargs["fabric_checks"])
            self.assertEqual(preflight_checks.preflight_results["node_health"]["status"], "PASS")
        finally:
            preflight_checks.preflight_results.clear()
            preflight_checks.preflight_results.update(previous_results)

    def test_sideband_aifm_mode_reaches_the_check_from_config(self):
        # Without this, dropping 'aifm_mode' from the station-policy key set
        # would leave the knob silently inert: every other test still passes
        # while a sideband cluster goes back to failing on the absent agent.
        from cvs.tests.preflight import preflight_checks

        config = {
            "node_check": {"enabled": True},
            "connectivity_check": {"ifoe": {"fabric_checks": True, "aifm_mode": "sideband"}},
        }

        kwargs = preflight_checks._node_health_station_policy_kwargs(config, fabric_checks=True)

        self.assertEqual(kwargs["aifm_mode"], "sideband")
        self.assertEqual(NodeHealthCheck(_make_orch(FakePssh()), **kwargs).aifm_mode, "sideband")

    def test_aifm_mode_defaults_to_inband_when_config_omits_it(self):
        from cvs.tests.preflight import preflight_checks

        config = {"node_check": {"enabled": True}, "connectivity_check": {"ifoe": {"fabric_checks": True}}}

        kwargs = preflight_checks._node_health_station_policy_kwargs(config, fabric_checks=True)

        self.assertNotIn("aifm_mode", kwargs)
        self.assertEqual(NodeHealthCheck(_make_orch(FakePssh()), **kwargs).aifm_mode, "inband")

    def test_node_health_accepts_station_policy_from_node_check_and_ifoe(self):
        from cvs.tests.preflight import preflight_checks

        phdl = MagicMock()
        phdl.reachable_hosts = ["nodeA"]
        config = {
            "node_check": {
                "enabled": True,
                "gpus_per_node": 8,
                "min_up_ports_per_gpu": 2,
            },
            "connectivity_check": {
                "ifoe": {
                    "fabric_checks": True,
                    "reject_partial_stations": False,
                    "agent_process_name": "custom-agent",
                }
            },
        }
        cluster = {"node_dict": {"nodeA": {}}}
        checker_results = {
            "status": "PASS",
            "fabric_checks": True,
            "node_results": {"nodeA": {"status": "PASS", "errors": []}},
            "failed_nodes": [],
            "vpod_membership": {"status": "PASS", "errors": []},
            "errors": [],
        }

        previous_results = dict(preflight_checks.preflight_results)
        try:
            with (
                patch.object(preflight_checks, "NodeHealthCheck") as checker_cls,
                patch.object(preflight_checks, "preflight_update_test_result"),
            ):
                checker_cls.return_value.run.return_value = checker_results
                preflight_checks.test_node_health(phdl, config, cluster)

            kwargs = checker_cls.call_args.kwargs
            self.assertEqual(kwargs["min_up_ports_per_gpu"], 2)
            self.assertFalse(kwargs["reject_partial_stations"])
            self.assertEqual(kwargs["agent_process_name"], "custom-agent")
        finally:
            preflight_checks.preflight_results.clear()
            preflight_checks.preflight_results.update(previous_results)

    def test_ifoe_station_policy_overrides_node_check_min_up_ports(self):
        from cvs.tests.preflight import preflight_checks

        config = {
            "node_check": {"enabled": True, "min_up_ports_per_gpu": 1},
            "connectivity_check": {"ifoe": {"fabric_checks": False, "min_up_ports_per_gpu": 4}},
        }
        kwargs = preflight_checks._node_health_station_policy_kwargs(config, fabric_checks=True)
        self.assertEqual(kwargs["min_up_ports_per_gpu"], 4)

    def test_generation_neutral_class_name_preserves_legacy_alias(self):
        self.assertIs(NodeHealthCheck, Mi4xxNodeHealthCheck)

    def test_report_distinguishes_generic_health_from_fabric_admission(self):
        results = {
            "status": "PASS",
            "fabric_checks": False,
            "node_results": {
                "nodeA": {
                    "status": "PASS",
                    "errors": [],
                    "gpu_inventory": _gpu_inventory()["gpus"],
                }
            },
            "failed_nodes": [],
            "vpod_membership": {"status": "SKIPPED", "errors": []},
            "coverage": {"missing_nodes": []},
        }
        generator = PreflightReportGenerator(MagicMock(), {"node_health": results}, {})

        summary = generator._summarize_node_health_results(results)
        html_report = generator._generate_node_health_html(results)

        self.assertEqual(summary["status"], "PASS")
        self.assertFalse(summary["fabric_checks"])
        self.assertIn("passed node-health admission", summary["summary"])
        self.assertIn("Node-Health Admission", html_report)
        self.assertIn("fabric checks disabled", html_report)
        self.assertNotIn("AFM devices</th>", html_report)

    def test_report_renders_degraded_fabric_banner_for_partial_mask(self):
        results = {
            "status": "PASS",
            "fabric_checks": True,
            "warned_nodes": ["nodeA"],
            "node_results": {
                "nodeA": {
                    "status": "PASS",
                    "errors": [],
                    "warnings": [
                        "0000:01:00.0: only 6/18 IFoE stations enabled (12/36 scale-up ports); "
                        "node is fit for processing but scale-up throughput is reduced"
                    ],
                    "gpu_inventory": _gpu_inventory()["gpus"],
                    "station_masks": {"0000:01:00.0": "fff000000fff000000"},
                    "afm_devices": [],
                    "afm_port_inventory": {},
                }
            },
            "failed_nodes": [],
            "vpod_membership": {"status": "PASS", "vpod_accelerators": [0, 1, 2, 3], "errors": []},
            "coverage": {"missing_nodes": []},
        }
        generator = PreflightReportGenerator(MagicMock(), {"node_health": results}, {})

        summary = generator._summarize_node_health_results(results)
        html_report = generator._generate_node_health_html(results)

        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(summary["warned_nodes"], ["nodeA"])
        self.assertIn("degraded IFoE fabric", summary["summary"])
        self.assertIn("DEGRADED IFoE FABRIC", html_report)
        self.assertIn("scale-up throughput is reduced", html_report)
        self.assertIn("WARN", html_report)

    def test_report_omits_failed_node_from_degraded_banner(self):
        # A FAIL node carrying a station-mask warning must not be summarized or
        # bannered as "fit for processing"; only genuinely PASSing nodes are degraded.
        results = {
            "status": "FAIL",
            "fabric_checks": True,
            "node_results": {
                "nodeA": {
                    "status": "FAIL",
                    "errors": ["0000:01:00.0: 0 enabled IFoE ports is below min_up_ports_per_gpu=2"],
                    "warnings": [
                        "0000:02:00.0: only 1/18 IFoE stations enabled (2/36 scale-up ports); "
                        "node is fit for processing but scale-up throughput is reduced"
                    ],
                    "gpu_inventory": _gpu_inventory()["gpus"],
                    "station_masks": {"0000:01:00.0": "0" * 18, "0000:02:00.0": "f" + "0" * 17},
                    "afm_devices": [],
                    "afm_port_inventory": {},
                }
            },
            "failed_nodes": ["nodeA"],
            "vpod_membership": {"status": "FAIL", "vpod_accelerators": [], "errors": []},
            "coverage": {"missing_nodes": []},
        }
        generator = PreflightReportGenerator(MagicMock(), {"node_health": results}, {})

        summary = generator._summarize_node_health_results(results)
        html_report = generator._generate_node_health_html(results)

        self.assertEqual(summary["warned_nodes"], [])
        self.assertNotIn("degraded IFoE fabric", summary["summary"])
        self.assertNotIn("DEGRADED IFoE FABRIC", html_report)
        # The "fit for processing" claim must not appear anywhere for a FAIL node,
        # including its per-row Issues cell.
        self.assertNotIn("fit for processing", html_report)
        self.assertIn("FAIL", html_report)


if __name__ == "__main__":
    unittest.main()
