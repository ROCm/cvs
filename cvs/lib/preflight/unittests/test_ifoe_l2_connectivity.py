"""Unit tests for the IFoE L2 connectivity preflight check."""

from collections import Counter
from itertools import combinations
import json
import os
import shlex
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from pydantic import ValidationError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))

from cvs.unittests.support import TMP, run_trusted

from cvs.lib.preflight.ifoe_l2_connectivity import (
    AfmctlPortParser,
    AfmctlPingParser,
    IfoeL2ConnectivityCheck,
    build_afmctl_command,
    expand_accelerator_ranges,
    gpu_bdf_from_ifoe,
    ifoe_bdf_from_gpu,
    parse_accelerator_ranges,
    parse_afmctl_firmware_by_bdf,
    parse_afmctl_show_device,
    parse_afmctl_show_device_json,
)
from cvs.lib.preflight import ifoe_l2_connectivity as ifoe_mod
from cvs.lib.preflight.report import PreflightReportGenerator
from cvs.parsers.schemas import PreflightConfigFile


PASSING_OUTPUT = """\
0001:01:00.1                   : Ping test results (1 pings per port pair)
Accel ID    Port#     IFoE Req        IFoE Rsp        Non-IFoE
--------    -----     --------        ---------       --------
0           0         1/1 PASS        1/1 PASS        1/1 PASS
0           1         1/1 PASS        1/1 PASS        1/1 PASS

Summary:
  IFoE Request    : 2/2 PASS, 0/2 fail (0.00% loss)
  IFoE Response   : 2/2 PASS, 0/2 fail (0.00% loss)
  Non-IFoE        : 2/2 PASS, 0/2 fail (0.00% loss)
"""


SKIP_PASSING_OUTPUT = """\
0001:01:00.1                   : Ping test results (1 pings per port pair)
Accel ID    Port#     IFoE Req        IFoE Rsp        Non-IFoE
--------    -----     --------        ---------       --------

Summary:
  IFoE Request    : 2/2 PASS, 0/2 fail (0.00% loss)
  IFoE Response   : 2/2 PASS, 0/2 fail (0.00% loss)
  Non-IFoE        : 2/2 PASS, 0/2 fail (0.00% loss)
"""


FAILING_OUTPUT = """\
0001:01:00.1                   : Ping test results (3 pings per port pair)
Accel ID    Port#     IFoE Req        IFoE Rsp        Non-IFoE
--------    -----     --------        ---------       --------
0           0         3/3 PASS        3/3 PASS        3/3 PASS
0           1         0/3 FAIL        3/3 PASS        1/3 FAIL
0           2         3/3 PASS        2/3 FAIL        3/3 PASS

Summary:
  IFoE Request    : 6/9 PASS, 3/9 fail (33.33% loss)
  IFoE Response   : 8/9 PASS, 1/9 fail (11.11% loss)
  Non-IFoE        : 7/9 PASS, 2/9 fail (22.22% loss)
"""


PARTIAL_LOSS_OUTPUT = """\
0001:01:00.1                   : Ping test results (10 pings per port pair)
Accel ID    Port#     IFoE Req        IFoE Rsp        Non-IFoE
--------    -----     --------        ---------       --------
0           0         9/10 FAIL       10/10 PASS      10/10 PASS

Summary:
  IFoE Request    : 9/10 PASS, 1/10 fail (10.00% loss)
  IFoE Response   : 10/10 PASS, 0/10 fail (0.00% loss)
  Non-IFoE        : 10/10 PASS, 0/10 fail (0.00% loss)
"""


SHOW_DEVICE_OUTPUT = """\
BDF                              : 0001:01:00.1
Spec:
  Accelerator id                 : 0
  Local accelerators             : 0, 1
  Capability:
    No. of network ports         : 72
"""


SHOW_DEVICE_VPOD_OUTPUT = """\
BDF                              : 0004:01:00.1
Spec:
  Accelerator id                 : 24
  Local accelerators             : 24-27, 31
  vPOD accelerators              : 24-31
  Capability:
    No. of network ports         : 72
"""


SHOW_PORT_JSON_OUTPUT = """\
{
  "devices": [
    {
      "bdf": "0004:01:00.1",
      "ports": [
        {"port": 0, "state": "UP"},
        {"port_id": "1", "status": "DOWN"},
        {"port_number": 2, "link_state": "UP"}
      ]
    }
  ]
}
"""


SHOW_PORT_TEXT_OUTPUT = """\
BDF : 0004:01:00.1
Port#    State
0        UP
1        DOWN
2        UP
"""


FULL_MESH_SHOW_DEVICE_OUTPUT = """\
BDF                              : 0001:01:00.1
Spec:
  Accelerator id                 : 0
  Local accelerators             : 0-2
  vPOD accelerators              : 0-2
  Capability:
    No. of network ports         : 72
"""


SHOW_PORT_ALL_DOWN_OUTPUT = """\
BDF : 0001:01:00.1
Port#    State
0        DOWN
1        DOWN
"""


PINGS_PASSED = 1
PING_JSON_OUTPUT = json.dumps(
    {
        "bdf": "0001:01:00.1",
        "pings_per_port": 1,
        "results": [
            {
                "destination_accelerator": 0,
                "port": 0,
                "ifoe_req": {"pass": PINGS_PASSED, "total": 1, "status": "PASS"},
                "ifoe_resp": {"pass": PINGS_PASSED, "total": 1, "status": "PASS"},
                "non_ifoe": {"pass": PINGS_PASSED, "total": 1, "status": "PASS"},
            }
        ],
        "summary": {
            "ifoe_req": {"pass": PINGS_PASSED, "total": 1, "fail": 0, "loss_pct": 0.0},
            "ifoe_resp": {"pass": PINGS_PASSED, "total": 1, "fail": 0, "loss_pct": 0.0},
            "non_ifoe": {"pass": PINGS_PASSED, "total": 1, "fail": 0, "loss_pct": 0.0},
        },
    }
)


def passing_output_for(destination_accelerator, ports=(0,), bdf='0001:01:00.1'):
    """Build internally consistent one-ping AFM output for a destination."""
    rows = '\n'.join(
        f'{destination_accelerator:<11}{port:<10}1/1 PASS        1/1 PASS        1/1 PASS' for port in ports
    )
    total = len(ports)
    return f"""\
{bdf}                   : Ping test results (1 pings per port pair)
Accel ID    Port#     IFoE Req        IFoE Rsp        Non-IFoE
--------    -----     --------        ---------       --------
{rows}

Summary:
  IFoE Request    : {total}/{total} PASS, 0/{total} fail (0.00% loss)
  IFoE Response   : {total}/{total} PASS, 0/{total} fail (0.00% loss)
  Non-IFoE        : {total}/{total} PASS, 0/{total} fail (0.00% loss)
"""


class TestAfmctlPingParser(unittest.TestCase):
    """Tests for the afmctl ping output parser."""

    def test_passing_output_parsed(self):
        parsed = AfmctlPingParser.parse(PASSING_OUTPUT)
        self.assertEqual(parsed['bdf'], '0001:01:00.1')
        self.assertEqual(parsed['pings_per_port'], 1)
        self.assertEqual(set(parsed['ports'].keys()), {'0', '1'})
        for port in ('0', '1'):
            for ttype in ('ifoe_req', 'ifoe_resp', 'non_ifoe'):
                self.assertEqual(parsed['ports'][port][ttype]['status'], 'PASS')
                self.assertEqual(parsed['ports'][port][ttype]['pass'], 1)
                self.assertEqual(parsed['ports'][port][ttype]['total'], 1)
        for ttype in ('ifoe_req', 'ifoe_resp', 'non_ifoe'):
            self.assertEqual(parsed['summary'][ttype]['status'], 'PASS')
            self.assertEqual(parsed['summary'][ttype]['loss_pct'], 0.0)
            self.assertEqual(parsed['summary'][ttype]['pass'], 2)
            self.assertEqual(parsed['summary'][ttype]['fail'], 0)
        self.assertFalse(parsed['parse_errors'])

    def test_skip_pass_output_retains_summary_without_success_rows(self):
        parsed = AfmctlPingParser.parse(SKIP_PASSING_OUTPUT)
        self.assertEqual(parsed['bdf'], '0001:01:00.1')
        self.assertEqual(parsed['pings_per_port'], 1)
        self.assertEqual(parsed['ports'], {})
        self.assertEqual(parsed['summary']['ifoe_req']['total'], 2)
        self.assertFalse(parsed['parse_errors'])

    def test_failing_output_parsed(self):
        parsed = AfmctlPingParser.parse(FAILING_OUTPUT)
        self.assertEqual(parsed['pings_per_port'], 3)
        self.assertEqual(parsed['ports']['0']['ifoe_req']['status'], 'PASS')
        self.assertEqual(parsed['ports']['1']['ifoe_req']['status'], 'FAIL')
        self.assertEqual(parsed['ports']['1']['ifoe_req']['pass'], 0)
        self.assertEqual(parsed['ports']['2']['ifoe_resp']['status'], 'FAIL')
        self.assertAlmostEqual(parsed['summary']['ifoe_req']['loss_pct'], 33.33, places=2)
        self.assertEqual(parsed['summary']['ifoe_req']['status'], 'FAIL')
        self.assertEqual(parsed['summary']['ifoe_resp']['status'], 'FAIL')
        self.assertEqual(parsed['summary']['non_ifoe']['status'], 'FAIL')

    def test_empty_output(self):
        parsed = AfmctlPingParser.parse('')
        self.assertEqual(parsed['ports'], {})
        self.assertEqual(parsed['summary'], {})
        self.assertTrue(parsed['parse_errors'])

    def test_garbage_output(self):
        parsed = AfmctlPingParser.parse('command not found\nbash: afmctl: No such file\n')
        self.assertEqual(parsed['ports'], {})
        self.assertEqual(parsed['summary'], {})
        self.assertTrue(parsed['parse_errors'])

    def test_duplicate_port_rows_fail_closed(self):
        duplicate_row = '0           0         1/1 PASS        1/1 PASS        1/1 PASS\n'
        parsed = AfmctlPingParser.parse(PASSING_OUTPUT.replace('\n\nSummary:', f'\n{duplicate_row}\nSummary:'))
        self.assertTrue(any('Duplicate afmctl ping result row' in error for error in parsed['parse_errors']))

    def test_partial_loss_output(self):
        parsed = AfmctlPingParser.parse(PARTIAL_LOSS_OUTPUT)
        self.assertAlmostEqual(parsed['summary']['ifoe_req']['loss_pct'], 10.0)
        self.assertEqual(parsed['summary']['ifoe_req']['fail'], 1)
        self.assertEqual(parsed['summary']['ifoe_req']['status'], 'FAIL')
        self.assertEqual(parsed['summary']['ifoe_resp']['status'], 'PASS')

    def test_json_output_is_parsed_without_text_fallback(self):
        parsed = AfmctlPingParser.parse(PING_JSON_OUTPUT, allow_text_fallback=False)
        self.assertEqual(parsed['format'], 'json')
        self.assertEqual(parsed['bdf'], '0001:01:00.1')
        self.assertEqual(parsed['ports']['0']['accelerator_id'], 0)
        self.assertEqual(parsed['summary']['ifoe_req']['status'], 'PASS')
        self.assertEqual(parsed['parse_errors'], [])

    def test_text_output_is_rejected_when_compatibility_fallback_is_disabled(self):
        parsed = AfmctlPingParser.parse(PASSING_OUTPUT, allow_text_fallback=False)
        self.assertTrue(any('fallback is disabled' in error for error in parsed['parse_errors']))


class TestParseAfmctlShowDevice(unittest.TestCase):
    """Tests for parse_afmctl_show_device()."""

    def test_single_device(self):
        devices = parse_afmctl_show_device(SHOW_DEVICE_OUTPUT)
        self.assertEqual(len(devices), 1)
        d = devices[0]
        self.assertEqual(d['bdf'], '0001:01:00.1')
        self.assertEqual(d['accelerator_id'], 0)
        self.assertEqual(d['local_accelerators'], [0, 1])
        self.assertEqual(d['num_network_ports'], 72)

    def test_multiple_devices(self):
        two_devs = SHOW_DEVICE_OUTPUT + "\n" + SHOW_DEVICE_OUTPUT.replace('0001:01:00.1', '0002:01:00.1')
        devices = parse_afmctl_show_device(two_devs)
        self.assertEqual(len(devices), 2)
        self.assertEqual({d['bdf'] for d in devices}, {'0001:01:00.1', '0002:01:00.1'})

    def test_empty(self):
        self.assertEqual(parse_afmctl_show_device(''), [])

    def test_garbage(self):
        self.assertEqual(parse_afmctl_show_device('bash: afmctl: command not found\n'), [])

    def test_range_and_vpod_accelerators_are_expanded(self):
        devices = parse_afmctl_show_device(SHOW_DEVICE_VPOD_OUTPUT)
        self.assertEqual(len(devices), 1)
        device = devices[0]
        self.assertEqual(device['accelerator_id'], 24)
        self.assertEqual(device['local_accelerators'], [24, 25, 26, 27, 31])
        self.assertEqual(device['vpod_accelerators'], list(range(24, 32)))
        self.assertFalse(device['parse_errors'])

    def test_json_device_inventory_is_first_class(self):
        payload = json.dumps(
            {
                'devices': [
                    {
                        'bdf': '0001:01:00.1',
                        'accelerator_id': 0,
                        'local_accelerators': [0, 1],
                        'vpod_accelerators': [0, 1],
                        'num_network_ports': 36,
                    }
                ]
            }
        )
        devices, errors = parse_afmctl_show_device_json(payload)
        self.assertEqual(errors, [])
        self.assertEqual(devices[0]['bdf'], '0001:01:00.1')
        self.assertEqual(devices[0]['vpod_accelerators'], [0, 1])

    def test_json_device_firmware_version_from_nested_status(self):
        # Real afmctl JSON nests the firmware version under a per-device ``status``
        # block; the flattener exposes it by leaf key for the platform firmware check.
        payload = json.dumps(
            {
                'device': [
                    {
                        'bdf': '0001:01:00.1',
                        'spec': {'accelerator_id': '0'},
                        'status': {
                            'lib_version': '0.1.0',
                            'firmware_version': '0.24.2',
                            'telemetry_version': '16908288.0.0',
                        },
                    }
                ]
            }
        )
        devices, errors = parse_afmctl_show_device_json(payload)
        self.assertEqual(errors, [])
        self.assertEqual(devices[0]['firmware_version'], '0.24.2')


class TestParseAfmctlFirmwareByBdf(unittest.TestCase):
    """The firmware-by-BDF map counts every reported device, unlike the accel-filtered
    device parser, so a firmware check can flag a device that reports no version."""

    def test_maps_each_bdf_to_its_firmware(self):
        payload = json.dumps(
            {
                'device': [
                    {'bdf': '0001:01:00.1', 'spec': {'accelerator_id': '0'}, 'status': {'firmware_version': '0.24.2'}},
                    {'bdf': '0002:01:00.1', 'spec': {'accelerator_id': '1'}, 'status': {'firmware_version': '0.24.2'}},
                ]
            }
        )
        firmware_by_bdf, errors = parse_afmctl_firmware_by_bdf(payload)
        self.assertEqual(errors, [])
        self.assertEqual(firmware_by_bdf, {'0001:01:00.1': '0.24.2', '0002:01:00.1': '0.24.2'})

    def test_counts_bdf_without_accelerator_descriptor(self):
        # A device the accel-filtered parser drops still appears here, mapped to None,
        # so the caller sees 2 devices with only 1 firmware version.
        payload = json.dumps(
            {
                'device': [
                    {'bdf': '0001:01:00.1', 'spec': {'accelerator_id': '0'}, 'status': {'firmware_version': '0.24.2'}},
                    {'bdf': '0002:01:00.1', 'status': {}},
                ]
            }
        )
        firmware_by_bdf, errors = parse_afmctl_firmware_by_bdf(payload)
        self.assertEqual(errors, [])
        self.assertEqual(firmware_by_bdf, {'0001:01:00.1': '0.24.2', '0002:01:00.1': None})

    def test_empty_and_invalid_inputs(self):
        self.assertEqual(parse_afmctl_firmware_by_bdf(''), ({}, ['Empty afmctl show device output']))
        firmware_by_bdf, errors = parse_afmctl_firmware_by_bdf('not json')
        self.assertEqual(firmware_by_bdf, {})
        self.assertTrue(errors and 'Invalid afmctl show device JSON' in errors[0])

    def test_no_bdf_records_reports_error(self):
        firmware_by_bdf, errors = parse_afmctl_firmware_by_bdf(json.dumps({'device': [{'status': {}}]}))
        self.assertEqual(firmware_by_bdf, {})
        self.assertEqual(errors, ['afmctl show device JSON contained no device BDFs'])

    def test_bdf_keyed_envelope_keeps_firmware_within_boundary(self):
        # BDF-keyed envelope (device is the value of its BDF key). The second device
        # omits its firmware and must map to None, not inherit the first device's.
        payload = json.dumps(
            {
                '0001:01:00.1': {'spec': {'accelerator_id': '0'}, 'status': {'firmware_version': '0.24.2'}},
                '0002:01:00.1': {'spec': {'accelerator_id': '1'}, 'status': {'lib_version': '0.1.0'}},
            }
        )
        firmware_by_bdf, errors = parse_afmctl_firmware_by_bdf(payload)
        self.assertEqual(errors, [])
        self.assertEqual(firmware_by_bdf, {'0001:01:00.1': '0.24.2', '0002:01:00.1': None})

    def test_nested_sibling_firmware_not_cross_associated(self):
        # A device whose record nests another device (its own bdf) must not adopt the
        # nested device's firmware; each BDF keeps only its own.
        payload = json.dumps(
            {
                'device': [
                    {
                        'bdf': '0002:01:00.1',
                        'spec': {'accelerator_id': '1'},
                        'status': {},
                        'sibling': {'bdf': '0001:01:00.1', 'status': {'firmware_version': '0.24.2'}},
                    }
                ]
            }
        )
        firmware_by_bdf, errors = parse_afmctl_firmware_by_bdf(payload)
        self.assertEqual(errors, [])
        self.assertEqual(firmware_by_bdf, {'0002:01:00.1': None, '0001:01:00.1': '0.24.2'})


def _denied_read(sudo_target, marker):
    """The failure-classifying read fragment: only a sudo-auth stderr gets the marker.

    Built from the production denial grep so the expectation cannot drift from the
    classifier it pins. The read runs under ``LC_ALL=C`` so sudo's own diagnostics are
    English.
    """
    return (
        f'if ! _cvs_out=$(LC_ALL=C sudo -n {sudo_target} show device --json 2>&1); then '
        f'if {ifoe_mod._sudo_denial_grep()}; then printf \'%s %s\\n\' {marker} "$_cvs_out"; '
        'else printf \'%s\\n\' "$_cvs_out"; fi; '
        'else printf \'%s\\n\' "$_cvs_out"; fi'
    )


class TestBuildAfmctlCommand(unittest.TestCase):
    """The shared afmctl command builder backs both ibperf discovery and the platform
    firmware check, so its exact output per parameter combination is pinned here."""

    def test_platform_combo_fallbacks_and_both_markers(self):
        # Relative tool, install-path fallbacks, denial + reader-missing markers:
        # command -v first, then each fallback probed with -x; an unresolved tool
        # prints the reader-missing marker and exits 0 (parsed downstream, not 127).
        # The denial is detected on the actual afmctl read, not a sudo -n true probe.
        command = build_afmctl_command(
            'show device --json',
            'afmctl',
            fallbacks=('/usr/sbin/afmctl', '/opt/amd/afm/bin/afmctl'),
            denied_marker='CVS_CMD_DENIED',
            missing_marker='CVS_IFOE_READER_MISSING',
        )
        self.assertEqual(
            command,
            '{ _cvs_afmctl="$(command -v afmctl 2>/dev/null)"; '
            '[ -n "$_cvs_afmctl" ] || for _cvs_c in /usr/sbin/afmctl /opt/amd/afm/bin/afmctl; do '
            '[ -x "$_cvs_c" ] && { _cvs_afmctl="$_cvs_c"; break; }; done; '
            'case "$_cvs_afmctl" in /*) ;; *) '
            "printf '%s\\n' CVS_IFOE_READER_MISSING; exit 0 ;; esac; "
            + _denied_read('"$_cvs_afmctl"', 'CVS_CMD_DENIED')
            + '; } 2>&1',
        )

    def test_absolute_path_skips_resolution(self):
        command = build_afmctl_command(
            'show device --json',
            '/usr/sbin/afmctl',
            denied_marker='CVS_CMD_DENIED',
            missing_marker='CVS_IFOE_READER_MISSING',
        )
        self.assertEqual(
            command,
            '{ ' + _denied_read('/usr/sbin/afmctl', 'CVS_CMD_DENIED') + '; } 2>&1',
        )

    def test_legacy_ibperf_form_without_markers_or_fallbacks(self):
        # No markers and no fallbacks: command -v failure exits 127 directly and a
        # non-absolute resolved path is a hard 127 error (the original ibperf contract).
        command = build_afmctl_command('show device --json', 'afmctl')
        self.assertEqual(
            command,
            '{ _cvs_afmctl="$(command -v afmctl)" || '
            "{ printf '%s\\n' 'Unable to find afmctl in PATH' >&2; exit 127; }; "
            'case "$_cvs_afmctl" in /*) ;; *) '
            "printf '%s\\n' 'Resolved afmctl path is not absolute' >&2; exit 127 ;; esac; "
            'LC_ALL=C sudo -n "$_cvs_afmctl" show device --json; } 2>&1',
        )

    def test_ibperf_denied_marker_form_has_no_sudo_pre_check(self):
        # ibperf's denial contract: no sudo -n true surrogate, the real read is checked
        # and its token still lands in the output for parse_afm_vpod_membership.
        command = build_afmctl_command(
            'show device --json',
            'afmctl',
            denied_marker='CVS_ERROR: needs sudo',
        )
        self.assertNotIn('sudo -n true', command)
        self.assertEqual(
            command,
            '{ _cvs_afmctl="$(command -v afmctl)" || '
            "{ printf '%s\\n' 'Unable to find afmctl in PATH' >&2; exit 127; }; "
            'case "$_cvs_afmctl" in /*) ;; *) '
            "printf '%s\\n' 'Resolved afmctl path is not absolute' >&2; exit 127 ;; esac; "
            + _denied_read('"$_cvs_afmctl"', "'CVS_ERROR: needs sudo'")
            + '; } 2>&1',
        )

    def test_denied_marker_checks_the_actual_read(self):
        # The denial is detected on the real afmctl invocation (no sudo -n true
        # surrogate), so a user with NOPASSWD for afmctl but not an unrelated command
        # is not misreported, and an afmctl denial is recorded as a denial.
        command = build_afmctl_command('show device --json', 'afmctl', denied_marker='CVS_CMD_DENIED')
        self.assertNotIn('sudo -n true', command)
        self.assertIn('if ! _cvs_out=$(LC_ALL=C sudo -n "$_cvs_afmctl" show device --json 2>&1); then', command)
        self.assertIn('grep -Eq', command)
        self.assertIn('^sudo:', command)

    def test_denied_marker_only_marks_the_grep_branch(self):
        # The marker printf lives in the grep-true branch; the fallthrough emits the
        # raw output, so a tool error is never relabeled as a sudo-configuration problem.
        command = build_afmctl_command('show device --json', 'afmctl', denied_marker='CVS_CMD_DENIED')
        grep_true, _, fallthrough = command.partition('; else printf')
        self.assertIn("printf '%s %s\\n' CVS_CMD_DENIED \"$_cvs_out\"", grep_true)
        self.assertNotIn('CVS_CMD_DENIED', fallthrough)
        self.assertIn('LC_ALL=C sudo -n', command)

    def _classify(self, stderr):
        """Run the generated denial classifier against ``stderr`` and return the verdict.

        Extracts the ``if ...grep...; then <marker>; else <raw>; fi`` classifier from a
        real built command and executes it, so classification is proven by the shell,
        not re-implemented. Returns 'DENIED' or 'TOOLERR'.
        """
        grep = ifoe_mod._sudo_denial_grep()
        script = f'_cvs_out={shlex.quote(stderr)}\nif {grep}; then echo DENIED; else echo TOOLERR; fi'
        return run_trusted(['sh', '-c', script], capture_output=True, text=True).stdout.strip()

    def test_sudoers_file_refusal_classified_as_denial(self):
        # A standard sudoers refusal, printed unprefixed by sudo, is sudo-specific
        # vocabulary and is recognized as a denial.
        self.assertEqual(
            self._classify('operator is not in the sudoers file. This incident will be reported.'), 'DENIED'
        )

    def test_sudo_prefixed_auth_message_is_a_denial(self):
        self.assertEqual(self._classify('sudo: a password is required'), 'DENIED')

    def test_benign_sudo_warning_plus_tool_error_is_not_a_denial(self):
        # A common cluster warning (host not in /etc/hosts) is a sudo: line but not an
        # authorization refusal; with afmctl's own error it must stay a tool error so
        # the real diagnostic is surfaced, not a false passwordless-sudo recommendation.
        output = 'sudo: unable to resolve host nodeX: Name or service not known\nafmctl: no AFM device present'
        self.assertEqual(self._classify(output), 'TOOLERR')

    def test_tool_error_text_matching_a_phrase_is_not_a_denial(self):
        # afmctl's own stderr that merely contains an auth-like phrase (no sudo: line,
        # no sudoers vocabulary) is a tool error, not a sudo denial.
        self.assertEqual(self._classify('afmctl: a password is required for the BMC session'), 'TOOLERR')

    def test_plain_tool_error_is_not_a_denial(self):
        self.assertEqual(self._classify('afmctl: ERROR device query failed (rc=2)'), 'TOOLERR')

    def test_values_are_shell_quoted(self):
        command = build_afmctl_command(
            'show device --json',
            'my afmctl',
            fallbacks=('/opt/amd afm/afmctl',),
            missing_marker='CVS_IFOE_READER_MISSING',
        )
        self.assertIn("command -v 'my afmctl'", command)
        self.assertIn("'/opt/amd afm/afmctl'", command)
        self.assertIn('sudo -n "$_cvs_afmctl"', command)


class TestAcceleratorRangeParsing(unittest.TestCase):
    """Tests for safe accelerator-list/range parsing."""

    def test_expands_ranges_preserving_first_seen_order(self):
        values, errors = parse_accelerator_ranges(['24-27, 31', 24, '33 34-35'])
        self.assertEqual(values, [24, 25, 26, 27, 31, 33, 34, 35])
        self.assertEqual(errors, [])
        self.assertEqual(expand_accelerator_ranges('0-2, 4'), [0, 1, 2, 4])

    def test_malformed_ranges_are_reported_not_interpreted(self):
        values, errors = parse_accelerator_ranges('24-22, 3x, -1, 7')
        self.assertEqual(values, [7])
        self.assertEqual(len(errors), 3)
        self.assertTrue(any('Descending accelerator range' in error for error in errors))
        self.assertTrue(any('Malformed accelerator ID/range' in error for error in errors))


class TestBdfFunctionConversion(unittest.TestCase):
    """Tests for the GPU-function/IFoE-function BDF convention."""

    def test_round_trips_between_the_two_functions_of_one_card(self):
        self.assertEqual(gpu_bdf_from_ifoe('0001:01:00.1'), '0001:01:00.0')
        self.assertEqual(ifoe_bdf_from_gpu('0001:01:00.0'), '0001:01:00.1')
        self.assertEqual(gpu_bdf_from_ifoe(ifoe_bdf_from_gpu('0000:05:00.0')), '0000:05:00.0')

    def test_only_the_function_digit_changes(self):
        # The domain, bus and device must survive untouched: the two functions
        # are the same physical card, and a converted BDF is used as a lookup
        # key into the other inventory.
        self.assertEqual(gpu_bdf_from_ifoe('00c1:a1:1f.1'), '00c1:a1:1f.0')
        self.assertEqual(ifoe_bdf_from_gpu('00c1:a1:1f.0'), '00c1:a1:1f.1')

    def test_a_bdf_already_on_the_target_function_is_returned_unchanged(self):
        # Both conversions are idempotent, so a BDF list that already mixes the
        # two functions still resolves to one key per card rather than being
        # walked onto a neighbouring function.
        self.assertEqual(gpu_bdf_from_ifoe('0001:01:00.0'), '0001:01:00.0')
        self.assertEqual(ifoe_bdf_from_gpu('0001:01:00.1'), '0001:01:00.1')


class TestAfmctlPortParser(unittest.TestCase):
    """Tests for JSON and versioned-text AFM port inventory parsing."""

    def test_json_port_inventory_is_scoped_to_bdf_and_selects_only_up(self):
        parsed = AfmctlPortParser.parse(SHOW_PORT_JSON_OUTPUT)
        self.assertEqual(parsed['format'], 'json')
        inventory = parsed['ports_by_bdf']['0004:01:00.1']
        self.assertEqual(set(inventory), {'0', '1', '2'})
        self.assertEqual([port for port, entry in inventory.items() if entry['is_up']], ['0', '2'])
        self.assertEqual(inventory['1']['state'], 'DOWN')
        self.assertFalse(parsed['parse_errors'])

    def test_text_v1_port_inventory_is_scoped_to_current_bdf(self):
        parsed = AfmctlPortParser.parse(SHOW_PORT_TEXT_OUTPUT)
        self.assertEqual(parsed['format'], 'text-v1')
        inventory = parsed['ports_by_bdf']['0004:01:00.1']
        self.assertEqual(inventory['0']['state'], 'UP')
        self.assertFalse(inventory['1']['is_up'])
        self.assertTrue(inventory['2']['is_up'])
        self.assertFalse(parsed['parse_errors'])

    def test_mi4xx_json_uses_id_and_nested_link_status(self):
        output = json.dumps(
            {
                "device": [
                    {
                        "bdf": "0001:01:00.1",
                        "port": [
                            {
                                "id": "0",
                                "spec": {"station_id": "0"},
                                "status": {"link_status": "LINK_UP"},
                            },
                            {
                                "id": "1",
                                "spec": {"station_id": "0"},
                                "status": {"link_status": "NO_PHY_LINK, PCS_NO_BLOCK_LOCK"},
                            },
                        ],
                    }
                ]
            }
        )
        parsed = AfmctlPortParser.parse(output, allow_text_fallback=False)
        inventory = parsed['ports_by_bdf']['0001:01:00.1']
        self.assertTrue(inventory['0']['is_up'])
        self.assertFalse(inventory['1']['is_up'])
        self.assertEqual(inventory['0']['station_id'], 0)
        self.assertEqual(inventory['1']['station_id'], 0)
        self.assertEqual(parsed['parse_errors'], [])

    def test_unknown_or_malformed_port_formats_fail_closed(self):
        malformed_json = AfmctlPortParser.parse('{"ports": [{"port": 0, "state": "FLAPPING"}]}')
        self.assertEqual(malformed_json['format'], 'json')
        self.assertFalse(malformed_json['ports_by_bdf'])
        self.assertFalse(malformed_json['unscoped_ports'])
        self.assertTrue(any('Unknown port state' in error for error in malformed_json['parse_errors']))

        unknown_text = AfmctlPortParser.parse('afmctl version 99\nthere are some ports\n')
        self.assertEqual(unknown_text['format'], 'text-v1')
        self.assertFalse(unknown_text['ports_by_bdf'])
        self.assertFalse(unknown_text['unscoped_ports'])
        self.assertTrue(any('Could not locate' in error for error in unknown_text['parse_errors']))


def _make_orch(phdl):
    orch = MagicMock()
    orch.all = phdl
    return orch


class TestIfoeL2ConnectivityCheck(unittest.TestCase):
    """Tests for the IfoeL2ConnectivityCheck class."""

    def _make_phdl(self, reachable_hosts, exec_responses, port_artifacts=None):
        """Build a MagicMock phdl that returns scripted exec() responses.

        Args:
            reachable_hosts: list of host names.
            exec_responses: list of {host: output} dicts returned by successive
                ``phdl.exec()`` calls.
            port_artifacts: optional ``{host: JSON}`` mapping written by the
                SFTP mock when AFM port discovery retrieves its private file.
        """
        phdl = MagicMock()
        phdl.reachable_hosts = list(reachable_hosts)
        responses = iter(exec_responses)

        def exec_side_effect(*_args, **_kwargs):
            try:
                return next(responses)
            except StopIteration:
                return {host: '' for host in reachable_hosts}

        def download_file(_remote_file, local_prefix, recurse=False, suffix_separator='_', hosts=None):
            result = {}
            for host in hosts or reachable_hosts:
                if host not in (port_artifacts or {}):
                    raise IOError(f'no SFTP artifact configured for {host}')
                local_path = f'{local_prefix}{suffix_separator}{host}'
                with open(local_path, 'w', encoding='utf-8') as artifact_file:
                    artifact_file.write(port_artifacts[host])
                result[host] = local_path
            return result

        phdl.exec = MagicMock(side_effect=exec_side_effect)
        phdl.download_file = MagicMock(side_effect=download_file)
        return phdl

    def test_build_ping_command_defaults(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        cmd = check.build_ping_command('0001:01:00.1', 0)
        self.assertIn('afmctl test ping', cmd)
        self.assertIn('-b 0001:01:00.1', cmd)
        self.assertIn('-c 1', cmd)
        self.assertIn('--dst-accelerator 0', cmd)
        self.assertNotIn('-p ', cmd)
        self.assertNotIn('--traffic-type', cmd)
        self.assertNotIn('--json', cmd)
        self.assertIn('--skip-pass', cmd)

    def test_build_show_port_command_uses_json_without_incompatible_brief_flag(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        command = check.build_show_port_command('0001:01:00.1')
        self.assertIn('show port -b 0001:01:00.1 --json', command)
        self.assertNotIn('--brief', command)

    def test_privileged_commands_resolve_afmctl_before_sudo(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()), use_sudo=True)

        commands = [
            check.build_show_device_command(),
            check.build_show_port_command('0001:01:00.1'),
            check.build_ping_command('0001:01:00.1', 0),
        ]
        for command in commands:
            self.assertIn('_cvs_afmctl="$(command -v afmctl)"', command)
            self.assertIn('case "$_cvs_afmctl" in /*)', command)
            self.assertIn('sudo -n "$_cvs_afmctl"', command)

    def test_build_ping_command_with_ports_and_timeout(self):
        check = IfoeL2ConnectivityCheck(
            _make_orch(MagicMock()),
            afmctl_path='/usr/local/bin/afmctl',
            ports=[0, 1, 2],
            pings_per_port=5,
            per_ping_timeout=10,
            use_sudo=True,
            traffic_types=['ifoe_req'],
        )
        cmd = check.build_ping_command('0001:01:00.1', 3)
        self.assertTrue(cmd.startswith('sudo -n /usr/local/bin/afmctl test ping'))
        self.assertIn('-b 0001:01:00.1', cmd)
        self.assertIn('-c 5', cmd)
        self.assertIn('-p 0,1,2', cmd)
        self.assertIn('--dst-accelerator 3', cmd)
        self.assertIn('-t 10', cmd)
        self.assertIn('--traffic-type request', cmd)
        self.assertIn('--skip-pass', cmd)

    def test_skip_pass_summary_proves_selected_port_coverage(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[{'nodeA': SKIP_PASSING_OUTPUT}],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            dst_accelerators=[1],
            ports=[0, 2],
            bdf_discovery='config',
            skip_pass=True,
        )

        results = check.run()

        invocation = results['nodeA']['accelerators']['0001:01:00.1']['1']
        self.assertEqual(results['nodeA']['status'], 'PASS')
        self.assertEqual(invocation['parsed']['ports'], {})
        self.assertIn('--skip-pass', invocation['command'])

    def test_build_ping_command_ports_string(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()), ports='0-7')
        cmd = check.build_ping_command('0001:01:00.1', 1)
        self.assertIn('-p 0-7', cmd)

    def test_traffic_type_subset_two(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()), traffic_types=['ifoe_req', 'non_ifoe'])
        cmd = check.build_ping_command('0001:01:00.1', 0)
        self.assertIn('--traffic-type request,non-ifoe', cmd)

    def test_traffic_type_aliases_normalized(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()), traffic_types=['REQUEST', 'response', 'non-ifoe'])
        self.assertEqual(set(check.traffic_types), {'ifoe_req', 'ifoe_resp', 'non_ifoe'})

    def test_invalid_bdf_or_bdf_discovery_mode_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Invalid IFoE source BDF'):
            IfoeL2ConnectivityCheck(_make_orch(MagicMock()), bdfs=['not-a-bdf'])
        with self.assertRaisesRegex(ValueError, "bdf_discovery must be 'auto' or 'config'"):
            IfoeL2ConnectivityCheck(_make_orch(MagicMock()), bdf_discovery='best-effort')

    def test_targeted_executor_runs_only_on_requested_node_and_extracts_exit_status(self):
        class TargetedPssh:
            reachable_hosts = ['nodeA', 'nodeB']

            def __init__(self):
                self.command_list = None

            def exec_cmd_list(self, commands, timeout=None, print_console=True):
                self.command_list = commands
                return {
                    'nodeA': '',
                    'nodeB': 'ping output\n__CVS_AFMCTL_EXIT_STATUS__=7\n',
                }

        phdl = TargetedPssh()
        check = IfoeL2ConnectivityCheck(_make_orch(phdl))
        execution = check._exec_on_node('nodeB', 'afmctl test ping --example')

        self.assertEqual(phdl.command_list[0], 'true')
        self.assertIn('afmctl test ping --example', phdl.command_list[1])
        self.assertIn('__CVS_AFMCTL_EXIT_STATUS__', phdl.command_list[1])
        self.assertEqual(execution, {'output': 'ping output', 'exit_status': 7})

    def test_targeted_executor_recovers_exit_status_when_stderr_follows_sentinel(self):
        class TargetedPssh:
            reachable_hosts = ['nodeA', 'nodeB']

            def exec_cmd_list(self, commands, timeout=None, print_console=True):
                return {
                    'nodeA': '',
                    'nodeB': ('ping output\n__CVS_AFMCTL_EXIT_STATUS__=3\nafmctl: link down on port 2\n'),
                }

        phdl = TargetedPssh()
        check = IfoeL2ConnectivityCheck(_make_orch(phdl))
        execution = check._exec_on_node('nodeB', 'afmctl test ping --example')

        self.assertEqual(execution['exit_status'], 3)
        self.assertEqual(execution['output'], 'ping output\nafmctl: link down on port 2\n')

    def test_run_passes_with_explicit_bdfs(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA', 'nodeB'],
            exec_responses=[
                {'nodeA': passing_output_for(0), 'nodeB': passing_output_for(0)},
            ],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            dst_accelerators=[0],
            bdf_discovery='config',
            allow_text_fallback=False,
        )
        results = check.run()
        self.assertEqual(set(results.keys()), {'nodeA', 'nodeB'})
        for node in ('nodeA', 'nodeB'):
            self.assertEqual(results[node]['status'], 'PASS')
            accel_block = results[node]['accelerators']['0001:01:00.1']
            self.assertEqual(accel_block['0']['status'], 'PASS')
            self.assertEqual(accel_block['0']['parsed']['summary']['ifoe_req']['loss_pct'], 0.0)
        self.assertEqual(phdl.exec.call_count, 1)

    def test_run_accepts_json_ping_output_if_a_future_afm_version_emits_it(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[{'nodeA': PING_JSON_OUTPUT}],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            dst_accelerators=[0],
            bdf_discovery='config',
            allow_text_fallback=False,
        )
        results = check.run()

        self.assertEqual(results['nodeA']['status'], 'PASS')
        invocation = results['nodeA']['accelerators']['0001:01:00.1']['0']
        self.assertEqual(invocation['parsed']['format'], 'json')
        self.assertNotIn('--json', invocation['command'])

    def test_run_marks_failure_on_loss(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[{'nodeA': FAILING_OUTPUT}],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            bdf_discovery='config',
        )
        results = check.run()
        self.assertEqual(results['nodeA']['status'], 'FAIL')
        self.assertTrue(results['nodeA']['errors'])
        self.assertIn('0001:01:00.1 -> accel 0', results['nodeA']['errors'][0])
        invocation = results['nodeA']['accelerators']['0001:01:00.1']['0']
        self.assertEqual(invocation['status'], 'FAIL')

    def test_run_loss_threshold_allows_partial_loss(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[{'nodeA': PARTIAL_LOSS_OUTPUT}],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            bdf_discovery='config',
            loss_threshold_pct=15.0,
        )
        results = check.run()
        invocation = results['nodeA']['accelerators']['0001:01:00.1']['0']
        self.assertEqual(invocation['status'], 'FAIL')
        node_status = results['nodeA']['status']
        self.assertEqual(node_status, 'FAIL')
        self.assertTrue(
            any('Port 0 IFoE Request' in err for err in invocation['errors']),
            f"expected port-level error, got: {invocation['errors']}",
        )

    def test_run_traffic_type_subset_ignores_excluded(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[{'nodeA': FAILING_OUTPUT}],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            bdf_discovery='config',
            traffic_types=['ifoe_resp'],
        )
        results = check.run()
        invocation = results['nodeA']['accelerators']['0001:01:00.1']['0']
        self.assertEqual(invocation['status'], 'FAIL')
        for err in invocation['errors']:
            self.assertNotIn('IFoE Request', err)
            self.assertNotIn('Non-IFoE', err)

    def test_run_skipped_node_when_bdf_missing(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA', 'nodeB'],
            exec_responses=[
                {'nodeA': SHOW_DEVICE_OUTPUT, 'nodeB': 'bash: afmctl: command not found\n'},
                {'nodeA': passing_output_for(1)},
            ],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            dst_accelerators=[1],
            bdf_discovery='auto',
        )
        results = check.run()
        self.assertEqual(results['nodeA']['status'], 'PASS')
        self.assertEqual(results['nodeB']['status'], 'FAIL')
        self.assertTrue(
            any('No IFoE source BDFs available' in e for e in results['nodeB']['errors']),
            f"expected discovery failure message, got: {results['nodeB']['errors']}",
        )

    def test_run_multiple_dst_accelerators(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[
                {'nodeA': passing_output_for(0)},
                {'nodeA': passing_output_for(1)},
            ],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            dst_accelerators=[0, 1],
            bdf_discovery='config',
        )
        results = check.run()
        self.assertEqual(results['nodeA']['status'], 'PASS')
        accel_block = results['nodeA']['accelerators']['0001:01:00.1']
        self.assertEqual(set(accel_block.keys()), {'0', '1'})
        self.assertEqual(phdl.exec.call_count, 2)

    def test_full_mesh_plans_ordered_nonself_destinations(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[
                {'nodeA': FULL_MESH_SHOW_DEVICE_OUTPUT},
                {'nodeA': passing_output_for(1)},
                {'nodeA': passing_output_for(2)},
            ],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            mesh_mode='full_mesh',
            ports=[0],
            bdf_discovery='auto',
        )

        results = check.run()

        node = results['nodeA']
        self.assertEqual(node['status'], 'PASS')
        self.assertEqual([cell['dst_accelerator'] for cell in node['plan']], [1, 2])
        self.assertTrue(all(cell['dst_accelerator'] != cell['source_accelerator'] for cell in node['plan']))
        self.assertEqual(
            node['coverage'],
            {
                'expected_pairs': 2,
                'planned_pairs': 2,
                'expected_invocations': 2,
                'completed_invocations': 2,
                'complete': True,
            },
        )
        executed_commands = [call.args[0] for call in phdl.exec.call_args_list]
        self.assertIn('--dst-accelerator 1', executed_commands[1])
        self.assertIn('--dst-accelerator 2', executed_commands[2])
        self.assertNotIn('--dst-accelerator 0', '\n'.join(executed_commands[1:]))

    def test_full_mesh_deduplicates_symmetric_pairs_and_balances_across_nodes(self):
        def show_device_for(bdfs_and_accels, local_range, vpod_range='0-7'):
            blocks = []
            for bdf, accel in bdfs_and_accels:
                blocks.append(
                    f"""\
BDF                              : {bdf}
Spec:
  Accelerator id                 : {accel}
  Local accelerators             : {local_range}
  vPOD accelerators              : {vpod_range}
  Capability:
    No. of network ports         : 36
"""
                )
            return '\n'.join(blocks)

        miami_devices = show_device_for(
            [('0001:04:00.1', 3), ('0002:04:00.1', 2), ('0003:04:00.1', 1), ('0004:04:00.1', 0)],
            local_range='0-3',
        )
        cairo_devices = show_device_for(
            [('0001:04:00.1', 7), ('0002:04:00.1', 6), ('0003:04:00.1', 5), ('0004:04:00.1', 4)],
            local_range='4-7',
        )

        class TargetedPingPssh:
            reachable_hosts = ['Miami', 'Cairo']

            def exec(self, *_args, **_kwargs):
                return {'Miami': miami_devices, 'Cairo': cairo_devices}

            def exec_cmd_list(self, commands, timeout=None, print_console=True):
                response = {}
                for host, cmd in zip(self.reachable_hosts, commands):
                    if cmd == 'true':
                        response[host] = ''
                        continue
                    bdf_match = ifoe_mod.re.search(r'-b\s+([0-9a-fA-F:.]+)', cmd)
                    dst_match = ifoe_mod.re.search(r'--dst-accelerator\s+(\d+)', cmd)
                    bdf = bdf_match.group(1)
                    dst = int(dst_match.group(1))
                    response[host] = passing_output_for(dst, ports=(0,), bdf=bdf) + '\n__CVS_AFMCTL_EXIT_STATUS__=0\n'
                return response

        check = IfoeL2ConnectivityCheck(
            _make_orch(TargetedPingPssh()),
            mesh_mode='full_mesh',
            ports=[0],
            bdf_discovery='auto',
        )
        results = check.run()

        self.assertEqual(results['Miami']['status'], 'PASS')
        self.assertEqual(results['Cairo']['status'], 'PASS')
        self.assertEqual(results['Miami']['coverage']['planned_pairs'], 14)
        self.assertEqual(results['Cairo']['coverage']['planned_pairs'], 14)
        self.assertTrue(results['Miami']['coverage']['complete'])
        self.assertTrue(results['Cairo']['coverage']['complete'])

        all_cells = results['Miami']['plan'] + results['Cairo']['plan']
        self.assertEqual(len(all_cells), 28)
        undirected_edges = {
            (
                min(cell['source_accelerator'], cell['dst_accelerator']),
                max(cell['source_accelerator'], cell['dst_accelerator']),
            )
            for cell in all_cells
        }
        expected_edges = {(u, v) for u in range(8) for v in range(u + 1, 8)}
        self.assertEqual(undirected_edges, expected_edges)
        self.assertEqual(check._max_invocations_per_bdf(results['Miami']['plan']), 4)
        self.assertEqual(check._max_invocations_per_bdf(results['Cairo']['plan']), 4)

    def test_up_port_discovery_filters_down_ports_from_ping(self):
        port_inventory = """\
BDF : 0001:01:00.1
Port#    State
0        UP
1        DOWN
2        UP
"""
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[
                {'nodeA': FULL_MESH_SHOW_DEVICE_OUTPUT},
                {'nodeA': port_inventory},
                {'nodeA': ''},
                {'nodeA': passing_output_for(1, ports=(0, 2))},
            ],
            port_artifacts={'nodeA': port_inventory},
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            dst_accelerators=[1],
            ports='up',
            port_discovery='auto',
            bdf_discovery='config',
        )

        results = check.run()

        node = results['nodeA']
        self.assertEqual(node['status'], 'PASS')
        self.assertEqual(node['port_inventory']['0001:01:00.1']['up_ports'], [0, 2])
        invocation = node['accelerators']['0001:01:00.1']['1']
        self.assertEqual(invocation['selected_ports'], [0, 2])
        self.assertIn('-p 0,2', invocation['command'])
        self.assertEqual(invocation['parsed']['summary']['ifoe_req']['total'], 2)
        self.assertEqual(node['port_inventory']['0001:01:00.1']['artifact_transport'], 'sftp')
        self.assertTrue(node['coverage']['complete'])

    def test_up_port_discovery_excludes_physically_up_masked_stations(self):
        port_inventory = json.dumps(
            {
                'device': [
                    {
                        'bdf': '0001:01:00.1',
                        'port': [
                            {
                                'id': '0',
                                'spec': {'station_id': '0', 'admin_state': 'enabled'},
                                'status': {'link_status': 'LINK_UP'},
                            },
                            {
                                'id': '1',
                                'spec': {'station_id': '1', 'admin_state': 'enabled'},
                                'status': {'link_status': 'LINK_UP'},
                            },
                            {
                                'id': '2',
                                'spec': {'station_id': '2', 'admin_state': 'enabled'},
                                'status': {'link_status': 'LINK_UP'},
                            },
                        ],
                    }
                ]
            }
        )
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[
                {'nodeA': FULL_MESH_SHOW_DEVICE_OUTPUT},
                {'nodeA': port_inventory},
                {'nodeA': ''},
                {'nodeA': passing_output_for(1, ports=(0, 2))},
            ],
            port_artifacts={'nodeA': port_inventory},
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            dst_accelerators=[1],
            ports='up',
            port_discovery='auto',
            bdf_discovery='config',
            admitted_port_ids_by_node={'nodeA': {'0001:01:00.1': [0, 2]}},
        )

        results = check.run()
        inventory = results['nodeA']['port_inventory']['0001:01:00.1']
        invocation = results['nodeA']['accelerators']['0001:01:00.1']['1']
        self.assertEqual(results['nodeA']['status'], 'PASS')
        self.assertEqual(inventory['physical_up_ports'], [0, 1, 2])
        self.assertEqual(inventory['excluded_masked_up_ports'], [1])
        self.assertEqual(inventory['up_ports'], [0, 2])
        self.assertEqual(invocation['selected_ports'], [0, 2])
        self.assertIn('-p 0,2', invocation['command'])

    def test_no_up_ports_fails_closed_without_issuing_ping(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[
                {'nodeA': FULL_MESH_SHOW_DEVICE_OUTPUT},
                {'nodeA': SHOW_PORT_ALL_DOWN_OUTPUT},
            ],
            port_artifacts={'nodeA': SHOW_PORT_ALL_DOWN_OUTPUT},
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            dst_accelerators=[1],
            ports='up',
            port_discovery='auto',
            bdf_discovery='config',
        )

        results = check.run()

        node = results['nodeA']
        self.assertEqual(node['status'], 'FAIL')
        self.assertEqual(node['port_inventory']['0001:01:00.1']['up_ports'], [])
        self.assertEqual(node['plan'], [])
        self.assertFalse(node['coverage']['complete'])
        self.assertTrue(any(issue['category'] == 'PORT_DISCOVERY_ERROR' for issue in node['error_details']))
        self.assertTrue(any(issue['category'] == 'COVERAGE_ERROR' for issue in node['error_details']))
        self.assertGreaterEqual(phdl.exec.call_count, 3)

    def test_nonzero_ping_exit_status_fails_even_when_output_is_passing(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[
                {'nodeA': {'output': passing_output_for(1), 'exit_code': 3}},
            ],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            dst_accelerators=[1],
            bdf_discovery='config',
        )

        results = check.run()

        invocation = results['nodeA']['accelerators']['0001:01:00.1']['1']
        self.assertEqual(results['nodeA']['status'], 'FAIL')
        self.assertEqual(invocation['failure_category'], 'COMMAND_ERROR')
        self.assertTrue(any('exited with status 3' in error for error in invocation['errors']))

    def test_missing_result_bdf_fails_closed(self):
        output_without_banner = '\n'.join(passing_output_for(1).splitlines()[1:])
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[{'nodeA': output_without_banner}],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            bdfs=['0001:01:00.1'],
            dst_accelerators=[1],
            bdf_discovery='config',
        )

        results = check.run()

        invocation = results['nodeA']['accelerators']['0001:01:00.1']['1']
        self.assertEqual(results['nodeA']['status'], 'FAIL')
        self.assertEqual(invocation['failure_category'], 'PARSE_ERROR')
        self.assertTrue(any('did not identify the requested source BDF' in error for error in invocation['errors']))

    def test_strict_full_mesh_requires_vpod_membership(self):
        phdl = self._make_phdl(
            reachable_hosts=['nodeA'],
            exec_responses=[{'nodeA': SHOW_DEVICE_OUTPUT}],
        )
        check = IfoeL2ConnectivityCheck(
            _make_orch(phdl),
            mesh_mode='full_mesh',
            ports=[0],
            bdf_discovery='auto',
            strict_discovery=True,
        )

        results = check.run()

        node = results['nodeA']
        self.assertEqual(node['status'], 'FAIL')
        self.assertEqual(node['plan'], [])
        self.assertFalse(node['coverage']['complete'])
        self.assertTrue(any('vPOD accelerator membership is unavailable' in error for error in node['errors']))


class TestUndirectedFullMeshPeerSelection(unittest.TestCase):
    @staticmethod
    def _schedule(sources, extra_peers=()):
        tested = set(sources)
        peers = list(sources) + list(extra_peers)
        return {src: IfoeL2ConnectivityCheck._select_undirected_full_mesh_peers(src, peers, tested) for src in sources}

    def test_every_pair_selected_exactly_once_for_2_to_16_sources(self):
        for n in range(2, 17):
            sparse = [7 + 3 * i for i in range(n)]
            for layout, sources in (
                ('contiguous', list(range(n))),
                ('sparse', sparse),
                ('reversed_sparse', list(reversed(sparse))),
            ):
                with self.subTest(n=n, layout=layout):
                    schedule = self._schedule(sources)
                    edges = Counter(frozenset((src, dst)) for src, selected in schedule.items() for dst in selected)
                    expected = {frozenset(pair) for pair in combinations(sources, 2)}
                    self.assertEqual(set(edges), expected)
                    self.assertTrue(all(count == 1 for count in edges.values()))
                    self.assertEqual(sum(edges.values()), n * (n - 1) // 2)
                    for src, selected in schedule.items():
                        self.assertNotIn(src, selected)

    def test_untested_peers_are_always_kept(self):
        for n in range(2, 17):
            with self.subTest(n=n):
                schedule = self._schedule(list(range(n)), extra_peers=(900, 901))
                for selected in schedule.values():
                    self.assertIn(900, selected)
                    self.assertIn(901, selected)
        self.assertEqual(
            IfoeL2ConnectivityCheck._select_undirected_full_mesh_peers(900, [0, 1, 900, 2], {0, 1, 2}),
            [0, 1, 2],
        )

    def test_per_source_depth_is_balanced(self):
        for n in range(2, 17):
            with self.subTest(n=n):
                schedule = self._schedule(list(range(n)))
                depths = [len(selected) for selected in schedule.values()]
                if n % 2:
                    self.assertEqual(depths, [(n - 1) // 2] * n)
                else:
                    self.assertTrue(all(depth in {n // 2 - 1, n // 2} for depth in depths))
                    self.assertEqual(depths.count(n // 2), n // 2)

    def test_three_sources_regression(self):
        self.assertEqual(self._schedule([0, 1, 2]), {0: [1], 1: [2], 2: [0]})

    def test_six_sources_regression(self):
        schedule = self._schedule(list(range(6)))
        self.assertEqual(
            schedule,
            {0: [1, 2, 3], 1: [2, 3], 2: [3, 4, 5], 3: [4, 5], 4: [0, 1, 5], 5: [0, 1]},
        )
        self.assertIn(3, schedule[0])
        self.assertNotIn(0, schedule[3])
        self.assertIn(1, schedule[4])
        self.assertNotIn(4, schedule[1])

    def test_eight_sources_pins_current_helios_schedule(self):
        schedule = self._schedule(list(range(8)))
        self.assertEqual(
            schedule,
            {
                0: [1, 2, 3, 4],
                1: [2, 3, 4],
                2: [3, 4, 5, 6],
                3: [4, 5, 6],
                4: [5, 6, 7],
                5: [0, 1, 6, 7],
                6: [0, 1, 7],
                7: [0, 1, 2, 3],
            },
        )
        self.assertEqual(sum(len(schedule[src]) for src in range(4)), 14)
        self.assertEqual(sum(len(schedule[src]) for src in range(4, 8)), 14)


class TestIfoeScriptLetBatching(unittest.TestCase):
    """Tests for the ScriptLet batching path (script generation and result framing).

    The ``run()`` tests above drive a ``MagicMock`` phdl, which cannot satisfy
    ScriptLet's real file-upload requirements; those runs therefore keep the
    one-dispatch-per-invocation path. These tests cover the batching code
    directly instead, executing the generated bash locally so the framing
    protocol and its failure modes are exercised for real.
    """

    @staticmethod
    def _run_script_result(content):
        """Execute a generated batch script locally and return its result."""
        with tempfile.NamedTemporaryFile('w', suffix='.sh', delete=False) as handle:
            handle.write(content)
            path = handle.name
        try:
            os.chmod(path, 0o755)  # nosec B103 - test script in a private temp file
            return run_trusted([path], capture_output=True, text=True)
        finally:
            os.unlink(path)

    @staticmethod
    def _run_script(content):
        """Execute a generated batch script locally and return its stdout."""
        return TestIfoeScriptLetBatching._run_script_result(content).stdout

    def test_mock_backends_do_not_take_the_scriptlet_path(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        self.assertFalse(check._batching_supported())

    def test_batching_requires_every_primitive_scriptlet_uses(self):
        class PartialPssh:
            reachable_hosts = ['nodeA']

            def exec(self, *_args, **_kwargs):
                return {}

            def exec_cmd_list(self, *_args, **_kwargs):
                return {}

        self.assertFalse(
            IfoeL2ConnectivityCheck(_make_orch(PartialPssh()))._batching_supported(),
            'ScriptLet also needs upload_file_list',
        )

        class CompletePssh(PartialPssh):
            def upload_file_list(self, _node_path_map):
                return {}

        self.assertTrue(IfoeL2ConnectivityCheck(_make_orch(CompletePssh()))._batching_supported())

    def test_generated_scripts_never_enable_errexit(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        for script in (
            check._build_ping_batch_script('nodeA', ['echo a', 'echo b']),
            check._build_ping_batch_script('nodeA', ['echo a', 'echo b'], bdfs=['b1', 'b2']),
            check._build_port_probe_script('nodeA', f'{TMP}/ws', ['echo a']),
        ):
            self.assertFalse(
                any(line.strip().startswith('set -e') for line in script.splitlines()),
                'synchronous afmctl invocations must not run under set -e',
            )
            self.assertEqual(0, run_trusted(['bash', '-n'], input=script, capture_output=True, text=True).returncode)

    def test_failing_invocation_does_not_abort_the_rest_of_the_batch(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        script = check._build_ping_batch_script('nodeA', ['echo first', 'echo boom; exit 3', 'echo third'])
        blocks = check._parse_batch_blocks(self._run_script(script))

        self.assertEqual(sorted(blocks), ['0', '1', '2'])
        self.assertEqual([blocks[key]['exit_status'] for key in ('0', '1', '2')], [0, 3, 0])
        self.assertEqual(blocks['2']['output'], 'third')

    def test_embedded_exit_in_sudo_command_form_cannot_kill_the_batch(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()), use_sudo=True, afmctl_path='cvs-absent-afmctl')
        commands = [check.build_ping_command('0001:01:00.1', dst) for dst in (0, 1)]
        self.assertIn('exit 127', commands[0])

        blocks = check._parse_batch_blocks(self._run_script(check._build_ping_batch_script('nodeA', commands)))
        self.assertEqual(sorted(blocks), ['0', '1'])
        self.assertEqual([block['exit_status'] for block in blocks.values()], [127, 127])

    def test_full_ping_output_survives_framing_for_the_parser(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        script = check._build_ping_batch_script('nodeA', ["printf '%s' " + shlex.quote(FAILING_OUTPUT)])
        blocks = check._parse_batch_blocks(self._run_script(script))

        self.assertEqual(blocks['0']['output'], FAILING_OUTPUT.rstrip('\n'))
        parsed = AfmctlPingParser.parse(blocks['0']['output'])
        self.assertEqual(parsed['bdf'], '0001:01:00.1')
        self.assertEqual(parsed['summary']['ifoe_req']['fail'], 3)

    def test_afm_output_cannot_forge_a_result_block(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        forged = '__CVS_IFOE_0000_END__:0:0'
        script = check._build_ping_batch_script('nodeA', ["printf '%s\\n' " + shlex.quote(forged)])
        blocks = check._parse_batch_blocks(self._run_script(script))

        self.assertEqual(sorted(blocks), ['0'])
        self.assertIn(forged, blocks['0']['output'])

    def test_truncated_batch_output_is_detected_and_never_silently_dropped(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        token = check._marker_token()
        truncated = (
            f'__CVS_IFOE_{token}_BEGIN__:0\ndone\n__CVS_IFOE_{token}_END__:0:0\n'
            f'__CVS_IFOE_{token}_BEGIN__:1\nhalf a res'
        )
        self.assertEqual(sorted(check._parse_batch_blocks(truncated)), ['0'])
        self.assertFalse(check._batch_completed(truncated, token))

    def test_port_probe_script_reports_each_probe_exit_status(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        script = check._build_port_probe_script('nodeA', f'{TMP}/ws', ['true', 'exit 4', 'true'])
        output = self._run_script(script)

        self.assertEqual(check._parse_batch_exit_codes(output), {'0': 0, '1': 4, '2': 0})
        self.assertTrue(check._batch_completed(output, check._marker_token()))

    def test_workspace_honours_reporting_and_debug_configuration(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        self.assertEqual(check._remote_ifoe_workspace_root(), f'{TMP}/preflight/ifoe_l2_connectivity_workspace')
        self.assertFalse(check._scriptlet_enabled())

        configured = IfoeL2ConnectivityCheck(
            _make_orch(MagicMock()),
            config_dict={'reporting': {'artifacts_root_dir': '/mnt/nfs/preflight/'}, 'debug': {'scriptlet': 'yes'}},
        )
        workspace = configured._artifact_workspace_dir('l2 ping')
        self.assertTrue(configured._scriptlet_enabled())
        self.assertTrue(workspace.startswith('/mnt/nfs/preflight/ifoe_l2_connectivity_workspace/'))
        self.assertTrue(workspace.endswith('/l2_ping'))

    def test_batch_artifact_paths_are_stable_per_round_unlike_the_unbatched_path(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        self.assertEqual(
            check._batch_port_artifact_path(f'{TMP}/ws', '0001:01:00.1'),
            check._batch_port_artifact_path(f'{TMP}/ws', '0001:01:00.1'),
        )
        self.assertNotEqual(check._port_artifact_path('0001:01:00.1'), check._port_artifact_path('0001:01:00.1'))

    def test_parallel_per_bdf_subshells_preserve_framing_and_order(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        commands = [
            'sleep 0.05; echo bdf1_first',
            'echo bdf1_second; exit 2',
            'echo bdf2_first',
            'echo bdf2_second',
        ]
        bdfs = ['0001:04:00.1', '0001:04:00.1', '0002:04:00.1', '0002:04:00.1']
        script = check._build_ping_batch_script('nodeA', commands, bdfs=bdfs)
        self.assertIn('__cvs_pids+=($!)', script)

        output = self._run_script(script)
        blocks = check._parse_batch_blocks(output)
        self.assertTrue(check._batch_completed(output, check._marker_token()))
        self.assertEqual(sorted(blocks), ['0', '1', '2', '3'])
        self.assertEqual(blocks['0'], {'output': 'bdf1_first', 'exit_status': 0})
        self.assertEqual(blocks['1'], {'output': 'bdf1_second', 'exit_status': 2})
        self.assertEqual(blocks['2'], {'output': 'bdf2_first', 'exit_status': 0})
        self.assertEqual(blocks['3'], {'output': 'bdf2_second', 'exit_status': 0})

    def test_parallel_subshell_stderr_stays_out_of_framed_output(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        script = check._build_ping_batch_script(
            'nodeA',
            ['echo out_a; echo afm_diag_a >&2', 'echo out_b'],
            bdfs=['0001:04:00.1', '0002:04:00.1'],
        )
        self.assertNotIn('.out" 2>&1', script)
        self.assertIn('bdf_0.err', script)
        self.assertIn('bdf_1.err', script)
        self.assertEqual(script.count('\n(\n'), 2)
        script = script.replace('\n(\n', "\n(\n    printf '%s\\n' __cvs_stray_stderr__ >&2\n")

        result = self._run_script_result(script)
        self.assertNotIn('__cvs_stray_stderr__', result.stdout)
        self.assertIn('__cvs_stray_stderr__', result.stderr)
        self.assertTrue(check._batch_completed(result.stdout, check._marker_token()))
        self.assertEqual(
            check._parse_batch_blocks(result.stdout),
            {
                '0': {'output': 'out_a\nafm_diag_a', 'exit_status': 0},
                '1': {'output': 'out_b', 'exit_status': 0},
            },
        )

    def test_invocation_stderr_is_framed_identically_in_sequential_and_parallel_paths(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        commands = ['echo x; echo diag_x >&2', 'echo y']
        sequential = check._parse_batch_blocks(self._run_script(check._build_ping_batch_script('nodeA', commands)))
        parallel = check._parse_batch_blocks(
            self._run_script(check._build_ping_batch_script('nodeA', commands, bdfs=['b1', 'b2']))
        )
        self.assertEqual(sequential, parallel)

    def test_harvest_marks_invocation_without_result_block_as_failed(self):
        check = IfoeL2ConnectivityCheck(_make_orch(MagicMock()))
        token = check._marker_token()
        output = f'__CVS_IFOE_{token}_BEGIN__:0\nok\n__CVS_IFOE_{token}_END__:0:0\n__CVS_IFOE_{token}_DONE__\n'
        cells = [{'source_bdf': '0001:04:00.1', 'dst_accelerator': dst, 'selected_ports': [0]} for dst in (1, 2)]
        with (
            patch('cvs.lib.scriptlet.ScriptLet') as scriptlet_cls,
            patch.object(check, '_exec_all', return_value={}),
            patch.object(check, '_scriptlet_enabled', return_value=False),
        ):
            scriptlet_cls.return_value.__enter__.return_value.run_parallel_group.return_value = {'nodeA': output}
            executions = check._run_ping_batch({'nodeA': cells})

        self.assertEqual(executions[('nodeA', '0001:04:00.1', '1')]['exit_status'], 0)
        missing = executions[('nodeA', '0001:04:00.1', '2')]
        self.assertEqual(missing['exit_status'], -1)
        self.assertIn('marker missing from batch output', missing['batch_error'])


class TestL2PingConfigContract(unittest.TestCase):
    def test_schema_accepts_timeout_and_loss_overrides(self):
        config = PreflightConfigFile.model_validate(
            {
                'connectivity_check': {
                    'ifoe': {
                        'l2ping': {
                            'enabled': True,
                            'pings_per_port': 5,
                            'loss_threshold_pct': 3.0,
                            'ping_timeout': 600,
                        }
                    }
                }
            }
        )

        self.assertTrue(config.connectivity_check.ifoe.l2ping.enabled)
        self.assertEqual(config.connectivity_check.ifoe.l2ping.pings_per_port, 5)
        self.assertEqual(config.connectivity_check.ifoe.l2ping.loss_threshold_pct, 3.0)
        self.assertEqual(config.connectivity_check.ifoe.l2ping.ping_timeout, 600)

        with self.assertRaises(ValidationError):
            PreflightConfigFile.model_validate(
                {
                    'connectivity_check': {
                        'ifoe': {
                            'l2ping': {
                                'enabled': True,
                                'pings_per_port': 3,
                                'ssh_timeout': 600,
                            }
                        }
                    }
                }
            )

        with self.assertRaises(ValidationError):
            PreflightConfigFile.model_validate(
                {
                    'connectivity_check': {
                        'ifoe': {
                            'l2ping': {
                                'enabled': True,
                                'pings_per_port': 3,
                                'mesh_mode': 'full_mesh',
                            }
                        }
                    }
                }
            )

        with self.assertRaises(ValidationError):
            PreflightConfigFile.model_validate(
                {
                    'l2ping': {
                        'enabled': True,
                        'pings_per_port': 3,
                    }
                }
            )

    def test_preflight_entrypoint_uses_fixed_strict_policy(self):
        from cvs.tests.preflight import preflight_checks

        phdl = MagicMock()
        phdl.reachable_hosts = ['nodeA']
        orch = _make_orch(phdl)
        config = {
            'connectivity_check': {
                'ifoe': {
                    'l2ping': {
                        'enabled': True,
                        'pings_per_port': 5,
                    }
                }
            }
        }
        cluster = {'node_dict': {'nodeA': {}}}
        checker_results = {
            'nodeA': {
                'status': 'PASS',
                'errors': [],
                'accelerators': {},
                'coverage': {'complete': True},
            }
        }

        previous_results = dict(preflight_checks.preflight_results)
        preflight_checks.preflight_results.clear()
        try:
            with (
                patch.object(preflight_checks, 'IfoeL2ConnectivityCheck') as checker_cls,
                patch.object(preflight_checks, 'preflight_update_test_result'),
            ):
                checker_cls.return_value.run.return_value = checker_results
                preflight_checks.test_ifoe_l2_connectivity(orch, config, cluster)

            self.assertIs(checker_cls.call_args.args[0], orch)
            kwargs = checker_cls.call_args.kwargs
            self.assertEqual(kwargs['pings_per_port'], 5)
            self.assertEqual(kwargs['afmctl_path'], 'afmctl')
            self.assertEqual(kwargs['bdfs'], [])
            self.assertEqual(kwargs['mesh_mode'], 'full_mesh')
            self.assertEqual(kwargs['ports'], 'up')
            self.assertEqual(kwargs['traffic_types'], ['ifoe_req', 'ifoe_resp', 'non_ifoe'])
            self.assertEqual(kwargs['loss_threshold_pct'], 0.0)
            self.assertEqual(kwargs['ssh_timeout'], 600)
            self.assertTrue(kwargs['require_complete_coverage'])
            self.assertTrue(kwargs['strict_discovery'])
            self.assertFalse(kwargs['allow_text_fallback'])
            self.assertTrue(kwargs['skip_pass'])
            self.assertTrue(kwargs['use_sudo'])
            result = preflight_checks.preflight_results['ifoe_l2_connectivity']
            self.assertEqual(result['status'], 'PASS')
            self.assertEqual(result['failure_mode'], 'gate')
        finally:
            preflight_checks.preflight_results.clear()
            preflight_checks.preflight_results.update(previous_results)

    def test_preflight_entrypoint_honors_l2ping_timeout_and_loss_overrides(self):
        from cvs.tests.preflight import preflight_checks

        phdl = MagicMock()
        phdl.reachable_hosts = ['nodeA']
        orch = _make_orch(phdl)
        config = {
            'connectivity_check': {
                'ifoe': {
                    'l2ping': {
                        'enabled': True,
                        'pings_per_port': 3,
                        'ping_timeout': 900,
                        'loss_threshold_pct': 3.0,
                    }
                }
            }
        }
        cluster = {'node_dict': {'nodeA': {}}}
        checker_results = {
            'nodeA': {
                'status': 'PASS',
                'errors': [],
                'accelerators': {},
                'coverage': {'complete': True},
            }
        }

        previous_results = dict(preflight_checks.preflight_results)
        preflight_checks.preflight_results.clear()
        try:
            with (
                patch.object(preflight_checks, 'IfoeL2ConnectivityCheck') as checker_cls,
                patch.object(preflight_checks, 'preflight_update_test_result'),
            ):
                checker_cls.return_value.run.return_value = checker_results
                preflight_checks.test_ifoe_l2_connectivity(orch, config, cluster)

            self.assertIs(checker_cls.call_args.args[0], orch)
            kwargs = checker_cls.call_args.kwargs
            self.assertEqual(kwargs['ssh_timeout'], 900)
            self.assertEqual(kwargs['loss_threshold_pct'], 3.0)
            result = preflight_checks.preflight_results['ifoe_l2_connectivity']
            self.assertEqual(result['ping_timeout'], 900)
            self.assertEqual(result['loss_threshold_pct'], 3.0)
        finally:
            preflight_checks.preflight_results.clear()
            preflight_checks.preflight_results.update(previous_results)

    def test_disabled_l2ping_skips_without_constructing_checker(self):
        from cvs.tests.preflight import preflight_checks

        phdl = MagicMock()
        phdl.reachable_hosts = ['nodeA']
        previous_results = dict(preflight_checks.preflight_results)
        preflight_checks.preflight_results.clear()
        try:
            with (
                patch.object(preflight_checks, 'IfoeL2ConnectivityCheck') as checker_cls,
                patch.object(preflight_checks, 'preflight_update_test_result'),
            ):
                preflight_checks.test_ifoe_l2_connectivity(
                    _make_orch(phdl),
                    {
                        'connectivity_check': {
                            'ifoe': {
                                'l2ping': {'enabled': False, 'pings_per_port': 3},
                            }
                        }
                    },
                    {'node_dict': {'nodeA': {}}},
                )

            checker_cls.assert_not_called()
            result = preflight_checks.preflight_results['ifoe_l2_connectivity']
            self.assertTrue(result['skipped'])
            self.assertEqual(result['mode'], 'skip')
        finally:
            preflight_checks.preflight_results.clear()
            preflight_checks.preflight_results.update(previous_results)

    def test_report_includes_customer_ping_count(self):
        results = {
            'status': 'PASS',
            'pings_per_port': 5,
            'node_results': {
                'nodeA': {
                    'status': 'PASS',
                    'errors': [],
                    'accelerators': {},
                    'port_inventory': {},
                    'coverage': {'complete': True},
                }
            },
            'coverage': {'complete': True},
        }
        generator = PreflightReportGenerator(MagicMock(), {'ifoe_l2_connectivity': results}, {})

        html_report = generator._generate_ifoe_l2_html(results)

        self.assertIn('pings per port: <code>5</code>', html_report)


if __name__ == '__main__':
    unittest.main()
