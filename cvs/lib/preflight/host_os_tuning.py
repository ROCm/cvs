'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

OS tuning check (test_host_os_tuning).

Reads the cpuidle ``disable`` files directly, so ``cpupower`` is not required.
'''

import re

from cvs.lib.preflight.host_kernel_params import PRODUCT_NAME_PROBE, check_tokens, parse_cmdline
from cvs.lib.preflight.host_readiness_base import HostReadinessCheck, first_marker, new_found, parse_markers

_CPU = '/sys/devices/system/cpu'
_DISABLE_RE = re.compile(r'cpu(\d+)/cpuidle/state(\d+)/disable:(\S*)')
_NAME_RE = re.compile(r'cpuidle/state(\d+)/name:(.*)')
_GOVERNOR_RE = re.compile(r'cpu(\d+)/cpufreq/scaling_governor:(\S*)')


def parse_idle_states(markers):
    '''Return ``({state: {cpu: disable_value}}, {state: name})``.'''
    states = {}
    for value in markers.get('IDLE_DISABLE', []):
        match = _DISABLE_RE.search(value)
        if match:
            states.setdefault(int(match.group(2)), {})[int(match.group(1))] = match.group(3)
    names = {}
    for value in markers.get('IDLE_NAME', []):
        match = _NAME_RE.search(value)
        if match:
            names[int(match.group(1))] = match.group(2).strip()
    return states, names


def parse_governors(markers):
    '''Return ``{cpu: governor}``.'''
    governors = {}
    for value in markers.get('GOVERNOR', []):
        match = _GOVERNOR_RE.search(value)
        if match:
            governors[int(match.group(1))] = match.group(2)
    return governors


def _state_label(index, names):
    return f'{index} ({names[index]})' if names.get(index) else str(index)


class OsTuningCheck(HostReadinessCheck):
    label = 'Host OS Tuning'

    def __init__(
        self,
        orch,
        disable_idle_states_from=2,
        max_cstate_params=None,
        cpu_governor=None,
        on_mismatch='fail',
        drift='off',
        group_of=None,
        config_dict=None,
    ):
        super().__init__(orch, on_mismatch, drift, group_of, config_dict)
        self.disable_idle_states_from = disable_idle_states_from
        self.max_cstate_params = list(max_cstate_params or [])
        self.cpu_governor = cpu_governor

    def build_command(self):
        return '; '.join(
            [
                f'echo "CPUIDLE_DRIVER=$(cat {_CPU}/cpuidle/current_driver 2>/dev/null)"',
                f"grep -H . {_CPU}/cpu*/cpuidle/state*/disable 2>/dev/null | sed 's/^/IDLE_DISABLE=/'",
                f"grep -H . {_CPU}/cpu0/cpuidle/state*/name 2>/dev/null | sed 's/^/IDLE_NAME=/'",
                f"grep -H . {_CPU}/cpu*/cpufreq/scaling_governor 2>/dev/null | sed 's/^/GOVERNOR=/'",
                'echo "CMDLINE=$(cat /proc/cmdline 2>/dev/null)"',
                PRODUCT_NAME_PROBE,
            ]
        )

    def _check_idle_states(self, states, names, driver, found):
        if not states:
            if driver in ('', 'none'):
                found['details']['note'] = 'No cpuidle driver; idle states not checked'
            else:
                found['errors'].append(f'cpuidle driver {driver} is loaded but its state files cannot be read')
            return
        for index in sorted(states):
            if index < self.disable_idle_states_from:
                continue
            cpus = states[index]
            enabled = [cpu for cpu, value in cpus.items() if value != '1']
            if enabled:
                found['mismatches'].append(
                    f'CPU idle state {_state_label(index, names)} is enabled on {len(enabled)} of {len(cpus)} CPUs; '
                    f'disable it with: cpupower idle-set -d {index}'
                )

    def _check_governor(self, governors, found):
        if not governors:
            found['mismatches'].append(
                f'CPU governor is not readable (no cpufreq scaling_governor); expected {self.cpu_governor}'
            )
            return
        wrong = [cpu for cpu, governor in governors.items() if governor != self.cpu_governor]
        if wrong:
            shown = ', '.join(sorted({governors[cpu] for cpu in wrong}))
            found['mismatches'].append(
                f'CPU governor is {shown} on {len(wrong)} of {len(governors)} CPUs, expected {self.cpu_governor}'
            )

    def _signature(self, states, names, governors):
        signature = {}
        for index in sorted(states):
            values = list(states[index].values())
            if all(value == '1' for value in values):
                shown = 'disabled'
            elif not any(value == '1' for value in values):
                shown = 'enabled'
            else:
                shown = 'partly disabled'
            signature[f'CPU idle state {_state_label(index, names)}'] = shown
        if governors:
            signature['CPU governor'] = ','.join(sorted(set(governors.values())))
        return signature

    def evaluate_node(self, node, output):
        markers = parse_markers(output)
        found = new_found()
        product = first_marker(markers, 'PRODUCT_NAME', '').strip()
        if product:
            found['details']['product_name'] = product
        driver = first_marker(markers, 'CPUIDLE_DRIVER', '').strip()
        states, names = parse_idle_states(markers)
        governors = parse_governors(markers)
        found['details']['cpuidle_driver'] = driver

        if self.disable_idle_states_from is not None:
            self._check_idle_states(states, names, driver, found)
        if self.cpu_governor:
            self._check_governor(governors, found)
        if self.max_cstate_params:
            cmdline = first_marker(markers, 'CMDLINE', '').strip()
            if not cmdline:
                found['errors'].append('Cannot read /proc/cmdline: it is empty or missing')
            else:
                params, _ = parse_cmdline(cmdline)
                found['mismatches'].extend(check_tokens(params, self.max_cstate_params, []))

        found['signature'] = self._signature(states, names, governors)
        return found
