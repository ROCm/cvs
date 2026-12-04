'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Kernel command line check (test_host_kernel_params).

Match is per parameter, so ``amd_iommu=pt`` does not satisfy ``iommu=pt``. The kernel
adds up the options of a comma-list key given several times (``pci=realloc=off pci=bfsort``),
so those options are merged. For any other key the last occurrence wins.
'''

import shlex

from cvs.lib.preflight.host_readiness_base import HostReadinessCheck, first_marker, new_found, parse_markers
from cvs.parsers.schemas import HOST_KERNEL_DRIFT_IGNORE_DEFAULT, HOST_KERNEL_REQUIRED_DEFAULT

# The kernel accumulates the options of these keys across separate arguments, so they are
# merged here instead of letting the last occurrence win.
COMMA_KEYS = ('pci', 'modprobe.blacklist', 'module_blacklist', 'intel_iommu', 'amd_iommu')

# The command line accepts words or digits, while /proc/sys/kernel/numa_balancing holds a digit;
# this maps both spellings to on or off so they can be compared.
NUMA_BALANCING_STATES = {'disable': False, '0': False, 'enable': True, '1': True}

PRODUCT_NAME_PROBE = 'echo "PRODUCT_NAME=$(cat /sys/class/dmi/id/product_name 2>/dev/null)"'


def merge_options(values):
    '''Join the values of a comma-list key given several times, keeping first-seen order.'''
    if all(value is None for value in values):
        return None
    options = []
    for value in values:
        for option in (value or '').split(','):
            if option and option not in options:
                options.append(option)
    return ','.join(options)


def parse_cmdline(text):
    '''Return ``(params, duplicates)`` for a kernel command line.

    ``params`` maps a key to its last value, or None for a bare key; a comma-list key maps to
    the merged options of all its occurrences. ``duplicates`` maps a scalar key given more
    than once with different values to those values.
    '''
    try:
        tokens = shlex.split(text)
    except ValueError:
        tokens = text.split()
    seen = {}
    for token in tokens:
        key, separator, value = token.partition('=')
        seen.setdefault(key, []).append(value if separator else None)
    params = {key: merge_options(values) if key in COMMA_KEYS else values[-1] for key, values in seen.items()}
    duplicates = {key: values for key, values in seen.items() if key not in COMMA_KEYS and len(set(values)) > 1}
    return params, duplicates


def options_of(params, key):
    '''The comma options of ``key``, or an empty set when it is absent or has no value.'''
    value = params.get(key)
    return set(value.split(',')) if value else set()


def numa_states(tokens):
    '''``[(token, enabled)]`` for the numa_balancing tokens whose value names a runtime state.'''
    states = []
    for token in tokens:
        key, _, value = token.partition('=')
        if key == 'numa_balancing' and value in NUMA_BALANCING_STATES:
            states.append((token, NUMA_BALANCING_STATES[value]))
    return states


def token_present(params, token):
    '''True when ``token`` (``key``, ``key=value`` or ``key=opt1,opt2``) is on the command line.'''
    key, separator, value = token.partition('=')
    if key not in params:
        return False
    if not separator:
        return True
    actual = params[key]
    if actual is None:
        return False
    if key in COMMA_KEYS:
        return set(value.split(',')) <= set(actual.split(','))
    return actual == value


def found_text(params, key):
    if key not in params:
        return 'absent'
    return 'present without a value' if params[key] is None else params[key]


def check_tokens(params, required, forbidden):
    '''Return the mismatch messages for the required and forbidden tokens.'''
    mismatches = []
    for token in required:
        if not token_present(params, token):
            key = token.partition('=')[0]
            mismatches.append(f'Kernel parameter {token} is not set (found: {found_text(params, key)})')
    for token in forbidden:
        if token_present(params, token):
            mismatches.append(f'Kernel parameter {token} is set but must not be')
    return mismatches


class KernelParamsCheck(HostReadinessCheck):
    label = 'Host Kernel Parameters'

    def __init__(
        self,
        orch,
        required=None,
        required_intel=None,
        required_amd=None,
        forbidden=None,
        drift_ignore=None,
        on_mismatch='fail',
        drift='off',
        group_of=None,
        config_dict=None,
    ):
        super().__init__(orch, on_mismatch, drift, group_of, config_dict)
        self.required = list(HOST_KERNEL_REQUIRED_DEFAULT if required is None else required)
        self.required_intel = list(['intel_iommu=on'] if required_intel is None else required_intel)
        self.required_amd = list(required_amd or [])
        self.forbidden = list(forbidden or [])
        self.drift_ignore = set(HOST_KERNEL_DRIFT_IGNORE_DEFAULT if drift_ignore is None else drift_ignore)

    def build_command(self):
        return '; '.join(
            [
                'echo "CMDLINE=$(cat /proc/cmdline 2>/dev/null)"',
                "echo \"CPU_VENDOR=$(grep -m1 '^vendor_id' /proc/cpuinfo 2>/dev/null | sed 's/.*:[[:space:]]*//')\"",
                'echo "NUMA_BALANCING=$(cat /proc/sys/kernel/numa_balancing 2>/dev/null)"',
                'echo "AMDGPU_INITSTATE=$(cat /sys/module/amdgpu/initstate 2>/dev/null)"',
                PRODUCT_NAME_PROBE,
            ]
        )

    def _vendor_tokens(self, vendor, found):
        lowered = vendor.lower()
        if 'intel' in lowered:
            return self.required_intel
        if 'amd' in lowered:
            return self.required_amd
        if self.required_intel or self.required_amd:
            seen = f'"{vendor}"' if vendor else 'nothing'
            found['errors'].append(
                f'Cannot tell the CPU vendor from /proc/cpuinfo (found: {seen}), so required_intel and '
                'required_amd cannot be checked; set both to [] to skip them'
            )
        return []

    def _signature(self, params):
        signature = {}
        for key, value in params.items():
            if key in self.drift_ignore:
                continue
            if key in COMMA_KEYS:
                shown = sorted(options_of(params, key))
            else:
                shown = 'set' if value is None else value
            signature[f'Kernel parameter {key}'] = shown
        return signature

    def _check_numa_balancing(self, markers, required, found):
        wanted = numa_states(required)
        banned = numa_states(self.forbidden)
        if not wanted and not banned:
            return
        numa = first_marker(markers, 'NUMA_BALANCING', '').strip()
        if not numa:
            found['errors'].append('Cannot read /proc/sys/kernel/numa_balancing')
            return
        enabled = numa != '0'
        shown = f'NUMA balancing is {"on" if enabled else "off"} (/proc/sys/kernel/numa_balancing is {numa})'
        for _, state in wanted:
            if state != enabled:
                found['mismatches'].append(f'{shown}, expected {int(state)}')
        for token, state in banned:
            if state == enabled:
                found['mismatches'].append(f'{shown} but {token} is forbidden')

    def evaluate_node(self, node, output):
        markers = parse_markers(output)
        found = new_found()
        product = first_marker(markers, 'PRODUCT_NAME', '').strip()
        if product:
            found['details']['product_name'] = product
        cmdline = first_marker(markers, 'CMDLINE', '').strip()
        if not cmdline:
            found['errors'].append('Cannot read /proc/cmdline: it is empty or missing')
            return found
        params, duplicates = parse_cmdline(cmdline)
        vendor = first_marker(markers, 'CPU_VENDOR', '').strip()
        required = list(dict.fromkeys(self.required + self._vendor_tokens(vendor, found)))
        found['details']['cmdline'] = cmdline
        found['details']['cpu_vendor'] = vendor

        found['mismatches'].extend(check_tokens(params, required, self.forbidden))
        for key, values in duplicates.items():
            shown = ', '.join('' if value is None else value for value in values)
            found['warnings'].append(f'Kernel parameter {key} is given more than once ({shown}); the last one applies')

        self._check_numa_balancing(markers, required, found)

        blacklisted = options_of(params, 'modprobe.blacklist') | options_of(params, 'module_blacklist')
        if 'amdgpu' in blacklisted:
            initstate = first_marker(markers, 'AMDGPU_INITSTATE', '').strip()
            if initstate != 'live':
                found['errors'].append(
                    'amdgpu is blacklisted on the kernel command line but the module is not loaded '
                    f'(initstate: {initstate or "unreadable"}); something must load it after boot'
                )

        found['signature'] = self._signature(params)
        return found
