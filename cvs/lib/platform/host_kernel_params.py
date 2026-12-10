'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Kernel command line check (test_host_kernel_params).

The line is read the way the kernel reads it (``next_arg`` and ``parse_args``): only
double quotes group words, a lone ``--`` ends the kernel's arguments, and ``-`` and ``_``
are the same in a parameter name but not in a value. Match is per parameter, so
``amd_iommu=pt`` does not satisfy ``iommu=pt``. The last occurrence of a key wins.
Option-list keys (``pci``, ``intel_iommu``, ``amd_iommu``) are resolved per option
instead: ``pci=realloc=off pci=bfsort`` sets both options, while
``pci=realloc=off pci=realloc=on`` leaves realloc on. Module blacklists add up.
'''

from cvs.lib.platform.host_readiness_base import HostReadinessCheck, first_marker, new_found, parse_markers

# The kernel parses each argument of these keys on its own, so a later option overrides an
# earlier option of the same name but leaves the other options in place.
OPTION_KEYS = ('pci', 'intel_iommu', 'amd_iommu')

# Every module named in any of these arguments stays blacklisted.
LIST_KEYS = ('modprobe.blacklist', 'module_blacklist')

# Options that switch the same setting, so the later one cancels the earlier one. A generic
# "no" prefix rule would be wrong: pci=nomsi is not the opposite of a pci=msi option.
EXCLUSIVE_OPTIONS = {
    'pci': (('bfsort', 'nobfsort'),),
    'intel_iommu': (('on', 'off'), ('sm_on', 'sm_off')),
    'amd_iommu': (('pgtbl_v1', 'pgtbl_v2'),),
}

# The command line accepts words or digits, while /proc/sys/kernel/numa_balancing holds a digit;
# this maps both spellings to on or off so they can be compared.
NUMA_BALANCING_STATES = {'disable': False, '0': False, 'enable': True, '1': True}


def normalize_key(key):
    '''The kernel treats ``-`` and ``_`` alike in a parameter name; a value is left alone.'''
    return key.replace('-', '_')


def split_cmdline(text):
    '''Split a command line into ``(key, value)`` pairs the way the kernel's ``next_arg`` does.

    Words are separated by whitespace outside double quotes. A double quote is dropped from the
    start of an argument and of a value, along with the closing one. Single quotes and
    backslashes mean nothing. ``value`` is None when the argument has no ``=``.
    '''
    pairs = []
    position = 0
    while True:
        while position < len(text) and text[position].isspace():
            position += 1
        if position == len(text):
            return pairs
        quoted = text[position] == '"'
        in_quote = quoted
        begin = position + 1 if quoted else position
        end = begin
        eq_offset = 0
        while end < len(text) and not (text[end].isspace() and not in_quote):
            if not eq_offset and text[end] == '=':
                eq_offset = end - begin
            if text[end] == '"':
                in_quote = not in_quote
            end += 1
        argument = text[begin:end]
        position = end
        strip_last = quoted and argument.endswith('"')
        if eq_offset:
            key, value = argument[:eq_offset], argument[eq_offset + 1 :]
            if value.startswith('"'):
                value = value[1:]
                strip_last = strip_last or argument.endswith('"')
        else:
            key, value = argument, None
        if strip_last:
            if value is None:
                key = key[:-1]
            else:
                value = value[:-1]
        pairs.append((key, value))


def split_option(key, option):
    '''Return ``(name, value)`` for one option; a bare ``pci=realloc`` means ``realloc=on``.'''
    name, separator, value = option.partition('=')
    if separator:
        return name, value
    if key == 'pci' and name == 'realloc':
        return name, 'on'
    return name, None


def _exclusive_partner(key, name):
    for pair in EXCLUSIVE_OPTIONS.get(key, ()):
        if name in pair:
            return pair[1] if name == pair[0] else pair[0]
    return None


def resolve_options(key, values):
    '''Return ``(options, conflicts)`` for every occurrence of an option-list key.

    ``options`` maps each option name to its value (None for a flag), in order of last
    setting. ``conflicts`` lists, per option, the settings when a later one changed it.
    '''
    options = {}
    history = {}
    for value in values:
        for option in (value or '').split(','):
            if not option:
                continue
            name, setting = split_option(key, option)
            partner = _exclusive_partner(key, name)
            slot = tuple(sorted((name, partner))) if partner else name
            shown = option if setting is None or partner else f'{name}={setting}'
            history.setdefault(slot, []).append(shown)
            if partner:
                options.pop(partner, None)
            options.pop(name, None)
            options[name] = setting
    conflicts = {slot: shown for slot, shown in history.items() if len(set(shown)) > 1}
    return options, conflicts


def parse_cmdline(text):
    '''Return ``(params, duplicates)`` for a kernel command line.

    ``params`` maps a scalar key to its last value (None for a bare key), an option-list key
    to its resolved ``{option: value}``, and a blacklist key to the set of modules named.
    ``duplicates`` is a list of ``(name, values)`` for each key or option given more than
    once with different values; the last of the values applies.
    '''
    seen = {}
    for key, value in split_cmdline(text):
        if key == '--' and value is None:
            break
        seen.setdefault(normalize_key(key), []).append(value)
    params = {}
    duplicates = []
    for key, values in seen.items():
        if key in OPTION_KEYS:
            params[key], conflicts = resolve_options(key, values)
            for slot, shown in conflicts.items():
                name = '/'.join(slot) if isinstance(slot, tuple) else slot
                duplicates.append((f'{key} option {name}', shown))
        elif key in LIST_KEYS:
            params[key] = {module for value in values for module in (value or '').split(',') if module}
        else:
            params[key] = values[-1]
            if len(set(values)) > 1:
                duplicates.append((key, ['' if value is None else value for value in values]))
    return params, duplicates


def blacklisted_modules(params):
    return set().union(*(params.get(key, set()) for key in LIST_KEYS))


def numa_states(tokens):
    '''``[(token, enabled)]`` for the numa_balancing tokens whose value names a runtime state.'''
    states = []
    for token in tokens:
        key, _, value = token.partition('=')
        if normalize_key(key) == 'numa_balancing' and value in NUMA_BALANCING_STATES:
            states.append((token, NUMA_BALANCING_STATES[value]))
    return states


def token_present(params, token):
    '''True when ``token`` (``key``, ``key=value`` or ``key=opt1,opt2``) is on the command line.'''
    key, separator, value = token.partition('=')
    key = normalize_key(key)
    if key not in params:
        return False
    if not separator:
        return True
    actual = params[key]
    if key in OPTION_KEYS:
        wanted = [split_option(key, option) for option in value.split(',') if option]
        return all(name in actual and actual[name] == setting for name, setting in wanted)
    if key in LIST_KEYS:
        return {module for module in value.split(',') if module} <= actual
    return actual == value


def format_param(key, actual):
    '''One key's resolved value as text, in command line spelling.'''
    if key in OPTION_KEYS:
        return ','.join(name if setting is None else f'{name}={setting}' for name, setting in actual.items())
    if key in LIST_KEYS:
        return ','.join(sorted(actual))
    return actual


def found_text(params, key):
    key = normalize_key(key)
    if key not in params:
        return 'absent'
    return format_param(key, params[key]) or 'present without a value'


def check_tokens(params, required, forbidden):
    '''Return the mismatch messages for the required and forbidden tokens.

    numa_balancing tokens that name a runtime state are left to the /proc check.
    '''
    numa_tokens = {token for token, _ in numa_states(list(required) + list(forbidden))}
    mismatches = []
    for token in required:
        if token not in numa_tokens and not token_present(params, token):
            key = token.partition('=')[0]
            mismatches.append(f'Kernel parameter {token} is not set (found: {found_text(params, key)})')
    for token in forbidden:
        if token not in numa_tokens and token_present(params, token):
            mismatches.append(f'Kernel parameter {token} is set but must not be')
    return mismatches


def check_optional(params, optional):
    '''Return a warning for each optional token that is not on the command line.

    numa_balancing tokens that name a runtime state are left to the /proc check.
    '''
    numa_tokens = {token for token, _ in numa_states(optional)}
    return [
        f'Optional kernel parameter {token} is not set (found: {found_text(params, token.partition("=")[0])})'
        for token in optional
        if token not in numa_tokens and not token_present(params, token)
    ]


class KernelParamsCheck(HostReadinessCheck):
    label = 'Host Kernel Parameters'

    def __init__(self, orch, settings):
        super().__init__(orch, settings)
        self.required = list(settings.required)
        self.required_intel = list(settings.required_intel)
        self.required_amd = list(settings.required_amd)
        self.optional = list(settings.optional)
        self.forbidden = list(settings.forbidden)
        self.drift_ignore = {normalize_key(key) for key in settings.drift_ignore}

    def validate_host_config(self, config_dict):
        '''``host.pci_realloc`` and a required ``pci=realloc=`` token must ask for the same value.'''
        wanted = str((config_dict or {}).get('pci_realloc', '')).strip().lower()
        if not wanted:
            return
        for token in self.required + self.required_intel + self.required_amd:
            key, _, value = token.partition('=')
            if normalize_key(key) != 'pci':
                continue
            for option in value.split(','):
                name, setting = split_option('pci', option)
                if name == 'realloc' and setting.lower() != wanted:
                    raise ValueError(
                        f'host.pci_realloc is "{wanted}" but kernel_params requires pci=realloc={setting}; '
                        'set both to the same value'
                    )

    def build_command(self):
        return '; '.join(
            [
                'echo "CMDLINE=$(cat /proc/cmdline 2>/dev/null)"',
                "echo \"CPU_VENDOR=$(grep -m1 '^vendor_id' /proc/cpuinfo 2>/dev/null | sed 's/.*:[[:space:]]*//')\"",
                'echo "NUMA_BALANCING=$(cat /proc/sys/kernel/numa_balancing 2>/dev/null)"',
                'echo "AMDGPU_INITSTATE=$(cat /sys/module/amdgpu/initstate 2>/dev/null)"',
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
            if key in OPTION_KEYS:
                shown = sorted(format_param(key, {name: setting}) for name, setting in value.items())
            elif key in LIST_KEYS:
                shown = sorted(value)
            else:
                shown = 'set' if value is None else value
            signature[f'Kernel parameter {key}'] = shown
        return signature

    def _check_numa_balancing(self, markers, params, required, optional, found):
        '''Judge numa_balancing tokens by the running kernel, which also reflects a sysctl setting.'''
        wanted = numa_states(required)
        banned = numa_states(self.forbidden)
        hoped = numa_states(optional)
        if not wanted and not banned and not hoped:
            return
        numa = first_marker(markers, 'NUMA_BALANCING', '').strip()
        if not numa:
            if wanted or banned:
                found['errors'].append('Cannot read /proc/sys/kernel/numa_balancing')
            return
        enabled = numa != '0'
        shown = f'NUMA balancing is {"on" if enabled else "off"} (/proc/sys/kernel/numa_balancing is {numa})'
        for token, state in wanted:
            if state != enabled:
                found['mismatches'].append(f'{shown}, but {token} is required')
            elif not token_present(params, token):
                found['warnings'].append(
                    f'{shown}, but {token} is not on the kernel command line '
                    f'(found: {found_text(params, "numa_balancing")}); a sysctl setting must keep it after a reboot'
                )
        for token, state in banned:
            if state == enabled:
                found['mismatches'].append(f'{shown}, but {token} is forbidden')
            elif token_present(params, token):
                found['warnings'].append(f'{token} is on the kernel command line, but {shown}')
        for token, state in hoped:
            if state != enabled:
                found['warnings'].append(f'{shown}, but optional {token} is not met')

    def evaluate_node(self, node, output):
        markers = parse_markers(output)
        found = new_found()
        cmdline = first_marker(markers, 'CMDLINE', '').strip()
        if not cmdline:
            found['errors'].append('Cannot read /proc/cmdline: it is empty or missing')
            return found
        params, duplicates = parse_cmdline(cmdline)
        vendor = first_marker(markers, 'CPU_VENDOR', '').strip()
        required = list(dict.fromkeys(self.required + self._vendor_tokens(vendor, found)))
        found['details']['cmdline'] = cmdline
        found['details']['cpu_vendor'] = vendor

        optional = [token for token in self.optional if token not in required]

        found['mismatches'].extend(check_tokens(params, required, self.forbidden))
        found['warnings'].extend(check_optional(params, optional))
        for name, values in duplicates:
            found['warnings'].append(
                f'Kernel parameter {name} is given more than once ({", ".join(values)}); the last one applies'
            )

        self._check_numa_balancing(markers, params, required, optional, found)

        if 'amdgpu' in blacklisted_modules(params):
            initstate = first_marker(markers, 'AMDGPU_INITSTATE', '').strip()
            if initstate != 'live':
                found['errors'].append(
                    'amdgpu is blacklisted on the kernel command line but the module is not loaded '
                    f'(initstate: {initstate or "unreadable"}); something must load it after boot'
                )

        found['signature'] = self._signature(params)
        return found
