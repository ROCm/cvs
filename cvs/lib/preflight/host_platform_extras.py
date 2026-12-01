'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Platform extras check (test_host_platform_extras).

One probe covers Large BAR, AtomicOps, ``cwsr_enable``, login limits, RDMA modules
and, when enabled, a ROCm library dependency scan. Each part is switchable.
'''

import re

from cvs.lib.preflight.host_readiness_base import HostReadinessCheck, denied_lines, new_found, parse_markers, to_number

_UNLIMITED = ('unlimited', '-1', 'infinity')
_LIMIT_LINE_RE = re.compile(r'^(/[^:]*):(.*)$')
_BAR_RE = re.compile(r'^([^:]+):(\d*):(\d*)$')


def parse_limit_entries(markers):
    '''Return ``[{domain, type, item, value, source}, ...]`` in the order pam_limits reads them.'''
    entries = []
    for line in markers.get('LIMITS_LINE', []):
        located = _LIMIT_LINE_RE.match(line)
        if not located:
            continue
        parts = located.group(2).split('#', 1)[0].split()
        if len(parts) < 4 or parts[1] not in ('soft', 'hard', '-'):
            continue
        entries.append(
            {'domain': parts[0], 'type': parts[1], 'item': parts[2], 'value': parts[3], 'source': located.group(1)}
        )
    return entries


def _rank(domain, user, groups):
    '''pam_limits precedence: the user beats one of the user's groups, which beats ``*``. Root ignores the last two.'''
    if domain == user:
        return 3
    if user == 'root':
        return 0
    if domain.startswith('@') and domain[1:] in groups:
        return 2
    if domain == '*':
        return 1
    return 0


def effective_limits(entries, user, groups):
    '''Return ``{(item, 'soft'|'hard'): (value, source)}``. The later line of the same rank wins; ``-`` sets both.'''
    best = {}
    for entry in entries:
        rank = _rank(entry['domain'], user, groups)
        if not rank:
            continue
        kinds = ('soft', 'hard') if entry['type'] == '-' else (entry['type'],)
        for kind in kinds:
            key = (entry['item'], kind)
            if key not in best or rank >= best[key][0]:
                best[key] = (rank, entry['value'], entry['source'])
    return {key: (value, source) for key, (rank, value, source) in best.items()}


def _is_unlimited(value):
    return str(value).lower() in _UNLIMITED


def _limit_ok(item, value, nofile_min):
    if item == 'memlock':
        return _is_unlimited(value)
    if _is_unlimited(value):
        return True
    number = to_number(value)
    return number is not None and number >= nofile_min


class PlatformExtrasCheck(HostReadinessCheck):
    label = 'Host Platform Extras'

    def __init__(
        self,
        orch,
        large_bar=True,
        atomic_ops=True,
        cwsr_enable=None,
        limits=None,
        rdma_modules=None,
        rocm_lib_deps=None,
        rocm_path='/opt/rocm',
        on_mismatch='fail',
        config_dict=None,
    ):
        super().__init__(orch, on_mismatch, 'off', None, config_dict)
        self.large_bar = large_bar
        self.atomic_ops = atomic_ops
        self.cwsr_enable = cwsr_enable
        self.limits = limits
        self.rdma_modules = list(rdma_modules or [])
        self.rocm_lib_deps = rocm_lib_deps if rocm_lib_deps and rocm_lib_deps.get('enabled') else None
        self.rocm_path = rocm_path
        if self.rocm_lib_deps:
            self.probe_timeout = 120 + int(self.rocm_lib_deps.get('timeout_sec', 120))

    def _bar_probe(self):
        return (
            'for d in /sys/class/drm/card*/device; do '
            '[ "$(cat "$d/vendor" 2>/dev/null)" = 0x1002 ] && [ -r "$d/mem_info_vram_total" ] && '
            'echo "BAR=$(basename "$(dirname "$d")"):$(cat "$d/mem_info_vram_total"):'
            '$(cat "$d/mem_info_vis_vram_total" 2>/dev/null)"; done'
        )

    def _atomic_probe(self):
        return (
            'if command -v lspci >/dev/null 2>&1; then '
            "for bdf in $(lspci -D -d 1002: 2>/dev/null | grep -E 'Display controller|Processing accelerators' "
            "| cut -d' ' -f1); do "
            'if _o=$(sudo -n lspci -vvv -s "$bdf" 2>&1); then '
            'echo "ATOMIC=$bdf|$(printf "%s\\n" "$_o" | grep -m1 -o "AtomicOpsCtl:.*")"; '
            'else printf "CVS_CMD_DENIED sudo -n lspci -vvv -s %s: %s\\n" "$bdf" "$(printf "%s" "$_o" | head -n 1)"; fi; '
            'done; else echo "LSPCI_MISSING=1"; fi'
        )

    def _limits_probe(self):
        return (
            'echo "LIMITS_USER=$(id -un)"; echo "LIMITS_GROUPS=$(id -Gn)"; '
            "grep -H -v -E '^[[:space:]]*(#|$)' /etc/security/limits.conf /etc/security/limits.d/*.conf 2>/dev/null "
            "| sed 's/^/LIMITS_LINE=/'"
        )

    def _rdma_probe(self):
        modules = ' '.join(self.rdma_modules)
        return (
            f'for m in {modules}; do if [ -d /sys/module/$m ]; then echo "RDMA_MOD=$m:1"; else echo "RDMA_MOD=$m:0"; fi; done; '
            'echo "RDMA_DEVICES=$(ls /sys/class/infiniband 2>/dev/null | wc -l)"'
        )

    def _ldd_probe(self):
        depth = int(self.rocm_lib_deps.get('max_depth', 2))
        seconds = int(self.rocm_lib_deps.get('timeout_sec', 120))
        return (
            f"timeout {seconds} find {self.rocm_path}/lib -maxdepth {depth} -type f -name '*.so*' "
            '-exec sh -c \'ldd "$1" 2>/dev/null | grep "not found" | sed "s|^|LDD_MISSING=$1: |"\' _ {} \\; ; '
            '[ $? -eq 124 ] && echo "LDD_TIMEOUT=1"'
        )

    def build_command(self):
        parts = []
        if self.large_bar:
            parts.append(self._bar_probe())
        if self.atomic_ops:
            parts.append(self._atomic_probe())
        parts.append('echo "CWSR=$(cat /sys/module/amdgpu/parameters/cwsr_enable 2>/dev/null)"')
        if self.limits:
            parts.append(self._limits_probe())
        if self.rdma_modules:
            parts.append(self._rdma_probe())
        if self.rocm_lib_deps:
            parts.append(self._ldd_probe())
        return '; '.join(parts)

    def _check_bar(self, markers, found):
        gpus = [_BAR_RE.match(line) for line in markers.get('BAR', [])]
        gpus = [gpu for gpu in gpus if gpu]
        if not gpus:
            found['errors'].append('No AMD GPU memory info (mem_info_vram_total) was found under /sys/class/drm')
            return
        for card, total, visible in (gpu.groups() for gpu in gpus):
            if not total or not visible:
                found['errors'].append(f'{card}: mem_info_vram_total or mem_info_vis_vram_total is unreadable')
            elif int(visible) != int(total):
                found['mismatches'].append(
                    f'{card}: CPU-visible VRAM is {int(visible)} bytes but total VRAM is {int(total)}; '
                    'enable Resizable BAR and Above 4G decoding in the BIOS'
                )

    def _check_atomic(self, markers, output, found):
        if denied_lines(output):
            found['errors'].append(
                'sudo -n lspci was refused, so AtomicOps cannot be checked; '
                'allow passwordless sudo for lspci or set platform_extras.atomic_ops to false'
            )
            return
        if 'LSPCI_MISSING' in markers:
            found['errors'].append('lspci was not found, so AtomicOps cannot be checked')
            return
        functions = markers.get('ATOMIC', [])
        if not functions:
            found['errors'].append('lspci found no AMD display or accelerator function, so AtomicOps cannot be checked')
            return
        for entry in functions:
            bdf, _, control = entry.partition('|')
            if 'ReqEn+' not in control:
                shown = control.strip() or 'AtomicOpsCtl not reported'
                found['mismatches'].append(
                    f'AtomicOps is not enabled on {bdf} ({shown}); AtomicOpsCtl must contain ReqEn+'
                )

    def _check_cwsr(self, markers, found):
        value = (markers.get('CWSR') or [''])[0].strip()
        found['details']['cwsr_enable'] = value or None
        if self.cwsr_enable is None:
            return
        if to_number(value) != self.cwsr_enable:
            found['mismatches'].append(f'amdgpu cwsr_enable is {value or "unreadable"}, expected {self.cwsr_enable}')

    def _check_limits(self, markers, found):
        user = (markers.get('LIMITS_USER') or [''])[0].strip()
        groups = (markers.get('LIMITS_GROUPS') or [''])[0].split()
        if not user:
            found['errors'].append('Cannot read the login user, so the persistent limits cannot be resolved')
            return
        effective = effective_limits(parse_limit_entries(markers), user, groups)
        found['details']['limits'] = {f'{item}.{kind}': value for (item, kind), (value, _) in effective.items()}
        wanted = []
        if self.limits.get('memlock'):
            wanted.append(('memlock', 'unlimited'))
        nofile_min = self.limits.get('nofile_min')
        if nofile_min is not None:
            wanted.append(('nofile', f'at least {nofile_min}'))
        for item, expected in wanted:
            for kind in ('soft', 'hard'):
                if (item, kind) not in effective:
                    found['mismatches'].append(
                        f'Login limit {item} {kind} for {user} is not set in /etc/security/limits.conf or limits.d '
                        f'(expected {expected})'
                    )
                    continue
                value, source = effective[(item, kind)]
                if not _limit_ok(item, value, nofile_min or 0):
                    found['mismatches'].append(
                        f'Login limit {item} {kind} for {user} is {value} in {source}, expected {expected}'
                    )

    def _check_rdma(self, markers, found):
        loaded = {}
        for entry in markers.get('RDMA_MOD', []):
            name, _, state = entry.partition(':')
            loaded[name] = state == '1'
        for module in self.rdma_modules:
            if not loaded.get(module):
                found['mismatches'].append(f'Kernel module {module} is not loaded')
        devices = to_number((markers.get('RDMA_DEVICES') or [''])[0])
        if not devices:
            found['mismatches'].append('No RDMA device is listed in /sys/class/infiniband')

    def _check_lib_deps(self, markers, found):
        for entry in markers.get('LDD_MISSING', []):
            found['mismatches'].append(f'Unresolved ROCm library dependency: {entry.strip()}')
        if 'LDD_TIMEOUT' in markers:
            found['warnings'].append(
                f'The ROCm library scan stopped after {self.rocm_lib_deps.get("timeout_sec", 120)}s; later libraries were not checked'
            )

    def evaluate_node(self, node, output):
        markers = parse_markers(output)
        found = new_found()
        if self.large_bar:
            self._check_bar(markers, found)
        if self.atomic_ops:
            self._check_atomic(markers, output, found)
        self._check_cwsr(markers, found)
        if self.limits:
            self._check_limits(markers, found)
        if self.rdma_modules:
            self._check_rdma(markers, found)
        if self.rocm_lib_deps:
            self._check_lib_deps(markers, found)
        return found
