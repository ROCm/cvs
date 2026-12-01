'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

GPU idle state check (test_gpu_idle_state).

Only reads ``amd-smi``. It starts no workload and changes no setting. A bare
``amd-smi metric`` also reads the xGMI error counters, and that read clears them, so
the metric query names the groups it needs.

Utilization and VRAM use the lowest sample, so a telemetry daemon blipping to 1-2%
does not fail the node. Temperature uses the highest sample. The process list is the
guard against a workload that paused between two kernels.
'''

import json
import os
import re

from cvs.lib.preflight.host_readiness_base import HostReadinessCheck, new_found, parse_markers, to_number

_BLOCK_RE = re.compile(r'^(SAMPLE|PROCESS)_(BEGIN|END)=(\d*)$')
_SENSORS = ('hotspot', 'mem', 'edge')


def split_blocks(output):
    '''Return ``{'sample:<n>': text, 'process': text}`` for the marked sections of the probe output.'''
    blocks = {}
    key = None
    lines = []
    for line in str(output or '').splitlines():
        match = _BLOCK_RE.match(line.strip())
        if match:
            if match.group(2) == 'BEGIN':
                key = 'process' if match.group(1) == 'PROCESS' else f'sample:{match.group(3)}'
                lines = []
            elif key is not None:
                blocks[key] = '\n'.join(lines)
                key = None
            continue
        if key is not None:
            lines.append(line)
    return blocks


def load_json(text):
    '''Parse the first JSON value in ``text``, which may follow warning lines. Return None when there is none.'''
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char in '[{':
            try:
                return decoder.raw_decode(text[start:])[0]
            except ValueError:
                return None
    return None


def gpu_entries(data):
    '''One dict per GPU, whether amd-smi returned a list or wrapped it in ``gpu_data``.'''
    if isinstance(data, dict):
        data = data.get('gpu_data') if isinstance(data.get('gpu_data'), list) else [data]
    if not isinstance(data, list):
        return []
    return [entry for entry in data if isinstance(entry, dict)]


def _value(node):
    if isinstance(node, dict):
        node = node.get('value')
    return to_number(node)


def sample_metrics(entry):
    '''Return ``{gfx, umc, vram_pct, edge, hotspot, mem}`` for one GPU in one sample; unreadable values are None.'''
    usage = entry.get('usage') or {}
    memory = entry.get('mem_usage') or {}
    temperature = entry.get('temperature') or {}
    used = _value(memory.get('used_vram'))
    total = _value(memory.get('total_vram'))
    vram_pct = used / total * 100 if used is not None and total else None
    metrics = {
        'gfx': _value(usage.get('gfx_activity')),
        'umc': _value(usage.get('umc_activity')),
        'vram_pct': vram_pct,
    }
    for sensor in _SENSORS:
        metrics[sensor] = _value(temperature.get(sensor))
    return metrics


def foreign_processes(data, allowed):
    '''Return ``[(gpu, name, pid), ...]`` for processes whose name is not in ``allowed`` (lower-case names).'''
    found = []
    for position, entry in enumerate(gpu_entries(data)):
        gpu = entry.get('gpu', position)
        for item in entry.get('process_list') or []:
            info = item.get('process_info') if isinstance(item, dict) else item
            if not isinstance(info, dict):
                continue
            name = str(info.get('name') or 'unknown')
            if os.path.basename(name).lower() not in allowed and name.lower() not in allowed:
                found.append((gpu, name, info.get('pid')))
    return found


def _fmt(number):
    return f'{number:.1f}'.rstrip('0').rstrip('.')


class GpuIdleStateCheck(HostReadinessCheck):
    label = 'GPU Idle State'

    def __init__(
        self,
        orch,
        samples=3,
        interval_sec=2,
        gfx_util_max_pct=5,
        mem_util_max_pct=5,
        vram_used_max_pct=5,
        temp_max_c=None,
        allowed_procs='gpuagent,rocm-smi-daemon,amd-smi,dcgm-exporter',
        fail_on_gpu_processes=True,
        on_mismatch='fail',
        config_dict=None,
    ):
        super().__init__(orch, on_mismatch, 'off', None, config_dict)
        self.samples = samples
        self.interval_sec = interval_sec
        self.gfx_util_max_pct = gfx_util_max_pct
        self.mem_util_max_pct = mem_util_max_pct
        self.vram_used_max_pct = vram_used_max_pct
        self.temp_max_c = {'hotspot': 85, 'mem': 85, 'edge': 85} if temp_max_c is None else dict(temp_max_c)
        self.allowed = {name.strip().lower() for name in str(allowed_procs).split(',') if name.strip()}
        self.fail_on_gpu_processes = fail_on_gpu_processes
        self.probe_timeout = 120 + int(samples * interval_sec)

    def build_command(self):
        count = self.samples
        process_step = (
            'echo "PROCESS_BEGIN="; "$AMD_SMI" process --json 2>&1; echo "PROCESS_END="; '
            if self.fail_on_gpu_processes
            else ''
        )
        return (
            'AMD_SMI=$(command -v amd-smi 2>/dev/null); '
            '[ -z "$AMD_SMI" ] && [ -x /opt/rocm/bin/amd-smi ] && AMD_SMI=/opt/rocm/bin/amd-smi; '
            'if [ -z "$AMD_SMI" ]; then echo "AMD_SMI_MISSING=1"; else '
            f'for i in $(seq 1 {count}); do '
            'echo "SAMPLE_BEGIN=$i"; "$AMD_SMI" metric --usage --mem-usage --temperature --json 2>&1; '
            f'echo "SAMPLE_END=$i"; [ "$i" -lt {count} ] && sleep {self.interval_sec:g}; done; '
            f'{process_step}fi'
        )

    def _gather(self, blocks):
        '''Return ``({gpu: {metric: [values]}}, first_unreadable_text)`` over the samples that parsed.'''
        per_gpu = {}
        unreadable = ''
        for key in sorted((name for name in blocks if name.startswith('sample:')), key=lambda n: int(n[7:] or 0)):
            data = load_json(blocks[key])
            entries = gpu_entries(data)
            if not entries:
                lines = blocks[key].strip().splitlines()
                unreadable = unreadable or (lines[0] if lines else '')
                continue
            for position, entry in enumerate(entries):
                gpu = entry.get('gpu', position)
                for metric, value in sample_metrics(entry).items():
                    if value is not None:
                        per_gpu.setdefault(gpu, {}).setdefault(metric, []).append(value)
        return per_gpu, unreadable

    def _check_limits(self, per_gpu, found):
        limits = (
            ('gfx', 'GFX utilization', self.gfx_util_max_pct, '%'),
            ('umc', 'memory utilization', self.mem_util_max_pct, '%'),
            ('vram_pct', 'VRAM used', self.vram_used_max_pct, '%'),
        )
        summary = {}
        for gpu in sorted(per_gpu, key=str):
            metrics = per_gpu[gpu]
            summary[str(gpu)] = {}
            for key, label, limit, unit in limits:
                if key not in metrics:
                    continue
                lowest = min(metrics[key])
                summary[str(gpu)][f'{key}_min'] = lowest
                if lowest > limit:
                    found['mismatches'].append(
                        f'GPU {gpu} {label} is {_fmt(lowest)}{unit}, limit {_fmt(limit)}{unit} '
                        f'(lowest of {len(metrics[key])} samples)'
                    )
            for sensor in _SENSORS:
                limit = self.temp_max_c.get(sensor)
                if limit is None or sensor not in metrics:
                    continue
                highest = max(metrics[sensor])
                summary[str(gpu)][f'{sensor}_max'] = highest
                if highest > limit:
                    found['mismatches'].append(
                        f'GPU {gpu} {sensor} temperature is {_fmt(highest)} C, limit {_fmt(limit)} C '
                        f'(highest of {len(metrics[sensor])} samples)'
                    )
        found['details']['gpus'] = summary

    def _check_processes(self, blocks, found):
        if 'process' not in blocks:
            found['errors'].append('amd-smi process output is missing, so GPU processes could not be checked')
            return
        data = load_json(blocks['process'])
        if data is None:
            first = blocks['process'].strip().splitlines()
            found['errors'].append(
                f'amd-smi process did not return JSON, so GPU processes could not be checked: {first[0] if first else "empty output"}'
            )
            return
        for gpu, name, pid in foreign_processes(data, self.allowed):
            found['mismatches'].append(f'GPU {gpu} has process {name} (pid {pid}) that is not in allowed_procs')

    def evaluate_node(self, node, output):
        found = new_found()
        if 'AMD_SMI_MISSING' in parse_markers(output):
            found['errors'].append('amd-smi was not found in PATH or /opt/rocm/bin, so GPU state cannot be read')
            return found
        blocks = split_blocks(output)
        per_gpu, unreadable = self._gather(blocks)
        if not per_gpu:
            detail = f': {unreadable}' if unreadable else ''
            found['errors'].append(f'amd-smi metric did not report any GPU{detail}')
            return found
        found['details']['samples'] = self.samples
        self._check_limits(per_gpu, found)
        if self.fail_on_gpu_processes:
            self._check_processes(blocks, found)
        return found
