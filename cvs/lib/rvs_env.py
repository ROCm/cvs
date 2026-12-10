'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Where the ROCm Validation Suite lives on the nodes and which libraries it must load.

``install_rvs`` and ``rvs_cvs`` both need the same answers: which ROCm is installed, which
directory holds ``rvs`` for that ROCm, and the ``LD_LIBRARY_PATH`` that makes the binary load
that ROCm's libraries. Keeping them here stops the two suites from disagreeing.
'''

import posixpath
import re
import shlex
from collections import Counter

from cvs.lib import globals
from cvs.lib.utils.placeholders import is_placeholder

log = globals.log

ROCM_ROOT = '/opt/rocm'
LEGACY_ROCM_MAJOR = 7

_SYSTEM_ROOTS = ('', '/', '/usr', '/usr/local')
_CORE_DIR_RE = re.compile(r'/core-(\d+)(?:\.\d+)*/?$')
_EXTRAS_DIR_RE = re.compile(r'^(.*/extras-(\d+))(?:/|$)')
_VERSION_RE = re.compile(r'\s*(\d+)\.\d+')
_BIN_DIR_MARK = 'RVS_BIN_DIR:'
_LDD_STATUS_MARK = 'RVS_LDD_STATUS:'


class RvsEnvError(Exception):
    """RVS cannot be located, or cannot load its libraries, on at least one node."""


def extras_dir(rocm_major):
    """The ROCm Extras directory that holds RVS for a ROCm major version, such as ``/opt/rocm/extras-10``."""
    return f'{ROCM_ROOT}/extras-{rocm_major}'


def detect_rocm_path(orch, config_rocm_path):
    """
    Detect the ROCm installation path, supporting both the legacy (/opt/rocm) and the
    versioned (/opt/rocm/core-X.Y) layouts.

    Args:
        orch: Orchestrator instance
        config_rocm_path (str): Configured ROCm path from the config file (placeholder or empty for auto-detect)

    Returns:
        str: The configured path when set, else the highest /opt/rocm/core-*, else /opt/rocm
    """
    if config_rocm_path and not is_placeholder(config_rocm_path):
        log.info(f'Using configured ROCm path: {config_rocm_path}')
        return config_rocm_path

    log.info('Auto-detecting ROCm path...')

    out_dict = orch.exec(f'ls -d {ROCM_ROOT}/core-* 2>/dev/null | sort -V | tail -1')
    for output in out_dict.values():
        if output and f'{ROCM_ROOT}/core-' in output:
            rocm_path = output.strip()
            log.info(f'Detected ROCm path (new layout): {rocm_path}')
            return rocm_path

    out_dict = orch.exec(f'test -d {ROCM_ROOT}', detailed=True)
    for info in out_dict.values():
        if info.get('exit_code') == 0:
            log.info(f'Detected ROCm path (legacy layout): {ROCM_ROOT}')
            return ROCM_ROOT

    log.warning(f'Could not detect ROCm path, defaulting to {ROCM_ROOT}')
    return ROCM_ROOT


def _count_summary(values):
    """``value xN`` pairs, most common first, so an error on a large cluster stays short."""
    return ', '.join(f'{value} x{count}' for value, count in Counter(values).most_common())


def detect_rocm_major(orch, rocm_path):
    """
    ROCm major version of the install at ``rocm_path``.

    Reads it from a ``core-X.Y`` directory name, else from ``.info/version``. An install
    whose version cannot be read counts as ``LEGACY_ROCM_MAJOR``, so the pre-ROCm-10 behavior
    stays the default.

    Raises:
        RvsEnvError: nodes report different ROCm major versions
    """
    match = _CORE_DIR_RE.search(rocm_path)
    if match:
        return int(match.group(1))

    out_dict = orch.exec(
        f'cat {shlex.quote(rocm_path)}/.info/version 2>/dev/null || cat {ROCM_ROOT}/.info/version 2>/dev/null',
        timeout=30,
    )
    majors = []
    for output in out_dict.values():
        version_match = _VERSION_RE.match(output or '')
        if version_match:
            majors.append(int(version_match.group(1)))

    if not majors:
        log.warning(f'Could not read the ROCm version under {rocm_path}; assuming ROCm {LEGACY_ROCM_MAJOR}')
        return LEGACY_ROCM_MAJOR
    if len(set(majors)) > 1:
        raise RvsEnvError(
            f'Nodes report different ROCm major versions ({_count_summary(majors)}); '
            'align the nodes to one ROCm major, or set rocm_path, before installing or running RVS'
        )
    return majors[0]


def rvs_bin_candidates(configured_path, rocm_path, rocm_major, extra_dirs=()):
    """
    Directories searched for ``rvs``, in order: the configured ``rvs.path``, the ROCm Extras
    directory for ``rocm_major``, the ROCm install's own ``bin``, then ``extra_dirs`` (the
    ``bin`` of a user-level install made without sudo).

    No other ``extras-*`` directory is searched, so a binary built for a different ROCm major
    is never picked up on its own.
    """
    candidates = []
    for directory in (configured_path, f'{extras_dir(rocm_major)}/bin', f'{rocm_path}/bin', *extra_dirs):
        if directory and not is_placeholder(directory) and directory not in candidates:
            candidates.append(directory)
    return candidates


def resolve_rvs_bin_dir(orch, configured_path, rocm_path, rocm_major, extra_dirs=()):
    """
    Directory that holds an executable ``rvs`` on every node.

    Tries ``rvs_bin_candidates`` in order, then whatever ``rvs`` is on the node's ``PATH``.

    Raises:
        RvsEnvError: ``rvs`` is missing on a node, or nodes resolve to different directories
    """
    candidates = rvs_bin_candidates(configured_path, rocm_path, rocm_major, extra_dirs)
    dirs = ' '.join(shlex.quote(directory) for directory in candidates)
    cmd = (
        f'found=""; for d in {dirs}; do if [ -x "$d/rvs" ]; then found="$d"; break; fi; done; '
        'if [ -z "$found" ]; then w=$(command -v rvs 2>/dev/null); '
        'if [ -n "$w" ]; then found=$(dirname "$w"); fi; fi; '
        f'echo "{_BIN_DIR_MARK}$found"'
    )
    out_dict = orch.exec(cmd, timeout=60)

    found = {}
    for node, output in out_dict.items():
        match = re.search(rf'{_BIN_DIR_MARK}(\S*)', output or '')
        found[node] = match.group(1) if match else ''

    missing = sorted(node for node, directory in found.items() if not directory)
    if missing or not found:
        raise RvsEnvError(
            f'rvs not found on {", ".join(missing) or "any node"}; looked in {", ".join(candidates)} and on PATH'
        )

    resolved = sorted(set(found.values()))
    if len(resolved) > 1:
        raise RvsEnvError(f'Nodes have rvs in different directories: {_count_summary(found.values())}')
    bin_dir = resolved[0]

    if configured_path and bin_dir != configured_path:
        log.warning(f'No rvs under the configured path {configured_path}; using {bin_dir}')
    extras_match = _EXTRAS_DIR_RE.match(bin_dir)
    if extras_match and int(extras_match.group(2)) != rocm_major:
        log.warning(f'rvs under {bin_dir} is for ROCm {extras_match.group(2)} but ROCm {rocm_major} is installed')
    log.info(f'Using rvs from {bin_dir}')
    return bin_dir


def align_conf_paths(orch, bin_dir, config_dict):
    """
    Point ``config_path_default`` and ``config_path_mi300x`` at the RVS install that owns ``bin_dir``.

    An install under ``<root>/bin`` ships its configs in ``<root>/share/rocm-validation-suite/conf``.
    The configured directory is kept when it already has ``gst_single.conf`` on every node, so
    a user's explicit choice wins. ``config_dict`` is updated in place.
    """
    default_dir = config_dict.get('config_path_default') or ''
    if default_dir and _has_gst_conf(orch, default_dir):
        return

    install_root = posixpath.dirname(bin_dir.rstrip('/'))
    candidate = f'{install_root}/share/rocm-validation-suite/conf'
    if candidate == default_dir or not _has_gst_conf(orch, candidate):
        return

    log.info(f'RVS configs are under {candidate}, not {default_dir or "(unset)"}; using them')
    mi300x_dir = config_dict.get('config_path_mi300x') or ''
    if mi300x_dir:
        if default_dir and mi300x_dir.startswith(default_dir):
            config_dict['config_path_mi300x'] = candidate + mi300x_dir[len(default_dir) :]
        else:
            config_dict['config_path_mi300x'] = f'{candidate}/MI300X'
    config_dict['config_path_default'] = candidate


def _has_gst_conf(orch, conf_dir):
    out_dict = orch.exec(f'test -f {shlex.quote(conf_dir)}/gst_single.conf', detailed=True, timeout=30)
    return bool(out_dict) and all(info.get('exit_code') == 0 for info in out_dict.values())


def ld_library_path_assignment(ld_path):
    """
    Shell word ``LD_LIBRARY_PATH=<ld_path>[:<existing>]`` safe to put after ``env`` or ``export``.

    ``ld_path`` is quoted so config-supplied directories cannot expand or split; the existing
    value is appended only when it is set, which avoids a trailing ``:`` (the current directory).
    """
    return f'LD_LIBRARY_PATH={shlex.quote(ld_path)}"${{LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}}"'


def build_rvs_ld_path(bin_dir, rocm_path, user_override=''):
    """
    ``LD_LIBRARY_PATH`` prefix that makes ``bin_dir/rvs`` load the libraries of the ROCm at ``rocm_path``.

    Order: the user's ``rocm_runtime_lib_path`` override, the ``lib`` of the RVS install that
    owns ``bin_dir`` (an ``extras-N`` directory or a custom install root), then the ROCm
    ``lib`` and ``lib/llvm/lib``. A binary in ROCm's own ``bin`` or a system directory adds no
    install ``lib``.
    """
    parts = [part for part in (user_override or '').split(':') if part]
    install_root = posixpath.dirname(bin_dir.rstrip('/'))
    if bin_dir.rstrip('/').endswith('/bin') and bin_dir != f'{rocm_path}/bin' and install_root not in _SYSTEM_ROOTS:
        parts.append(f'{install_root}/lib')
    parts.extend([f'{rocm_path}/lib', f'{rocm_path}/lib/llvm/lib'])

    unique = []
    for part in parts:
        if part not in unique:
            unique.append(part)
    return ':'.join(unique)


def verify_rvs_runtime(orch, bin_dir, ld_path):
    """
    Confirm ``bin_dir/rvs`` resolves every shared library under ``ld_path`` on every node.

    Raises:
        RvsEnvError: naming each node and the libraries it cannot load
    """
    cmd = f'{ld_library_path_assignment(ld_path)} ldd {shlex.quote(f"{bin_dir}/rvs")} 2>&1; echo "{_LDD_STATUS_MARK}$?"'
    out_dict = orch.exec(cmd, timeout=60)

    problems = {}
    for node, output in out_dict.items():
        output = output or ''
        unresolved = [line.split('=>')[0].strip() for line in output.splitlines() if 'not found' in line]
        status = re.search(rf'{_LDD_STATUS_MARK}(\d+)', output)
        if unresolved:
            problems[node] = ', '.join(unresolved)
        elif not status or status.group(1) != '0':
            lines = [line for line in output.splitlines() if line.strip() and _LDD_STATUS_MARK not in line]
            problems[node] = f'ldd failed: {lines[-1].strip() if lines else "no output"}'

    if problems:
        detail = '; '.join(f'{node}: {libs}' for node, libs in problems.items())
        raise RvsEnvError(f'rvs cannot load its libraries with LD_LIBRARY_PATH={ld_path}: {detail}')
    log.info(f'rvs resolves all libraries with LD_LIBRARY_PATH={ld_path}')
