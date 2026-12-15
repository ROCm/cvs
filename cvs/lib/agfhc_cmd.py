'''
Copyright 2025 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import re
import shlex

from cvs.lib.agfhc_results import REMOTE_TIMEOUT_MARKER
from cvs.lib.utils.remote_timeout import REMOTE_TIMEOUT_MARGIN, bound_remote_command

# ./install without -o exits unless uid is 0. Paths are remote POSIX paths,
# so this does not use os.path (Windows normpath rewrites /opt to \opt).
_COMPANION_KEYS = ('TXB_PATH', 'MINIHPL_PATH', 'MEMROCKER_PATH', 'FIREXS_PATH', 'AFIDSAG_PATH')

# Prefer the newest core-X.Y whose lib/ has an existing libamdhip64.so.7 (FireXS2's
# soname), then any existing libamdhip64.so*, using [ -f ] so empty lib/ dirs, broken
# symlinks, or a side-by-side ROCm 10 install do not shadow a working ROCm 7 tree;
# preserve an inherited ROCM_PATH if already set.
_ROCM_PATH_PROBE_LINES = (
    'ROCM_PATH="${ROCM_PATH:-$('
    ' for _p in /opt/rocm/core-*/lib/libamdhip64.so.7; do [ -f "$_p" ] && printf "%s\n" "$_p"; done'
    ' | sort -V | tail -1 | xargs -r dirname | xargs -r dirname )}"',
    'ROCM_PATH="${ROCM_PATH:-$('
    ' for _p in /opt/rocm/core-*/lib/libamdhip64.so*; do [ -f "$_p" ] && printf "%s\n" "$_p"; done'
    ' | sort -V | tail -1 | xargs -r dirname | xargs -r dirname )}"',
    'export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"',
)


def rootless_install(orchestrator_type, sudo_prefix):
    """True when ./install must use -o.

    Container payloads already run as root inside the container, so an empty
    sudo prefix there is not this case.
    """
    return orchestrator_type != 'container' and not sudo_prefix


def rootless_output_dir(path):
    """Parent of path. ./install -o writes the agfhc tool directory there."""
    trimmed = path.rstrip('/')
    parent, _sep, _name = trimmed.rpartition('/')
    return parent or '/'


def uses_output_dir(orchestrator_type, sudo_prefix, path):
    """True when ./install must pass -o and must not run as root.

    Root-owned files under an NFS home fail with root squash, so -o drops sudo
    even when passwordless sudo exists.
    """
    return rootless_install(orchestrator_type, sudo_prefix) or rootless_output_dir(path) != '/opt/amd'


def derived_agfhc_env(path):
    """Companion locations next to a -o prefix. Used when agfhc.env omits a key."""
    root = rootless_output_dir(path)
    agfhc_dir = path.rstrip('/')
    return {
        'TXB_PATH': f'{root}/transferbench',
        'MINIHPL_PATH': f'{root}/minihpl',
        'MEMROCKER_PATH': f'{root}/memrocker',
        'FIREXS_PATH': f'{root}/firexs2',
        'AFIDSAG_PATH': f'{agfhc_dir}/sag',
    }


def resolve_agfhc_env(path, env):
    """agfhc.env values, with a derived path for any missing or empty key."""
    derived = derived_agfhc_env(path)
    supplied = env or {}
    resolved = {}
    for key in _COMPANION_KEYS:
        value = supplied.get(key)
        resolved[key] = value if value else derived[key]
    return resolved


def install_command(sudo_prefix, orchestrator_type, install_dir, path):
    flags = '--rocm-tar'
    prefix = sudo_prefix
    if uses_output_dir(orchestrator_type, sudo_prefix, path):
        flags = '--rocm-tar -o ' + shlex.quote(rootless_output_dir(path))
        prefix = ''
    inner = f'cd {shlex.quote(install_dir)} && ./install {flags}'
    return f'{prefix}bash -c {shlex.quote(inner)}'


def agfhc_command(sudo_prefix, path, args, env=None, timeout=None):
    """AGFHC CLI. Companion paths come from agfhc.env, including a /opt/amd install.

    With ``timeout`` the node kills agfhc and its tools shortly before that many seconds.
    The bound runs inside the sudo shell so it can signal the root-owned tools; the
    transport timeout alone only stops CVS waiting and leaves agfhc running.

    ROCM_PATH is exported because the sudo environment does not carry the caller's
    path and FireXS2 links against libamdhip64.so.7, which is missing from ldconfig
    on split /opt/rocm/core-* layouts. When agfhc.env.ROCM_PATH is set, it is
    exported and its lib/ is appended to LD_LIBRARY_PATH unconditionally. When
    unset, an inherited ROCM_PATH is preserved or the node probes /opt/rocm/core-*
    for libamdhip64.so.7 (falling back to libamdhip64.so*, then /opt/rocm), and
    $ROCM_PATH/lib is appended to LD_LIBRARY_PATH only when ldconfig does not
    already resolve libamdhip64.so.7, leaving system-linked ROCm nodes unchanged.
    """
    tool = f'{path.rstrip("/")}/agfhc'
    resolved = resolve_agfhc_env(path, env)
    firexs = resolved['FIREXS_PATH'].rstrip('/')
    lines = [f'export {key}={shlex.quote(resolved[key])}' for key in _COMPANION_KEYS]
    rocm = ((env or {}).get('ROCM_PATH') or '').rstrip('/')
    lines.append(f'export FIREXS2_APP_PATH={shlex.quote(firexs + "/usr/lib/firexs2")}')
    # Base LD_LIBRARY_PATH: shlex.quote protects firexs literally and unquoted
    # ${LD_LIBRARY_PATH:+...} keeps any inherited path ahead of any ROCM_PATH/lib.
    base_ld = 'export LD_LIBRARY_PATH=' + shlex.quote(f'{firexs}/usr/lib') + '${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}'
    if rocm:
        lines.append(f'export ROCM_PATH={shlex.quote(rocm)}')
        lines.append('printf "AGFHC ROCM_PATH=%s (override with agfhc.env.ROCM_PATH)\\n" "$ROCM_PATH" >&2')
        lines.append(base_ld + '":$ROCM_PATH/lib"')
    else:
        lines.extend(_ROCM_PATH_PROBE_LINES)
        lines.append(base_ld)
        lines.append(
            'if PATH="$PATH:/sbin:/usr/sbin" ldconfig -p 2>/dev/null | grep -q "libamdhip64\\.so\\.7"; then '
            'printf "AGFHC ROCM_PATH=%s (libamdhip64.so.7 in ldconfig; LD_LIBRARY_PATH unchanged; '
            'override with agfhc.env.ROCM_PATH)\\n" "$ROCM_PATH" >&2; '
            'else '
            'export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$ROCM_PATH/lib"; '
            'printf "AGFHC ROCM_PATH=%s (appended %s/lib to LD_LIBRARY_PATH; '
            'override with agfhc.env.ROCM_PATH)\\n" "$ROCM_PATH" "$ROCM_PATH" >&2; '
            'fi'
        )
    launch = f'exec {shlex.quote(tool)} {args}'
    if timeout is not None:
        launch = bound_remote_command(launch, timeout, REMOTE_TIMEOUT_MARKER)
    lines.append(launch)
    return f'{sudo_prefix}bash -c {shlex.quote("; ".join(lines))}'


RECIPE_NAMES = ('all_lvl5', 'hbm_lvl5', 'minihpl', 'xgmi_lvl1', 'pcie_lvl2', 'all_perf')


def validate_recipe_timeouts(config):
    """Reject a bad agfhc.recipe_timeouts before any recipe runs.

    recipe_timeout only looks up the recipe that is starting, so without this a
    misspelled name is silently ignored and a bad value fails hours into the run.
    Keys starting with an underscore are comments, as elsewhere in CVS configs.
    """
    timeouts = config.get('recipe_timeouts')
    if timeouts is None:
        return
    if not isinstance(timeouts, dict):
        raise ValueError(f'agfhc.recipe_timeouts must map recipe names to seconds, got {timeouts!r}')
    names = [name for name in timeouts if not str(name).startswith('_')]
    unknown = [name for name in names if name not in RECIPE_NAMES]
    if unknown:
        raise ValueError(f'agfhc.recipe_timeouts has unknown recipe(s) {unknown}; valid names are {list(RECIPE_NAMES)}')
    for name in names:
        recipe_timeout(config, name, None)


def recipe_timeout(config, stage, default):
    """Seconds allowed for one recipe: agfhc.recipe_timeouts[stage] if set, else default."""
    configured = (config.get('recipe_timeouts') or {}).get(stage)
    if configured is None:
        return default
    if isinstance(configured, bool) or not isinstance(configured, (int, float)) or configured <= REMOTE_TIMEOUT_MARGIN:
        raise ValueError(
            f'agfhc.recipe_timeouts.{stage} must be a number of seconds above {REMOTE_TIMEOUT_MARGIN}, '
            f'got {configured!r}'
        )
    return configured


def stop_command(sudo_prefix, path):
    """Kill every agfhc process on a node, with the tools it started.

    A timed-out controller is abandoned by the transport but keeps running on the node,
    so the payload tools keep the GPUs busy for the next recipe. The bracketed first
    character keeps pgrep from matching this shell, whose command line holds the pattern.
    """
    tool = f'{path.rstrip("/")}/agfhc'
    pattern = f'[{tool[0]}]{re.escape(tool[1:])}'
    script = (
        'kill_tree() { for c in $(pgrep -P "$1" 2>/dev/null); do kill_tree "$c"; done; kill -9 "$1" 2>/dev/null; }; '
        f'for round in 1 2 3; do pids=$(pgrep -f {shlex.quote(pattern)} 2>/dev/null); '
        '[ -z "$pids" ] && break; for p in $pids; do kill_tree "$p"; done; sleep 1; done; true'
    )
    return f'{sudo_prefix}bash -c {shlex.quote(script)}'


def writable_dir_commands(directory, sudo_prefix=''):
    """mkdir -p, then a probe whose stdout is ``writable`` or ``not-writable``."""
    quoted = shlex.quote(directory)
    return (
        f'{sudo_prefix}mkdir -p {quoted}',
        f'{sudo_prefix}test -w {quoted} && echo writable || echo not-writable',
    )


def probe_is_writable(text):
    body = str(text)
    return 'not-writable' not in body and 'writable' in body
