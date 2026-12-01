'''Wide expert-parallel (wide-EP) checks for the vLLM distributed suite.'''

import shlex

MORI_VERSION_MARKER = "MORI_VERSION="
MORI_INSTALL_TIMEOUT_SEC = 900

# Runs from / so a ``mori`` directory in the working directory cannot satisfy the import.
# pip output is tailed so a failed install shows its reason without flooding the log.
_MORI_ENSURE_SCRIPT = (
    "cd / && "
    "if python3 -c 'import mori' >/dev/null 2>&1; then echo MORI_INSTALL=present; "
    "else python3 -m pip install mori 2>&1 | tail -n 20; echo MORI_INSTALL=attempted; fi; "
    f"python3 -c \"import mori; print('{MORI_VERSION_MARKER}' + str(getattr(mori, '__version__', 'unknown')))\" 2>&1"
)
MORI_ENSURE_CMD = "bash -c " + shlex.quote(_MORI_ENSURE_SCRIPT)


def wide_ep_enabled(variant):
    """True when the variant runs wide-EP: expert parallel across more than one data-parallel rank."""
    params = variant.server_params
    return bool(params.enable_expert_parallel) and int(params.data_parallel_size) > 1


def mori_failures(out_dict):
    """Failure messages from per-node ``MORI_ENSURE_CMD`` results; empty when every node imports mori.

    ``out_dict`` maps host to the ``detailed=True`` result dict (``output`` and ``exit_code``).
    """
    failures = []
    for node, result in (out_dict or {}).items():
        result = result or {}
        output = str(result.get("output") or "")
        has_version = any(line.startswith(MORI_VERSION_MARKER) for line in output.splitlines())
        if result.get("exit_code", 0) != 0 or not has_version:
            failures.append(
                f"{node}: mori is not importable and 'pip install mori' did not fix it: {output.strip()[-500:]!r}"
            )
    return failures
