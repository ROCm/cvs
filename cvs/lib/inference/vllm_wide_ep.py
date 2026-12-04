'''Wide expert-parallel (wide-EP) checks for the vLLM distributed suite.'''

import shlex

MORI_BACKEND_PREFIX = "mori"
MORI_VERSION_MARKER = "MORI_VERSION="
MORI_INSTALL_TIMEOUT_SEC = 900
MORI_DISTRIBUTION = "amd_mori"
MORI_PINNED_VERSION = "1.2.3.post2.dev48+g2958fce6b"
MORI_REQUIREMENT = f"{MORI_DISTRIBUTION}=={MORI_PINNED_VERSION}"

# Runs from / so a ``mori`` directory in the working directory cannot satisfy the import.
# The distribution is looked up by its metadata name, which is what the image installs.
# pip output is tailed so a failed install shows its reason without flooding the log.
_MORI_ENSURE_SCRIPT = (
    "cd / && "
    "if python3 -c 'import importlib.metadata as m; m.version(\"" + MORI_DISTRIBUTION + "\")' "
    ">/dev/null 2>&1; then echo MORI_INSTALL=present; "
    f"else python3 -m pip install '{MORI_REQUIREMENT}' 2>&1 | tail -n 20; echo MORI_INSTALL=attempted; fi; "
    "python3 -c \"import mori, importlib.metadata as m; "
    f"print('{MORI_VERSION_MARKER}' + m.version('{MORI_DISTRIBUTION}'))\" 2>&1"
)
MORI_ENSURE_CMD = "bash -c " + shlex.quote(_MORI_ENSURE_SCRIPT)


def wide_ep_enabled(variant):
    """True when the variant runs wide-EP: expert parallel across more than one data-parallel rank."""
    params = variant.server_params
    return bool(params.ep) and int(params.dp) > 1


def wide_ep_uses_mori(variant):
    """True when ``engine_args.all2all_backend`` is a MoRI backend such as ``mori_high_throughput``."""
    backend = str((variant.server_params.engine_args or {}).get("all2all_backend") or "").lower()
    return backend == MORI_BACKEND_PREFIX or backend.startswith(MORI_BACKEND_PREFIX + "_")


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
                f"{node}: {MORI_DISTRIBUTION} is not installed and 'pip install {MORI_REQUIREMENT}' "
                f"did not fix it: {output.strip()[-500:]!r}"
            )
    return failures


GPU_COUNT_MARKER = "VLLM_GPUS="
GPU_COUNT_TIMEOUT_SEC = 120
GPU_COUNT_CMD = (
    "python3 -c " + shlex.quote(f"import torch; print('{GPU_COUNT_MARKER}' + str(torch.cuda.device_count()))") + " 2>&1"
)


def parse_gpu_count(output):
    """GPU count printed by ``GPU_COUNT_CMD``, or None when no marker line is present."""
    for line in str(output or "").splitlines():
        if line.startswith(GPU_COUNT_MARKER):
            text = line[len(GPU_COUNT_MARKER) :].strip()
            if text.isdigit():
                return int(text)
    return None


def wide_ep_gpu_failures(out_dict, *, tp, nnodes):
    """Failure messages from per-node ``GPU_COUNT_CMD`` output; empty when every node has the GPUs its ranks need.

    ``tp`` is the GPU count of the whole wide-EP group, spread evenly over the ``nnodes`` hosts.
    """
    needed = int(tp) // int(nnodes)
    failures = []
    for node, output in (out_dict or {}).items():
        count = parse_gpu_count(output)
        if count is None:
            failures.append(
                f"{node}: could not read the GPU count from the container: {str(output or '').strip()[-300:]!r}"
            )
        elif count < needed:
            failures.append(f"{node}: sees {count} GPUs, wide-EP needs server_params.tp / nodes = {needed} per node")
    return failures
