'''Wide expert-parallel (wide-EP) checks for the vLLM distributed suite.'''

import shlex

MORI_BACKEND_PREFIX = "mori"
MORI_CHECK_TIMEOUT_SEC = 120
MORI_DISTRIBUTION = "amd_mori"

# Runs from / so a ``mori`` directory in the working directory cannot satisfy the import.
_MORI_CHECK_SCRIPT = "cd / && python3 -c " + shlex.quote("import mori") + " 2>&1"
MORI_CHECK_CMD = "bash -c " + shlex.quote(_MORI_CHECK_SCRIPT)


def wide_ep_enabled(variant):
    """True when the variant runs wide-EP: expert parallel across more than one data-parallel rank."""
    params = variant.server_params
    return bool(params.ep) and int(params.dp) > 1


def wide_ep_uses_mori(variant):
    """True when ``engine_args.all2all_backend`` is a MoRI backend such as ``mori_high_throughput``."""
    backend = str((variant.server_params.engine_args or {}).get("all2all_backend") or "").lower()
    return backend == MORI_BACKEND_PREFIX or backend.startswith(MORI_BACKEND_PREFIX + "_")


def mori_failures(out_dict, needed_by="the MoRI all2all backend"):
    """Failure messages from per-node ``MORI_CHECK_CMD`` results; empty when every node imports mori.

    ``out_dict`` maps host to the ``detailed=True`` result dict (``output`` and ``exit_code``).
    ``needed_by`` names what in the config requires mori, for the failure message.
    """
    failures = []
    for node, result in (out_dict or {}).items():
        result = result or {}
        if result.get("exit_code") != 0:
            output = str(result.get("output") or "")
            failures.append(
                f"{node}: mori is not importable in the container; the image must ship the "
                f"{MORI_DISTRIBUTION} package for {needed_by}: {output.strip()[-500:]!r}"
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


def wide_ep_gpu_failures(out_dict, *, tp, nnodes, needs="wide-EP needs server_params.tp / nodes"):
    """Failure messages from per-node ``GPU_COUNT_CMD`` output; empty when every node has the GPUs its ranks need.

    ``tp`` is the GPU count of the whole group, spread evenly over the ``nnodes`` hosts. ``needs`` states
    the rule behind that count for the failure message, which ends ``<needs> = <GPUs> per node``.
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
            failures.append(f"{node}: sees {count} GPUs, {needs} = {needed} per node")
    return failures
