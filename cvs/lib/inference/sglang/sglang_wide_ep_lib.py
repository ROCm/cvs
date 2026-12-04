'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

Wide expert-parallel mode of the distributed SGLang controller.

Selected when the config sets ``server_params.ep`` true. The launch is the
unified multi-node ``sglang.launch_server`` of ``SglangDistributed`` with attention
data-parallel and experts sharded across every rank (``--ep-size``). The attention data-parallel
flag is ``--attn-dp-size`` on newer SGLang and ``--dp-size`` with ``--enable-dp-attention`` on
older images; the image decides, found by probing its ``sglang.launch_server --help``. The
expert size is ``server_params.tp`` and the attention data-parallel size ``server_params.dp``,
which the loader checks equals tp. The all-to-all backend is
``engine_args.moe_a2a_backend`` (shipped templates use ``mori``).
'''

from cvs.lib import globals
from cvs.lib.inference.sglang.sglang_common import (
    DEFAULT_DEEPEP_MODE,
    WIDE_EP_DP_ATTENTION_CMD,
    engine_arg,
    parse_wide_ep_dp_attention,
    wide_ep_dp_attention_lines,
    wide_ep_preflight_cmd,
    wide_ep_preflight_failures,
    wide_ep_uses_mori,
)
from cvs.lib.inference.sglang.sglang_distributed_lib import SglangDistributed

log = globals.log

WIDE_EP_PREFLIGHT_TIMEOUT_SEC = 300


def distributed_controller_class(config):
    """``SglangWideEP`` when ``server_params.ep`` is true, else ``SglangDistributed``."""
    return SglangWideEP if config.server_params.ep else SglangDistributed


class SglangWideEP(SglangDistributed):
    """Distributed SGLang serve + benchmark with expert parallel and data-parallel attention."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._wide_ep_dp_attention = None

    def _server_env_body(self):
        server = self.config.server_params
        return f"{super()._server_env_body()}export EP={server.tp}\nexport ATTN_DP={server.dp}\n"

    def _layout_flags_block(self):
        server = self.config.server_params
        return (
            f"    --ep-size {server.tp} \\\n"
            f"{wide_ep_dp_attention_lines(self._dp_attention_form(), server.dp)}"
            f"    --deepep-mode {engine_arg(self.config, 'deepep_mode', DEFAULT_DEEPEP_MODE)} \\\n"
        )

    def _dp_attention_form(self):
        """The flag form the image accepts, probed once on rank 0 since every node runs the same image."""
        if self._wide_ep_dp_attention is None:
            out_dict = self._container_exec(WIDE_EP_DP_ATTENTION_CMD, hosts=[self.rank0_node], timeout=120)
            form = parse_wide_ep_dp_attention(out_dict)
            if form is None:
                raise RuntimeError(
                    f"could not find --attn-dp-size or --enable-dp-attention in the sglang.launch_server "
                    f"--help output on {self.rank0_node}"
                )
            log.info('SGLang image takes %s for attention data parallelism', form)
            self._wide_ep_dp_attention = form
        return self._wide_ep_dp_attention

    def wide_ep_preflight_failures(self):
        """Probe every server node's container before launch and return what would stop the server.

        Checks GPU count per node, MoRI importability when ``engine_args`` selects it as the
        all-to-all backend, and the model directory. An empty list means the launch can start.
        """
        check_mori = wide_ep_uses_mori(self.config.server_params.engine_args)
        if not check_mori:
            log.warning('engine_args does not set moe_a2a_backend mori; skipping the MoRI availability check')
        out_dict = self._container_exec(
            wide_ep_preflight_cmd(self.model_name, check_mori),
            timeout=WIDE_EP_PREFLIGHT_TIMEOUT_SEC,
        )
        failures = [
            f'{node}: no preflight output from the orchestrator'
            for node in self.server_node_list
            if node not in out_dict
        ]
        failures += wide_ep_preflight_failures(
            out_dict,
            tp=self.config.server_params.tp,
            nnodes=self.nnodes,
            model=self.model_name,
            check_mori=check_mori,
        )
        return failures

    def sglang_distributed_gpu_counts(self, mem_threshold_mb=5000):
        result = super().sglang_distributed_gpu_counts(mem_threshold_mb=mem_threshold_mb)
        result['configured_ep'] = self.config.server_params.tp
        result['configured_attn_dp'] = self.config.server_params.dp
        log.info('Configured EP: %s, attention DP: %s', result['configured_ep'], result['configured_attn_dp'])
        return result
