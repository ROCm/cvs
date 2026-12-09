'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved.

vLLM config model and loader.

`VllmConfig` is the shared `InferenceVariantConfig` plus the `vllm` block and
the checks only vLLM needs. `load_variant` loads a config through the shared
inference load path with vLLM's old-key tables below, so a 0.3.0 config and
its threshold file still load, with one warning.
'''

from collections import namedtuple
from typing import List, Literal, Optional, Union

from pydantic import Field, PrivateAttr, TypeAdapter, ValidationError, create_model, field_validator, model_validator

from cvs.lib.inference.utils.serving_flags import refuse_false
from cvs.lib.inference.utils.vllm_metrics import validate_threshold_spec
from cvs.lib.utils.config_loader import load_variant as load_inference_variant
from cvs.parsers.schemas import (
    HARNESS_SERVER_FLAGS,
    KV_TRANSFER_BACKENDS,
    OLD_KEY_DROPPED,
    OLD_KEY_UNMAPPED,
    UNIFIED_GATED_METRICS,
    InferenceVariantConfig,
    OldKey,
    ServingBenchmarkParams,
    ServingServerParams,
    _Forbid,
    check_container_network_env,
    check_flags,
    check_kv_transfer_backend,
    check_not_implemented,
    not_implemented_names,
    old_accuracy_rule,
    old_metric_name_rule,
    old_timeout_rule,
    parse_cell_key,
    resolve_old_keys,
)

# Server flags the vLLM job writes itself from the shared fields and the vllm block.
_HARNESS_SERVER_FLAGS = frozenset(
    {
        "headless",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "data_parallel_size",
        "enable_expert_parallel",
        "max_model_len",
        "distributed_executor_backend",
    }
)
MOONCAKE_CONNECTOR = "MooncakeConnector"
MORIIO_CONNECTOR = "MoRIIOConnector"
NIXL_CONNECTOR = "NixlConnector"
# The shared kv_transfer_backend name of each connector class the disaggregated suite's proxy speaks.
CONNECTOR_BY_BACKEND = {"mooncake": MOONCAKE_CONNECTOR, "mori": MORIIO_CONNECTOR, "nixl": NIXL_CONNECTOR}


def connector_of(server):
    """The connector class that ``server.kv_transfer_backend`` names; None when no backend is set."""
    return CONNECTOR_BY_BACKEND.get(server.kv_transfer_backend)


# kv_connector_extra_config keys CVS sets for MoRIIO from the host list and the disaggregation ports.
_MORIIO_MANAGED_EXTRA_CONFIG = frozenset({"proxy_ip", "proxy_ping_port", "http_port", "handshake_port", "notify_port"})
# Client flags that take false: the job always sends --ignore-eos unless told not to.
_BOOLEAN_CLIENT_FLAGS = frozenset({"ignore_eos", "trust_remote_code"})
# Client flags the job sets from timeouts.client_s.
_CLIENT_WAIT_FLAGS = frozenset({"client_initial_wait_s", "client_poll_iterations", "client_poll_wait_s"})
# Shared fields vLLM does not run yet, in the order the error names them.
_NOT_IMPLEMENTED_FIELDS = (
    "server_params.prefill_nnodes",
    "benchmark_params.scaling_baseline_output_throughput",
    "accuracy.custom_eval",
    "accuracy.quant_parity",
    "accuracy.mtp_quality",
)
# Shared metric names vLLM does not report.
_UNREPORTED_METRICS = frozenset(
    {
        "output_throughput_per_gpu",
        "mfu",
        "spec_acceptance_rate",
        "mean_spec_acceptance_length",
        "spec_num_drafts",
        "spec_draft_tokens",
        "spec_accepted_tokens",
        "mean_spec_tokens",
        "mtp_quality.empty_or_repeat_ratio",
        "mtp_quality.chat_template_match",
        "quant_parity.probe_match",
        "scaling_efficiency_pct",
        "pass_rate",
    }
)
_UNREPORTED_THRESHOLD_SECTIONS = ("custom_eval", "quant_parity", "mtp_quality")


RunCell = namedtuple("RunCell", "key isl osl tp pp concurrency")
ResolvedRun = namedtuple("ResolvedRun", "cell benchmark_params")


def parse_run_cell(key):
    return RunCell(key, **parse_cell_key(key))


def _refuse_false(flags, section, allowed=frozenset()):
    for name, value in flags.items():
        if name in allowed:
            if not isinstance(value, bool):
                raise ValueError(f"{section}.{name} must be true or false")
        elif value is False:
            raise ValueError(f"{section}.{name}=false is ambiguous; omit it or use the option's negative flag")


def _check_disaggregation(self):
    server = self.server_params
    ports = [server.port, server.prefill_port, server.decode_port]
    if len(set(ports)) != len(ports):
        raise ValueError(
            "server_params.port (the proxy), server_params.prefill_port and server_params.decode_port must differ"
        )
    reserved = set(VllmServerParams.model_fields) | HARNESS_SERVER_FLAGS | _HARNESS_SERVER_FLAGS
    for name in ("prefill", "decode"):
        section = f"server_params.{name}_engine_args"
        role_args = getattr(server, f"{name}_engine_args")
        check_flags(role_args, section, reserved)
        _refuse_false(role_args, section)
    # Only the ports of the connector kv_transfer_backend names are checked: the other connectors' ports keep their
    # defaults and are never opened, so checking them would reject valid configs.
    connector = connector_of(server)
    if connector == MORIIO_CONNECTOR:
        managed = sorted(_MORIIO_MANAGED_EXTRA_CONFIG & set(server.kv_connector_extra_config))
        if managed:
            raise ValueError(
                f"server_params.kv_connector_extra_config cannot set {managed}: CVS sets them from the host list "
                "and the disaggregation ports"
            )
        moriio_ports = {
            "server_params.port": server.port,
            "server_params.prefill_port": server.prefill_port,
            "server_params.decode_port": server.decode_port,
            "server_params.proxy_ping_port": server.proxy_ping_port,
            "server_params.handshake_port": server.handshake_port,
            "server_params.notify_port": server.notify_port,
        }
        if len(set(moriio_ports.values())) != len(moriio_ports):
            raise ValueError(f"MoRIIOConnector needs different ports for {', '.join(moriio_ports)}")
    extra_port = {NIXL_CONNECTOR: "side_channel_port", MOONCAKE_CONNECTOR: "bootstrap_port"}.get(connector)
    if extra_port and getattr(server, extra_port) in ports:
        raise ValueError(
            f"server_params.{extra_port} must differ from server_params.port, server_params.prefill_port "
            "and server_params.decode_port"
        )


def _check_vllm(self):
    server = self.server_params
    names = not_implemented_names(
        self,
        fields=_NOT_IMPLEMENTED_FIELDS,
        metrics=_UNREPORTED_METRICS,
        threshold_sections=_UNREPORTED_THRESHOLD_SECTIONS,
    )
    check_not_implemented("vLLM", names)

    if server.dp > 1:
        if not server.ep:
            raise ValueError("server_params.dp > 1 requires server_params.ep=true")
        if server.pp != 1 or self.vllm.distributed_executor_backend != "mp":
            raise ValueError(
                "server_params.dp > 1 requires server_params.pp=1 and vllm.distributed_executor_backend=mp"
            )

    check_flags(server.engine_args, "server_params.engine_args", _HARNESS_SERVER_FLAGS)
    refuse_false(server.engine_args, "server_params.engine_args")
    check_flags(self.benchmark_params.client_args, "benchmark_params.client_args", _CLIENT_WAIT_FLAGS)
    refuse_false(self.benchmark_params.client_args, "benchmark_params.client_args", _BOOLEAN_CLIENT_FLAGS)
    for key, overrides in self.sweeps.items():
        check_flags(overrides, f"sweeps.{key}", _CLIENT_WAIT_FLAGS)
        refuse_false(overrides, f"sweeps.{key}", _BOOLEAN_CLIENT_FLAGS)

    check_container_network_env(self.container)
    if DISAGG_SERVER_FIELDS & set(server.model_fields_set):
        _check_disaggregation(self)

    unknown = sorted(set(self.thresholds.cells) - set(self.sweeps))
    if unknown:
        raise ValueError(f"threshold cells have no matching sweep: {unknown}")
    for cell_key, cell in self.thresholds.cells.items():
        for metric, spec in cell.items():
            if "optional" in spec.model_fields_set:
                raise ValueError(f"{cell_key}.{metric}: vLLM thresholds do not support optional")
            validate_threshold_spec(metric, spec.model_dump())
    self._run_cells = {key: parse_run_cell(key) for key in self.sweeps}
    return self


def _refuse_nnodes(cls, value):
    if isinstance(value, dict) and "nnodes" in value:
        raise ValueError("server_params cannot override harness fields: ['nnodes']")
    return value


class _VllmVariant(InferenceVariantConfig):
    _effective_topology = PrivateAttr(default=None)
    # The suite module that runs the config; vllm_distributed on one host runs in single mode.
    _suite = PrivateAttr(default="")
    _run_cells = PrivateAttr(default_factory=dict)

    @property
    def model_id(self):
        return self.server_params.model

    def bind_effective_topology(self, topology, suite=""):
        self._effective_topology = topology
        self._suite = suite

    def check_disaggregation_connector(self):
        """Fail when the disaggregation settings clash, the engine args carry their own ``kv_transfer_config``, or the
        connector cannot serve the hosts.

        The suite builds each role's ``kv_transfer_config`` from ``server_params.kv_transfer_backend``.
        Run by the disaggregated suite rather than at load, because the
        connector only matters once the suite has resolved the hosts. The port and role-argument checks run again
        here so that every disaggregated run gets them, whichever keys the config sets.
        """
        server = self.server_params
        check_kv_transfer_backend(server)
        _check_disaggregation(self)
        for where, args in (
            ("server_params.engine_args", server.engine_args),
            ("server_params.prefill_engine_args", server.prefill_engine_args),
            ("server_params.decode_engine_args", server.decode_engine_args),
        ):
            if "kv_transfer_config" in args:
                raise ValueError(
                    f"{where} sets kv_transfer_config, which the disaggregated suite builds from "
                    f"server_params.kv_transfer_backend ({', '.join(KV_TRANSFER_BACKENDS)}). Remove it from {where}"
                )
        topology = self._effective_topology
        if connector_of(server) == MORIIO_CONNECTOR and topology is not None:
            spanning = [name for name in ("prefill", "decode") if len(getattr(topology, name).hosts) > 1]
            if spanning:
                raise ValueError(
                    f"the CVS proxy registers one {MORIIO_CONNECTOR} host per role, but the {' and '.join(spanning)} "
                    f"role spans several hosts; use {MOONCAKE_CONNECTOR} or {NIXL_CONNECTOR}, "
                    "or give each role one host"
                )

    def cell(self, key):
        return self._run_cells[key]

    def expected_cells(self):
        return list(self.runs)

    def cell_key(self, isl, osl, concurrency, **_unused):
        return f"ISL={isl},OSL={osl},TP={self.server_params.tp},PP={self.server_params.pp},CONC={concurrency}"

    def client_values(self, overrides=None):
        """The shared client fields, then ``client_args``, then ``overrides``, as one flat map."""
        values = self.benchmark_params.model_dump(exclude={"client_args", "scaling_baseline_output_throughput"})
        values.update(self.benchmark_params.client_args)
        values.update(overrides or {})
        return values

    def resolved_runs(self):
        resolved = []
        for key in self.runs:
            cell = self.cell(key)
            values = self.client_values(self.sweeps[key])
            values.update(
                {"random_input_len": cell.isl, "random_output_len": cell.osl, "max_concurrency": cell.concurrency}
            )
            resolved.append(ResolvedRun(cell=cell, benchmark_params=values))
        return resolved


VllmBlock = create_model(
    "VllmBlock",
    __base__=_Forbid,
    distributed_executor_backend=(Literal["mp", "ray"], "mp"),
)


# vLLM's server_params: the shared serving fields plus the disaggregated suite's flat keys.
VllmServerParams = create_model(
    "VllmServerParams",
    __base__=ServingServerParams,
    # Connector options, written under kv_transfer_config.kv_connector_extra_config on both roles.
    kv_connector_extra_config=(dict, Field(default_factory=dict)),
    # vllm serve port of each instance; server_params.port is the proxy.
    prefill_port=(int, 8100),
    decode_port=(int, 8200),
    # MooncakeConnector: bootstrap server port of the prefill instance.
    bootstrap_port=(int, 8998),
    # MoRIIOConnector: the proxy's registration port, and the first handshake and notify ports of each instance.
    proxy_ping_port=(int, 36367),
    handshake_port=(int, 6301),
    notify_port=(int, 61005),
    # NixlConnector: first handshake port of each instance's side channel; data-parallel rank N listens on it plus N.
    side_channel_port=(int, 5600),
)
# The role maps and transfer backend are shared server fields, so they are named here as disaggregation fields.
DISAGG_SERVER_FIELDS = (frozenset(VllmServerParams.model_fields) - frozenset(ServingServerParams.model_fields)) | {
    "prefill_engine_args",
    "decode_engine_args",
    "kv_transfer_backend",
}

VllmConfig = create_model(
    "VllmConfig",
    __base__=_VllmVariant,
    __validators__={
        "_refuse_nnodes": field_validator("server_params", mode="before")(_refuse_nnodes),
        "_check_vllm": model_validator(mode="after")(_check_vllm),
    },
    server_params=(VllmServerParams, ...),
    vllm=(VllmBlock, Field(default_factory=VllmBlock)),
    # "auto" discovers the devices.
    ib_hca_devices=(Union[Literal["auto"], List[str], None], "auto"),
    ib_netdev=(Optional[str], None),
)


# ---------- old vLLM keys ----------

_OLD_KEYS = {
    "server_params.tensor_parallel_size": "server_params.tp",
    "server_params.pipeline_parallel_size": "server_params.pp",
    "server_params.dist_init_port": "server_params.master_port",
    "server_params.distributed_executor_backend": "vllm.distributed_executor_backend",
    "accuracy.tasks": "accuracy.lm_eval.tasks",
}
_OLD_SERVER_FIELDS = frozenset(
    {
        "backend",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "dist_init_port",
        "max_model_len",
        "server_poll_iterations",
        "server_poll_wait_s",
        "server_warmup_wait_s",
        "distributed_executor_backend",
    }
)
_OLD_CLIENT_FIELDS = frozenset(
    {
        "backend",
        "dataset_name",
        "client_poll_iterations",
        "client_poll_wait_s",
        "client_initial_wait_s",
        "trust_remote_code",
        "ignore_eos",
    }
)
# The old wait and poll keys, each with the old schema's default for a key the config leaves out.
_OLD_SERVER_WAITS = (
    ("server_params", "server_warmup_wait_s", 330),
    ("server_params", "server_poll_iterations", 60),
    ("server_params", "server_poll_wait_s", 60),
)
_OLD_CLIENT_WAITS = (
    ("benchmark_params", "client_initial_wait_s", 120),
    ("benchmark_params", "client_poll_iterations", 20),
    ("benchmark_params", "client_poll_wait_s", 60),
)
# Old client keys that move to client_args only when they change the client command.
_OLD_CLIENT_DEFAULTS = {"dataset_name": "random", "ignore_eos": True, "trust_remote_code": False}
_OLD_CELL_TIMEOUT_KEYS = _CLIENT_WAIT_FLAGS
_OLD_DEFAULT_NUM_PROMPTS = 3200
_OLD_METRIC_NAMES = {
    "queue_time_p50_ms": "p50_queue_time_ms",
    "queue_time_p95_ms": "p95_queue_time_ms",
    "prefill_time_p50_ms": "p50_prefill_time_ms",
    "prefill_time_p95_ms": "p95_prefill_time_ms",
    "decode_throughput_p50": "p50_decode_throughput",
}
_OLD_THRESHOLD_KINDS = {"max_ms": "max", "min_tok_s": "min"}
_NEW_SERVER_FIELDS = frozenset(ServingServerParams.model_fields)
_NEW_CLIENT_FIELDS = frozenset(ServingBenchmarkParams.model_fields)


def _section(config, name):
    value = config.get(name) if isinstance(config, dict) else None
    return value if isinstance(value, dict) else {}


def _is_old_config(config):
    return "tensor_parallel_size" in _section(config, "server_params")


def _first_wait_plus_polls(first_wait, polls, per_poll):
    return first_wait + polls * per_poll


def _fixed_value_row(value, expected):
    return OLD_KEY_DROPPED if value == expected else OLD_KEY_UNMAPPED


def _client_rule(config):
    rows = {}
    server = _section(config, "server_params")
    benchmark = _section(config, "benchmark_params")
    if "backend" in server:
        rows["server_params.backend"] = _fixed_value_row(server["backend"], "vllm")
    if "backend" in benchmark:
        rows["benchmark_params.backend"] = _fixed_value_row(benchmark["backend"], "vllm")
    for key, default in _OLD_CLIENT_DEFAULTS.items():
        if key in benchmark:
            value = _old_value(benchmark[key], default)
            if value == default:
                rows[f"benchmark_params.{key}"] = OLD_KEY_DROPPED
            else:
                rows[f"benchmark_params.{key}"] = OldKey(f"benchmark_params.client_args.{key}", value=value)
    if _is_old_config(config) and "master_port" in server:
        raise ValueError("server_params cannot override harness fields: ['master_port']")
    return rows


def _old_value(value, default):
    """An old value as the old schema read it, so a quoted boolean keeps its meaning."""
    if isinstance(default, bool):
        try:
            return TypeAdapter(bool).validate_python(value)
        except ValidationError:
            return value
    return value


def _flags_rule(config):
    """Move the native flags an old config wrote beside the harness fields."""
    if not _is_old_config(config):
        return {}
    rows = {}
    server = _section(config, "server_params")
    if "max_model_len" in server:
        usable = not isinstance(server["max_model_len"], bool)
        rows["server_params.max_model_len"] = "server_params.max_model_length" if usable else OLD_KEY_UNMAPPED
    for section, old_fields, new_fields, target in (
        ("server_params", _OLD_SERVER_FIELDS, _NEW_SERVER_FIELDS, "engine_args"),
        ("benchmark_params", _OLD_CLIENT_FIELDS, _NEW_CLIENT_FIELDS, "client_args"),
    ):
        for key in _section(config, section):
            if key not in old_fields and key not in new_fields and not key.startswith("_"):
                rows[(section, key)] = OldKey((section, target, key))
    if "num_prompts" not in _section(config, "benchmark_params"):
        rows["benchmark_params.num_prompts"] = OldKey("benchmark_params.num_prompts", value=_OLD_DEFAULT_NUM_PROMPTS)
    return rows


def resolve_old_vllm_keys(raw):
    """Map an old vLLM config, with its attached ``thresholds``, to the current names.

    Returns the converted config and one warning message, or the input and
    ``None`` when it holds no old key.
    """
    converted, message = resolve_old_keys(
        raw,
        _OLD_KEYS,
        rules=(
            _client_rule,
            old_timeout_rule(
                "timeouts.server_ready_s", _OLD_SERVER_WAITS, _first_wait_plus_polls, force=_is_old_config
            ),
            old_timeout_rule(
                "timeouts.client_s",
                _OLD_CLIENT_WAITS,
                _first_wait_plus_polls,
                force=_is_old_config,
                sweep_keys=_OLD_CELL_TIMEOUT_KEYS,
            ),
            _flags_rule,
            old_accuracy_rule(_OLD_THRESHOLD_KINDS),
            old_metric_name_rule(_OLD_METRIC_NAMES),
        ),
        message="Deprecated vLLM config keys: {keys}. Use the new names; old keys will be removed in a future release.",
        label="vLLM config",
    )
    return converted, message


def load_variant(config_path, cluster_dict, warn=True):
    """Load and validate one vLLM config against its resolved cluster dict.

    Runs the shared inference load path with `VllmConfig` and vLLM's old-key
    tables: placeholders, the threshold file it names (none records every
    metric without gating), one warning naming each old key unless ``warn`` is
    false, an ``info`` spec for each unified gated metric a cell lacks, then
    validation. A config that does not validate raises
    `ConfigError` naming each field, never a value.
    """
    return load_inference_variant(
        config_path,
        cluster_dict,
        VllmConfig,
        "vLLM",
        resolve_old=resolve_old_vllm_keys,
        gated=UNIFIED_GATED_METRICS,
        unreported=_UNREPORTED_METRICS,
        warn=warn,
    )
