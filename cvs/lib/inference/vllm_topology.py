'''Effective vLLM topology derived from the selected suite and orchestrator.'''

from copy import deepcopy
from dataclasses import dataclass

from cvs.lib.inference.utils.vllm_config_loader import DISAGG_SERVER_FIELDS


@dataclass(frozen=True)
class EffectiveVllmTopology:
    mode: str
    hosts: tuple[str, ...]
    pipeline_parallel_size: int

    @property
    def nnodes(self) -> int:
        return len(self.hosts)

    @property
    def target_groups(self) -> tuple[tuple[str, ...], ...]:
        return (self.hosts,)


@dataclass(frozen=True)
class EffectiveDisaggTopology:
    """Prefill and decode node groups; each group serves one vLLM instance."""

    prefill: EffectiveVllmTopology
    decode: EffectiveVllmTopology
    mode: str = "disaggregated"

    @property
    def hosts(self):
        return self.prefill.hosts + self.decode.hosts

    @property
    def pipeline_parallel_size(self):
        return self.prefill.pipeline_parallel_size

    @property
    def nnodes(self):
        return len(self.hosts)

    @property
    def target_groups(self):
        return (self.prefill.hosts, self.decode.hosts)


def _socket_netdev_configured(variant):
    container = getattr(variant, "container", None)
    env = getattr(container, "env", {}) if container is not None else {}
    return bool(env.get("NCCL_SOCKET_IFNAME") or getattr(variant, "ib_netdev", None))


def scope_vllm_cluster(mode, cluster):
    """Return the cluster used by the selected suite.

    ``vllm_single`` is intentionally first-host-only. For mapping-style
    ``node_dict``, "first" means JSON insertion order; the scoped head is
    rewritten to that host. Distributed runs retain the complete cluster and
    use their normal single-host fallback when needed.
    """
    if mode != "single":
        return cluster

    scoped = deepcopy(cluster)
    nodes = scoped.get("node_dict")
    if isinstance(nodes, dict) and nodes:
        host, node = next(iter(nodes.items()))
        scoped["node_dict"] = {host: node}
    elif isinstance(nodes, list) and nodes:
        node = nodes[0]
        host = node.get("mgmt_ip")
        scoped["node_dict"] = [node]
    else:
        raise ValueError("vllm_single requires at least one cluster node")
    if not host:
        raise ValueError("the first vllm_single cluster node has no management address")
    scoped["head_node_dict"] = {**scoped.get("head_node_dict", {}), "mgmt_ip": host}
    return scoped


def _resolve_disaggregated_topology(variant, hosts):
    if len(hosts) < 2:
        raise ValueError("vllm_disagg_distributed requires at least two hosts: one prefill group and one decode group")
    prefill_nnodes = variant.server_params.prefill_nnodes
    if prefill_nnodes is None:
        if len(hosts) % 2:
            raise ValueError(
                f"vllm_disagg_distributed splits {len(hosts)} hosts evenly between prefill and decode only when "
                "the host count is even; set server_params.prefill_nnodes for an uneven split"
            )
        prefill_nnodes = len(hosts) // 2
    elif not 1 <= prefill_nnodes < len(hosts):
        raise ValueError(
            f"server_params.prefill_nnodes ({prefill_nnodes}) must leave at least one of the {len(hosts)} hosts "
            "for each of prefill and decode"
        )

    groups = {}
    for role, role_hosts in (("prefill", hosts[:prefill_nnodes]), ("decode", hosts[prefill_nnodes:])):
        try:
            groups[role] = _resolve_group("distributed", variant, role_hosts)
        except ValueError as exc:
            raise ValueError(f"{role} group of {len(role_hosts)} hosts: {exc}") from exc
    return EffectiveDisaggTopology(prefill=groups["prefill"], decode=groups["decode"])


def _reject_disaggregation_fields(variant):
    if getattr(variant.server_params, "prefill_nnodes", None) is not None:
        raise ValueError("server_params.prefill_nnodes applies only to the vllm_disagg_distributed suite")
    explicit = set(getattr(variant.server_params, "model_fields_set", ()))
    disagg = sorted(explicit & DISAGG_SERVER_FIELDS)
    if disagg:
        raise ValueError(f"server_params {disagg} apply only to the vllm_disagg_distributed suite")


def _resolve_group(mode, variant, hosts):
    if mode == "single":
        if len(hosts) != 1:
            raise ValueError("vllm_single orchestrator must be scoped to its first host")
        return EffectiveVllmTopology("single", hosts, variant.server_params.pp)
    if mode != "distributed":
        raise ValueError(f"unknown vLLM mode: {mode!r}")
    if len(hosts) == 1:
        return EffectiveVllmTopology("single", hosts, variant.server_params.pp)

    dp = variant.server_params.dp
    if dp > 1 and dp % len(hosts):
        raise ValueError(
            f"vllm_distributed requires server_params.dp ({dp}) to be a multiple of the number of hosts ({len(hosts)})"
        )
    is_ray = variant.vllm.distributed_executor_backend == "ray"
    effective_pp = variant.server_params.pp
    if effective_pp == 1 and not is_ray and variant.server_params.dp == 1:
        raise ValueError("vllm_distributed requires server_params.pp>1 unless vllm.distributed_executor_backend=ray")
    if not _socket_netdev_configured(variant):
        raise ValueError("vllm_distributed requires container.env.NCCL_SOCKET_IFNAME on multi-host clusters")
    return EffectiveVllmTopology("distributed", hosts, effective_pp)


def resolve_vllm_topology(mode, variant, hosts):
    hosts = tuple(hosts)
    if not hosts:
        raise ValueError("vLLM requires at least one orchestrator host")
    if mode == "disaggregated":
        return _resolve_disaggregated_topology(variant, hosts)
    _reject_disaggregation_fields(variant)
    return _resolve_group(mode, variant, hosts)


def build_vllm_targets(mode, variant, hosts):
    topology = resolve_vllm_topology(mode, variant, hosts)
    return topology.target_groups, topology.pipeline_parallel_size
