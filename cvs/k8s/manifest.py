'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import math
import re

import yaml

from cvs.k8s import suites
from cvs.k8s.facts import (
    GPUS_PER_NODE,
    LIMIT_RANGE,
    NETWORK_POLICY,
    NIC_RESOURCE,
    NODE_LABELS,
    PRIVILEGED,
    QUEUE,
    QUOTA_REMAINING,
)
from cvs.k8s.naming import RUN_LABEL
from cvs.k8s.resources import cvs_resources
from cvs.k8s.spec import CONFIG_DIR, ENV_DIR, SCRATCH_DIR, format_duration

CLI_VERSION_ANNOTATION = "cvs.amd.com/cli-version"
CONFIG_KEY = "config.json"
ENV_KEY_PREFIX = "env-"
# The API server refuses a ConfigMap above 1 MiB; warn well before that.
CONFIG_MAP_WARN_BYTES = 512 * 1024
CONFIG_MAP_MAX_BYTES = 1024 * 1024
HOSTNAME_LABEL = "kubernetes.io/hostname"
POD_SECURITY_PRIVILEGED = "pod-security.kubernetes.io/enforce=privileged"
QUEUE_LABEL = "kueue.x-k8s.io/queue-name"

STARTUP_PERIOD_SECONDS = 3
READINESS_PERIOD_SECONDS = 30
READINESS_FAILURE_THRESHOLD = 10
TERMINATION_GRACE_SECONDS = 60


class ManifestError(ValueError):
    """A run that generate cannot write a manifest for."""


def _metadata(name, spec, names, cli_version):
    return {
        "name": name,
        "namespace": spec.namespace,
        "labels": names.labels(),
        "annotations": {CLI_VERSION_ANNOTATION: cli_version},
    }


def _downward(name, field):
    return {"name": name, "valueFrom": {"fieldRef": {"fieldPath": field}}}


def _env(spec, names, cpu_count):
    env = [
        {"name": "CVS_SCHEDULER", "value": "kubernetes"},
        {"name": "CVS_WORLD_SIZE", "value": str(spec.nodes)},
        {"name": "CVS_AGENT_PORT", "value": str(spec.agent_port)},
        {"name": "CVS_WORKSPACE", "value": spec.workspace.target},
        {"name": "CVS_NODE_WAIT", "value": format_duration(spec.node_wait_seconds)},
        {"name": "CVS_K8S_HOSTS", "value": ",".join(names.host_names())},
        _downward("CVS_K8S_JOB_ID", f"metadata.labels['{RUN_LABEL}']"),
        _downward("CVS_K8S_NODE_NAME", "spec.nodeName"),
        _downward("CVS_K8S_NODE_IP", "status.hostIP"),
        _downward("CVS_K8S_POD_NAME", "metadata.name"),
        _downward("CVS_K8S_POD_IP", "status.podIP"),
    ]
    if cpu_count is not None:
        env.append({"name": "CVS_CPU_COUNT", "value": str(cpu_count)})
    return env


def _probes(spec):
    """The startup probe covers the node wait. With no limit (0) there is none: nothing would restart the pod anyway."""
    probes = {
        "readinessProbe": {
            "httpGet": {"path": "/readyz", "port": spec.agent_port},
            "periodSeconds": READINESS_PERIOD_SECONDS,
            "failureThreshold": READINESS_FAILURE_THRESHOLD,
        }
    }
    if spec.node_wait_seconds:
        probes["startupProbe"] = {
            "httpGet": {"path": "/healthz", "port": spec.agent_port},
            "periodSeconds": STARTUP_PERIOD_SECONDS,
            "failureThreshold": math.ceil(spec.node_wait_seconds / STARTUP_PERIOD_SECONDS),
        }
    return probes


def _cvs_container(spec, suite, names, facts):
    resources, cpu_count = cvs_resources(
        facts.value(GPUS_PER_NODE) if suite.gpus else 0,
        spec.nodes,
        limit_range=facts.value(LIMIT_RANGE),
        quota_remaining=facts.value(QUOTA_REMAINING),
    )
    if suites.uses_nics(suite, spec.nodes):
        resources.setdefault("limits", {})[facts.value(NIC_RESOURCE)] = spec.nic_count
    container = {
        "name": "cvs",
        "image": spec.image,
        "args": ["run", spec.suite, "--config_file", f"{CONFIG_DIR}/{CONFIG_KEY}"],
        "env": _env(spec, names, cpu_count),
        "resources": resources,
        "volumeMounts": _volume_mounts(spec),
    }
    if suite.profile == suites.HOST:
        container["securityContext"] = {"privileged": True}
        container["volumeMounts"] += [
            {"name": _host_volume_name(p), "mountPath": p, "readOnly": True} for p in spec.host_paths
        ]
    container.update(_probes(spec))
    return container


def _host_volume_name(path):
    return "host" + re.sub(r"[^a-z0-9]+", "-", path)


def _host_volumes(spec):
    """No hostPath type: a path missing on the node must not stop the pod; its checks report not available."""
    return [{"name": _host_volume_name(p), "hostPath": {"path": p}} for p in spec.host_paths]


def _shared_volumes(spec):
    return [("workspace", spec.workspace)] + ([("data", spec.data)] if spec.data else [])


def _volume_mounts(spec):
    mounts = [{"name": "config", "mountPath": CONFIG_DIR, "readOnly": True}]
    for name, volume in _shared_volumes(spec):
        mount = {"name": name, "mountPath": volume.target}
        if volume.subpath:
            mount["subPath"] = volume.subpath
        if volume.readonly:
            mount["readOnly"] = True
        mounts.append(mount)
    mounts.append({"name": "scratch", "mountPath": SCRATCH_DIR})
    return mounts


def _shared_volume(name, volume):
    if volume.kind == "pvc":
        source = {"persistentVolumeClaim": {"claimName": volume.value}}
    elif volume.kind == "nfs":
        source = {"nfs": {"server": volume.value, "path": volume.export}}
    else:
        source = {"hostPath": {"path": volume.value, "type": "Directory"}}
    return dict(name=name, **source)


def _config_volume(spec, names):
    config_map = {"name": names.config_map}
    if spec.env_scripts:
        env_dir = ENV_DIR[len(CONFIG_DIR) + 1 :]
        config_map["items"] = [{"key": CONFIG_KEY, "path": CONFIG_KEY}] + [
            {"key": ENV_KEY_PREFIX + s.name, "path": f"{env_dir}/{s.name}"} for s in spec.env_scripts
        ]
    return {"name": "config", "configMap": config_map}


def _affinity(spec, names):
    """One pod per node; a --nodelist run also pins the pods to the listed nodes, on top of --node-selector."""
    affinity = {
        "podAntiAffinity": {
            "requiredDuringSchedulingIgnoredDuringExecution": [
                {"topologyKey": HOSTNAME_LABEL, "labelSelector": {"matchLabels": names.labels()}}
            ]
        }
    }
    if spec.nodelist:
        term = {"matchExpressions": [{"key": HOSTNAME_LABEL, "operator": "In", "values": list(spec.nodelist)}]}
        affinity["nodeAffinity"] = {"requiredDuringSchedulingIgnoredDuringExecution": {"nodeSelectorTerms": [term]}}
    return affinity


def _check_nics(spec, suite, facts):
    if suites.uses_nics(suite, spec.nodes) and not facts.value(NIC_RESOURCE):
        raise ManifestError(
            f"suite {spec.suite!r} uses the backend NICs; pass --nic-resource with the NIC device plugin's "
            "resource name, such as rdma/rdma_ionic or amd.com/nic"
        )


def _network_policy(spec, names, cli_version):
    """Ingress only from the run's own pods, on every port; egress is left open."""
    run_pods = {"podSelector": {"matchLabels": names.labels()}}
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": _metadata(names.network_policy, spec, names, cli_version),
        "spec": {"podSelector": run_pods["podSelector"], "policyTypes": ["Ingress"], "ingress": [{"from": [run_pods]}]},
    }


def _check_privilege(spec, suite, facts):
    if suite.profile == suites.HOST and not facts.value(PRIVILEGED):
        raise ManifestError(
            f"suite {spec.suite!r} checks the host and needs a privileged pod; "
            f"run it in a namespace labelled {POD_SECURITY_PRIVILEGED} (source: {facts.source(PRIVILEGED)})"
        )


def _check_placement(spec, suite, facts):
    if not suite.gpus and not spec.nodelist and not spec.node_selector:
        raise ManifestError(
            f"suite {spec.suite!r} requests no GPUs, so with --nodes its pods could land on any node; "
            "add --node-selector for the GPU nodes, or use --nodelist"
        )
    node_labels = facts.value(NODE_LABELS)
    if not spec.nodelist or node_labels is None:
        return
    for node in spec.nodelist:
        if node not in node_labels:
            raise ManifestError(f"--nodelist {node}: no such node in the cluster")
        missing = {k: v for k, v in spec.node_selector.items() if node_labels[node].get(k) != v}
        if missing:
            labels = ",".join(f"{k}={v}" for k, v in missing.items())
            raise ManifestError(f"--nodelist {node}: the node does not have the --node-selector label {labels}")


def _pod_spec(spec, suite, names, facts):
    pod = {
        "subdomain": names.service,
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "enableServiceLinks": False,
        "terminationGracePeriodSeconds": TERMINATION_GRACE_SECONDS,
        "affinity": _affinity(spec, names),
        "containers": [_cvs_container(spec, suite, names, facts)],
        "volumes": [_config_volume(spec, names)]
        + [_shared_volume(name, volume) for name, volume in _shared_volumes(spec)]
        + [{"name": "scratch", "emptyDir": {}}],
    }
    if suite.profile == suites.HOST:
        pod["hostNetwork"] = True
        # Host network still has to resolve the run's <job>-<index>.<service> names.
        pod["dnsPolicy"] = "ClusterFirstWithHostNet"
        pod["volumes"] += _host_volumes(spec)
    if spec.node_selector:
        pod["nodeSelector"] = dict(spec.node_selector)
    if spec.tolerations:
        pod["tolerations"] = list(spec.tolerations)
    if spec.image_pull_secret:
        pod["imagePullSecrets"] = [{"name": spec.image_pull_secret}]
    return pod


def _job(spec, suite, names, facts, cli_version):
    job_spec = {
        "completionMode": "Indexed",
        "completions": spec.nodes,
        "parallelism": spec.nodes,
        "backoffLimitPerIndex": 0,
        "maxFailedIndexes": spec.nodes - 1,
    }
    if spec.ttl_seconds is not None:
        job_spec["ttlSecondsAfterFinished"] = spec.ttl_seconds
    job_spec["template"] = {
        "metadata": {"labels": names.labels()},
        "spec": _pod_spec(spec, suite, names, facts),
    }
    metadata = _metadata(names.job, spec, names, cli_version)
    if facts.value(QUEUE):
        metadata["labels"][QUEUE_LABEL] = facts.value(QUEUE)
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": metadata, "spec": job_spec}


def build_manifest(spec, facts, names, cli_version):
    """Return the run's objects in apply order: ConfigMap, Service, NetworkPolicy (unless turned off), Job.

    A pure function of its arguments; it never reads the cluster.
    """
    if names.nodes != spec.nodes:
        raise ManifestError(f"run names were made for {names.nodes} nodes, but the run has {spec.nodes}")
    suite = suites.lookup(spec.suite)
    if suite.profile != suites.HOST:
        raise ManifestError(
            f"suite {spec.suite!r} runs in its own workload container, which cvs k8s-job generate does not support yet"
        )
    _check_privilege(spec, suite, facts)
    _check_placement(spec, suite, facts)
    _check_nics(spec, suite, facts)
    data = {CONFIG_KEY: json.dumps(spec.config, indent=2)}
    data.update((ENV_KEY_PREFIX + s.name, s.content) for s in spec.env_scripts)
    config_map = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": _metadata(names.config_map, spec, names, cli_version),
        "data": data,
    }
    size = config_map_bytes(config_map)
    if size > CONFIG_MAP_MAX_BYTES:
        raise ManifestError(
            f"the config and env scripts come to {size} bytes; a ConfigMap holds at most {CONFIG_MAP_MAX_BYTES}"
        )
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": _metadata(names.service, spec, names, cli_version),
        "spec": {"clusterIP": "None", "selector": names.labels()},
    }
    objects = [config_map, service]
    if facts.value(NETWORK_POLICY):
        objects.append(_network_policy(spec, names, cli_version))
    return objects + [_job(spec, suite, names, facts, cli_version)]


def config_map_bytes(config_map):
    return sum(len(key.encode()) + len(value.encode()) for key, value in config_map["data"].items())


class _Dumper(yaml.SafeDumper):
    pass


def _represent_str(dumper, value):
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Dumper.add_representer(str, _represent_str)


def dump_manifest(objects):
    """YAML for kubectl. Multi-line values, such as the shipped config, are written as block literals."""
    return yaml.dump_all(objects, Dumper=_Dumper, sort_keys=False, default_flow_style=False)
