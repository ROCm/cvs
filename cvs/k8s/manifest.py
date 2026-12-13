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

from cvs.k8s.facts import GPUS_PER_NODE, NIC_RESOURCE, QUEUE
from cvs.k8s.naming import RUN_LABEL

CLI_VERSION_ANNOTATION = "cvs.amd.com/cli-version"
CONFIG_KEY = "config.json"
HOSTNAME_LABEL = "kubernetes.io/hostname"
QUEUE_LABEL = "kueue.x-k8s.io/queue-name"
CONFIG_DIR = "/etc/cvs"
SCRATCH_DIR = "/var/lib/cvs"
GPU_RESOURCE = "amd.com/gpu"

CVS_REQUESTS = {"cpu": "1", "memory": "2Gi"}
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


def _env(spec, names):
    return [
        {"name": "CVS_SCHEDULER", "value": "kubernetes"},
        {"name": "CVS_WORLD_SIZE", "value": str(spec.nodes)},
        {"name": "CVS_AGENT_PORT", "value": str(spec.agent_port)},
        {"name": "CVS_WORKSPACE", "value": spec.workspace.target},
        {"name": "CVS_NODE_WAIT", "value": spec.node_wait},
        {"name": "CVS_K8S_HOSTS", "value": ",".join(names.host_names())},
        _downward("CVS_K8S_JOB_ID", f"metadata.labels['{RUN_LABEL}']"),
        _downward("CVS_K8S_NODE_NAME", "spec.nodeName"),
        _downward("CVS_K8S_POD_IP", "status.podIP"),
        *({"name": switch, "value": "1"} for switch in spec.switches),
    ]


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


def _cvs_container(spec, names, facts):
    resources = {"requests": dict(CVS_REQUESTS)}
    if spec.suite.gpus:
        resources["limits"] = {GPU_RESOURCE: facts.value(GPUS_PER_NODE)}
    if spec.suite.nics:
        resources.setdefault("limits", {})[facts.value(NIC_RESOURCE)] = spec.nic_count
    container = {
        "name": "cvs",
        "image": spec.image,
        "args": ["run", spec.suite.name, "--config_file", f"{CONFIG_DIR}/{CONFIG_KEY}"],
        "env": _env(spec, names),
        "resources": resources,
        "volumeMounts": _volume_mounts(spec)
        + [{"name": _host_volume_name(p), "mountPath": p, "readOnly": True} for p in spec.host_paths],
        "securityContext": {"privileged": True},
    }
    container.update(_probes(spec))
    return container


def _host_volume_name(path):
    return "host" + re.sub(r"[^a-z0-9]+", "-", path)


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
    return mounts + [{"name": "scratch", "mountPath": SCRATCH_DIR}]


def _shared_volume(name, volume):
    if volume.kind == "pvc":
        source = {"persistentVolumeClaim": {"claimName": volume.value}}
    elif volume.kind == "nfs":
        source = {"nfs": {"server": volume.value, "path": volume.export}}
    else:
        source = {"hostPath": {"path": volume.value, "type": "Directory"}}
    return dict(name=name, **source)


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


def _pod_spec(spec, names, facts):
    pod = {
        "subdomain": names.service,
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "enableServiceLinks": False,
        "terminationGracePeriodSeconds": TERMINATION_GRACE_SECONDS,
        "affinity": _affinity(spec, names),
        "containers": [_cvs_container(spec, names, facts)],
        "volumes": [{"name": "config", "configMap": {"name": names.config_map}}]
        + [_shared_volume(name, volume) for name, volume in _shared_volumes(spec)]
        + [{"name": "scratch", "emptyDir": {}}]
        # No hostPath type: a path missing on the node must not stop the pod; its checks report not available.
        + [{"name": _host_volume_name(p), "hostPath": {"path": p}} for p in spec.host_paths],
        "hostNetwork": True,
        # Host network still has to resolve the run's <job>-<index>.<service> names.
        "dnsPolicy": "ClusterFirstWithHostNet",
    }
    if spec.node_selector:
        pod["nodeSelector"] = dict(spec.node_selector)
    if spec.tolerations:
        pod["tolerations"] = list(spec.tolerations)
    if spec.image_pull_secret:
        pod["imagePullSecrets"] = [{"name": spec.image_pull_secret}]
    return pod


def _job(spec, names, facts, cli_version):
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
        "spec": _pod_spec(spec, names, facts),
    }
    metadata = _metadata(names.job, spec, names, cli_version)
    if facts.value(QUEUE):
        metadata["labels"][QUEUE_LABEL] = facts.value(QUEUE)
    return {"apiVersion": "batch/v1", "kind": "Job", "metadata": metadata, "spec": job_spec}


def build_manifest(spec, facts, names, cli_version):
    """The run's objects in apply order (ConfigMap, Service, Job); it never reads the cluster."""
    if not spec.suite.gpus and not spec.nodelist and not spec.node_selector:
        raise ManifestError(
            f"suite {spec.suite.name!r} requests no GPUs, so with --nodes its pods could land on any node; "
            "add --node-selector for the GPU nodes, or use --nodelist"
        )
    if spec.suite.nics and not facts.value(NIC_RESOURCE):
        raise ManifestError(
            f"suite {spec.suite.name!r} uses the backend NICs; pass --nic-resource with the NIC device plugin's "
            "resource name, such as rdma/rdma_ionic or amd.com/nic"
        )
    config_map = {
        "apiVersion": "v1",
        "kind": "ConfigMap",
        "metadata": _metadata(names.config_map, spec, names, cli_version),
        "data": {CONFIG_KEY: json.dumps(spec.config, indent=2)},
    }
    service = {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": _metadata(names.service, spec, names, cli_version),
        "spec": {"clusterIP": "None", "selector": names.labels()},
    }
    return [config_map, service, _job(spec, names, facts, cli_version)]


class _Dumper(yaml.SafeDumper):
    pass


def _represent_str(dumper, value):
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Dumper.add_representer(str, _represent_str)


def dump_manifest(objects):
    """YAML for kubectl. Multi-line values, such as the shipped config, are written as block literals."""
    return yaml.dump_all(objects, Dumper=_Dumper, sort_keys=False, default_flow_style=False)
