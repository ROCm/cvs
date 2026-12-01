'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.
'''

import json
import math

import yaml

from cvs.k8s import suites
from cvs.k8s.facts import GPUS_PER_NODE, LIMIT_RANGE, QUOTA_REMAINING
from cvs.k8s.naming import RUN_LABEL
from cvs.k8s.resources import cvs_resources
from cvs.k8s.spec import format_duration

CLI_VERSION_ANNOTATION = "cvs.amd.com/cli-version"
CONFIG_KEY = "config.json"
CONFIG_DIR = "/etc/cvs"
SCRATCH_DIR = "/var/lib/cvs"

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
    container = {
        "name": "cvs",
        "image": spec.image,
        "args": ["run", spec.suite, "--config_file", f"{CONFIG_DIR}/{CONFIG_KEY}"],
        "env": _env(spec, names, cpu_count),
        "resources": resources,
        "volumeMounts": [
            {"name": "config", "mountPath": CONFIG_DIR, "readOnly": True},
            {"name": "workspace", "mountPath": spec.workspace.target},
            {"name": "scratch", "mountPath": SCRATCH_DIR},
        ],
    }
    container.update(_probes(spec))
    return container


def _workspace_volume(workspace):
    if workspace.kind == "pvc":
        source = {"persistentVolumeClaim": {"claimName": workspace.value}}
    elif workspace.kind == "nfs":
        source = {"nfs": {"server": workspace.value, "path": workspace.export}}
    else:
        source = {"hostPath": {"path": workspace.value, "type": "Directory"}}
    return dict(name="workspace", **source)


def _pod_spec(spec, suite, names, facts):
    pod = {
        "subdomain": names.service,
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "enableServiceLinks": False,
        "terminationGracePeriodSeconds": TERMINATION_GRACE_SECONDS,
        "affinity": {
            "podAntiAffinity": {
                "requiredDuringSchedulingIgnoredDuringExecution": [
                    {"topologyKey": "kubernetes.io/hostname", "labelSelector": {"matchLabels": names.labels()}}
                ]
            }
        },
        "containers": [_cvs_container(spec, suite, names, facts)],
        "volumes": [
            {"name": "config", "configMap": {"name": names.config_map}},
            _workspace_volume(spec.workspace),
            {"name": "scratch", "emptyDir": {}},
        ],
    }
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
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": _metadata(names.job, spec, names, cli_version),
        "spec": job_spec,
    }


def build_manifest(spec, facts, names, cli_version):
    """Return the run's objects in apply order: ConfigMap, Service, Job.

    A pure function of its arguments; it never reads the cluster.
    """
    if names.nodes != spec.nodes:
        raise ManifestError(f"run names were made for {names.nodes} nodes, but the run has {spec.nodes}")
    suite = suites.lookup(spec.suite)
    if suite.profile != suites.HOST:
        raise ManifestError(
            f"suite {spec.suite!r} runs in its own workload container, which cvs k8s-job generate does not support yet"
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
    return [config_map, service, _job(spec, suite, names, facts, cli_version)]


class _Dumper(yaml.SafeDumper):
    pass


def _represent_str(dumper, value):
    style = "|" if "\n" in value else None
    return dumper.represent_scalar("tag:yaml.org,2002:str", value, style=style)


_Dumper.add_representer(str, _represent_str)


def dump_manifest(objects):
    """YAML for kubectl. Multi-line values, such as the shipped config, are written as block literals."""
    return yaml.dump_all(objects, Dumper=_Dumper, sort_keys=False, default_flow_style=False)
