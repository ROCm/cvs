import json
import os
import sys
from importlib import metadata

from .base import SubcommandPlugin
from cvs.k8s import spec as k8s_spec
from cvs.k8s.discovery import DiscoveryError, check_run, discover
from cvs.k8s.facts import NETWORK_POLICY, NIC_RESOURCE, PRIVILEGED, QUEUE, TOLERATIONS, ClusterFacts
from cvs.k8s.apply import ApplyError, apply_run
from cvs.k8s.collect import collect_results, write_collector
from cvs.k8s.kubectl import Kubectl, KubectlError
from cvs.k8s.manifest import (
    CONFIG_MAP_WARN_BYTES,
    ManifestError,
    build_manifest,
    config_map_bytes,
    dump_manifest,
)
from cvs.k8s.naming import NamingError, RunNames
from cvs.k8s.suites import UnsupportedSuite
from cvs.lib.utils_lib import _resolve_placeholders_in_dict

_ERRORS = (k8s_spec.SpecError, NamingError, ManifestError, UnsupportedSuite, DiscoveryError, ApplyError, KubectlError)


def _cli_version():
    try:
        return metadata.version("cvs")
    except metadata.PackageNotFoundError:
        return "unknown"


def _fail(message):
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(2)


def _load_config(path):
    try:
        with open(path) as handle:
            config = json.load(handle)
    except (OSError, ValueError) as exc:
        _fail(f"--config_file {path}: {exc}")
    return config


def _flag_facts(args):
    """Cluster facts the user stated with a flag; each wins over a default or a discovered value."""
    facts = ClusterFacts()
    if args.privileged is not None:
        facts.set(PRIVILEGED, args.privileged, "--privileged" if args.privileged else "--no-privileged")
    if args.nic_resource:
        facts.set(NIC_RESOURCE, k8s_spec.parse_resource_name(args.nic_resource, "--nic-resource"), "--nic-resource")
    if not args.network_policy:
        facts.set(NETWORK_POLICY, False, "--no-network-policy")
    if args.queue:
        facts.set(QUEUE, k8s_spec.parse_label_value(args.queue, "--queue"), "--queue")
    if args.toleration:
        facts.set(TOLERATIONS, ", ".join(args.toleration), "--toleration")
    return facts


def _write_private(path, text):
    """Owner-only: a manifest for an SSH suite holds the run's private key."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(text)


class K8sJobPlugin(SubcommandPlugin):
    def get_name(self):
        return "k8s-job"

    def get_cli_status(self):
        return "preview"

    def get_parser(self, subparsers):
        parser = subparsers.add_parser("k8s-job", help="Generate and run CVS suites as Kubernetes Jobs")
        commands = parser.add_subparsers(dest="k8s_command", required=True)
        gen = commands.add_parser("generate", help="Write the Kubernetes manifest for one CVS run")
        gen.add_argument("suite", help="Suite to run, as shown by `cvs list`")
        gen.add_argument("--config_file", required=True, help="Suite config file")
        nodes = gen.add_mutually_exclusive_group(required=True)
        nodes.add_argument("--nodes", help="Number of nodes; the scheduler picks them")
        nodes.add_argument("--nodelist", help="Run on exactly these nodes: n1,n2,...")
        gen.add_argument(
            "--workspace",
            required=True,
            help="Shared workspace: <type>=<value>[,export=<path>][,subpath=<dir>][,target=<path>], "
            "type pvc, nfs or hostpath",
        )
        gen.add_argument(
            "--data", help="Volume for the config's paths.shared_fs: same form as --workspace, plus readonly"
        )
        gen.add_argument(
            "--host-paths",
            help=f"Host paths that host-check suites mount read-only: some of {','.join(k8s_spec.HOST_PATHS)} "
            "(default all), or none",
        )
        privilege = gen.add_mutually_exclusive_group()
        privilege.add_argument(
            "--privileged",
            dest="privileged",
            action="store_true",
            default=None,
            help="The namespace admits privileged pods",
        )
        privilege.add_argument(
            "--no-privileged",
            dest="privileged",
            action="store_false",
            help="The namespace refuses privileged pods; host-check suites cannot run",
        )
        gen.add_argument("--nic-resource", help="NIC device plugin resource, such as rdma/rdma_ionic or amd.com/nic")
        gen.add_argument("--nic-count", help="Units of --nic-resource per pod (default 1, for a shared plugin)")
        gen.add_argument(
            "--no-network-policy",
            dest="network_policy",
            action="store_false",
            help="Leave out the NetworkPolicy that admits traffic only from the run's own pods",
        )
        gen.add_argument("--queue", help="Kueue LocalQueue for the Job")
        gen.add_argument("--image", required=True, help="CVS image, such as <registry>/cvs:<version>")
        gen.add_argument("--namespace", required=True, help="Existing namespace for the run")
        gen.add_argument("--node-selector", action="append", default=[], help="key=value; repeat for more labels")
        gen.add_argument("--toleration", action="append", default=[], help="key=value:effect or key:effect; repeatable")
        gen.add_argument("--image-pull-secret", help="Secret with registry credentials")
        gen.add_argument(
            "--ttl", default=k8s_spec.DEFAULT_TTL, help="Delete the finished Job after this long, or 'infinity'"
        )
        gen.add_argument("--agent-port", default=k8s_spec.DEFAULT_AGENT_PORT, help="CVS agent port in every pod")
        gen.add_argument(
            "--node-wait", default=k8s_spec.DEFAULT_NODE_WAIT, help="Wait for all pods, such as 30m; 0 = no limit"
        )
        gen.add_argument("--kubeconfig", help="kubeconfig for the cluster reads (default: $KUBECONFIG, ~/.kube/config)")
        gen.add_argument("-o", "--output", required=True, help="Manifest file to write")
        apply = commands.add_parser("apply", help="Check, submit and follow a run; exit with pytest's exit code")
        apply.add_argument("manifest", help="Manifest written by cvs k8s-job generate")
        apply.add_argument("--kubeconfig", help="kubeconfig to use (default: $KUBECONFIG, ~/.kube/config)")
        apply.add_argument("--keep", action="store_true", help="Leave the run's objects in place when it ends")
        collect = commands.add_parser(
            "collect-results", help="Copy a run's results from the shared workspace to this machine"
        )
        collect.add_argument("--manifest", required=True, help="Manifest written by cvs k8s-job generate")
        collect.add_argument("--kubeconfig", help="kubeconfig to use (default: $KUBECONFIG, ~/.kube/config)")
        target = collect.add_mutually_exclusive_group()
        target.add_argument("-d", "--directory", help="New directory for the results (default ./<run-id>)")
        target.add_argument("-o", "--output", help="Write the collector pod's manifest here instead of copying")
        parser.set_defaults(_plugin=self)
        return parser

    def get_epilog(self):
        return """
Kubernetes Commands:
  cvs k8s-job generate rvs_cvs --config_file rvs.json --nodes 2 --namespace cvs \\
      --workspace pvc=cvs-shared --image <registry>/cvs:<version> -o cvs-rvs.yaml
  cvs k8s-job apply cvs-rvs.yaml
  cvs k8s-job collect-results --manifest cvs-rvs.yaml -d rvs-results"""

    def run(self, args):
        if args.extra_pytest_args:
            _fail(f"unrecognized arguments: {' '.join(args.extra_pytest_args)}")
        try:
            if args.k8s_command == "apply":
                sys.exit(apply_run(Kubectl(args.kubeconfig), args.manifest, keep=args.keep))
            if args.k8s_command == "collect-results":
                if args.output:
                    write_collector(args.manifest, args.output)
                    return
                sys.exit(collect_results(Kubectl(args.kubeconfig), args.manifest, args.directory))
            self.generate(args)
        except _ERRORS as exc:
            _fail(str(exc))

    def generate(self, args):
        run_spec = k8s_spec.RunSpec(
            suite=args.suite,
            config=_load_config(args.config_file),
            nodes=args.nodes,
            nodelist=args.nodelist,
            image=args.image,
            namespace=args.namespace,
            workspace=args.workspace,
            data=args.data,
            host_paths=args.host_paths,
            nic_count=args.nic_count,
            node_selector=k8s_spec.parse_node_selector(args.node_selector),
            tolerations=[k8s_spec.parse_toleration(t) for t in args.toleration],
            image_pull_secret=args.image_pull_secret,
            ttl=args.ttl,
            agent_port=args.agent_port,
            node_wait=args.node_wait,
        )
        # After the shared_fs rewrite: a config may leave shared_fs as <changeme> for generate to fill in.
        _resolve_placeholders_in_dict(run_spec.config, {}, context_name=f"config file {args.config_file}")
        run_spec.ship_env_scripts()
        cli_version = _cli_version()
        names = RunNames(run_spec.suite, run_spec.nodes)
        facts = _flag_facts(args)
        kubectl = Kubectl(args.kubeconfig)
        warnings = discover(kubectl, run_spec, facts)
        objects = build_manifest(run_spec, facts, names, cli_version)
        warnings += check_run(kubectl, run_spec, facts, objects)
        for warning in warnings:
            print(f"Warning: {warning}", file=sys.stderr)
        size = config_map_bytes(objects[0])
        if size > CONFIG_MAP_WARN_BYTES:
            print(f"Warning: the ConfigMap is {size} bytes, close to the 1 MiB limit", file=sys.stderr)
        tag = k8s_spec.image_tag(run_spec.image)
        if tag and tag != cli_version:
            print(f"Warning: image tag {tag} differs from this CVS CLI ({cli_version})", file=sys.stderr)
        _write_private(args.output, dump_manifest(objects))
        print(f"Run ID: {names.run_id}")
        print(f"Job: {names.job}" + (" (shortened to fit the DNS label limit)" if names.shortened else ""))
        for line in facts.describe():
            print(f"  {line}")
        print(f"Wrote {args.output}")
        print(f"Run it:    cvs k8s-job apply {args.output}  (or kubectl apply -f {args.output})")
        print(f"Delete it: kubectl delete -f {args.output}")
