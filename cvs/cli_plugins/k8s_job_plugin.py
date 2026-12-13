import json
import sys
from importlib import metadata

from .base import SubcommandPlugin
from .list_plugin import ListPlugin
from cvs.core.feature.status import enabled_switches
from cvs.k8s import spec as k8s_spec
from cvs.k8s import suites
from cvs.k8s.discovery import DiscoveryError, check_run, discover
from cvs.k8s.facts import NIC_RESOURCE, QUEUE, TOLERATIONS, ClusterFacts
from cvs.k8s.apply import ApplyError, apply_run
from cvs.k8s.collect import collect_results
from cvs.k8s.kubectl import Kubectl, KubectlError
from cvs.k8s.manifest import ManifestError, build_manifest, dump_manifest
from cvs.k8s.naming import RunNames
from cvs.lib.utils_lib import _resolve_placeholders_in_dict

_ERRORS = (k8s_spec.SpecError, suites.UnsupportedSuite, ManifestError, DiscoveryError, ApplyError, KubectlError)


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


def _suite(name):
    """The Suite for ``name``, refused unless its kubernetes status allows it under the current switches."""
    suite_metadata = ListPlugin().load_suite_metadata()
    suite = suites.lookup(suite_metadata, name)
    if not suite_metadata.allowed(name, scheduler="kubernetes"):
        hidden = suite_metadata.visible_suites(scheduler="kubernetes")[1]
        hint = f"set {' '.join(f'{s}=1' for s in hidden[name])}" if name in hidden else "it does not run there"
        raise suites.UnsupportedSuite(f"suite {name!r} is not enabled on kubernetes; {hint}")
    return suite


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
            help=f"Host paths the pods mount read-only: some of {','.join(k8s_spec.HOST_PATHS)} (default all), or none",
        )
        gen.add_argument("--nic-resource", help="NIC device plugin resource, such as rdma/rdma_ionic or amd.com/nic")
        gen.add_argument(
            "--nic-count", type=int, default=1, help="Units of --nic-resource per pod (default 1, for a shared plugin)"
        )
        gen.add_argument("--queue", help="Kueue LocalQueue for the Job")
        gen.add_argument("--kubeconfig", help="kubeconfig for the cluster reads (default: $KUBECONFIG, ~/.kube/config)")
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
        gen.add_argument("-o", "--output", required=True, help="Manifest file to write")
        apply = commands.add_parser("apply", help="Submit and follow a run; exit with pytest's exit code")
        apply.add_argument("manifest", help="Manifest written by cvs k8s-job generate")
        apply.add_argument("--kubeconfig", help="kubeconfig to use (default: $KUBECONFIG, ~/.kube/config)")
        apply.add_argument("--keep", action="store_true", help="Leave the run's objects in place when it ends")
        collect = commands.add_parser("collect-results", help="Copy a run's results from the shared workspace here")
        collect.add_argument("manifest", help="Manifest written by cvs k8s-job generate")
        collect.add_argument("--kubeconfig", help="kubeconfig to use (default: $KUBECONFIG, ~/.kube/config)")
        collect.add_argument("-d", "--directory", help="New directory for the results (default ./<run-id>)")
        parser.set_defaults(_plugin=self)
        return parser

    def get_epilog(self):
        return """
Kubernetes Commands:
  cvs k8s-job generate rvs_cvs --config_file rvs.json --nodes 2 --namespace cvs \\
      --workspace pvc=cvs-shared --image <registry>/cvs:<version> -o cvs-rvs.yaml
  cvs k8s-job apply cvs-rvs.yaml
  cvs k8s-job collect-results cvs-rvs.yaml -d rvs-results"""

    def run(self, args):
        if args.extra_pytest_args:
            _fail(f"unrecognized arguments: {' '.join(args.extra_pytest_args)}")
        try:
            if args.k8s_command == "apply":
                sys.exit(apply_run(Kubectl(args.kubeconfig), args.manifest, keep=args.keep))
            if args.k8s_command == "collect-results":
                sys.exit(collect_results(Kubectl(args.kubeconfig), args.manifest, args.directory))
            self.generate(args)
        except _ERRORS as exc:
            _fail(str(exc))

    def generate(self, args):
        run_spec = k8s_spec.RunSpec(
            suite=_suite(args.suite),
            config=_load_config(args.config_file),
            nodes=args.nodes,
            nodelist=args.nodelist,
            host_paths=args.host_paths,
            nic_count=args.nic_count,
            image=args.image,
            namespace=args.namespace,
            workspace=args.workspace,
            data=args.data,
            node_selector=k8s_spec.parse_node_selector(args.node_selector),
            tolerations=[k8s_spec.parse_toleration(t) for t in args.toleration],
            image_pull_secret=args.image_pull_secret,
            ttl=args.ttl,
            agent_port=args.agent_port,
            node_wait=args.node_wait,
            switches=sorted(enabled_switches()),
        )
        # After the shared_fs rewrite: generate fills in a shared_fs left as <changeme>.
        _resolve_placeholders_in_dict(run_spec.config, {}, context_name=f"config file {args.config_file}")
        cli_version = _cli_version()
        names = RunNames(run_spec.suite.name, run_spec.nodes)
        facts = ClusterFacts()
        if args.nic_resource:
            facts.set(NIC_RESOURCE, args.nic_resource, "--nic-resource")
        if args.queue:
            facts.set(QUEUE, args.queue, "--queue")
        if args.toleration:
            facts.set(TOLERATIONS, ", ".join(args.toleration), "--toleration")
        kubectl = Kubectl(args.kubeconfig)
        for warning in discover(kubectl, run_spec, facts):
            print(f"Warning: {warning}", file=sys.stderr)
        objects = build_manifest(run_spec, facts, names, cli_version)
        check_run(kubectl, run_spec, objects)
        tag = k8s_spec.image_tag(run_spec.image)
        if tag and tag != cli_version:
            print(f"Warning: image tag {tag} differs from this CVS CLI ({cli_version})", file=sys.stderr)
        with open(args.output, "w") as handle:
            handle.write(dump_manifest(objects))
        print(f"Run ID: {names.run_id}")
        print(f"Job: {names.job}")
        for line in facts.describe():
            print(f"  {line}")
        print(f"Wrote {args.output}")
        print(f"Run it:    cvs k8s-job apply {args.output}")
        print(f"Delete it: kubectl delete -f {args.output}")
