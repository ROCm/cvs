#!/usr/bin/env python3
'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

cvs generate detected_config_json: read host and hardware facts from a reference node.

The template names every fact and its directive. --template names an existing one (CVS
ships ``detected_config_template.json``), or a path with no file, where a new template
is written: built from the placeholders in every installed config, or with --config_file
from that one config only (cvs/lib/detected_config_template.py). Without --cluster_file
the run stops there; with --local it reads the node it runs on instead of one over SSH, so it
can run as a job step on every node of an allocation. The output,
``detected_config_inputs.json``, is keyed by fact name and is the input that fills the
placeholders of the shipped suite configs.
'''

import argparse
import hashlib
import json
import logging
import os
import socket
import sys
from datetime import datetime, timezone
from importlib import resources

from cvs.cli_plugins.config_files import filter_roots, find_config_roots
from cvs.cli_plugins.generate_plugin import GeneratorPlugin
from cvs.core.orchestrators.factory import OrchestratorConfig, OrchestratorFactory
from cvs.core.scheduler import get_backend, is_managed_compute, scheduler_hosts
from cvs.lib import detected_config_template, host_facts
from cvs.lib.detected_config_template import DETECT, DETECT_AMBIGUOUS, MEASURED_ONLY
from cvs.lib.globals import log, set_log_level

NO_VALUE_MEASURED = '<ambiguous no-value-measured>'
DEFAULT_OUTPUT = 'detected_config_inputs.json'
DEFAULT_TEMPLATE = 'detected_config_template.json'
_REACHABLE_MARK = 'CVS_DETECT_REACHABLE'


class DetectionError(Exception):
    """A problem with the inputs or the reference node that stops detection."""


def default_template_path():
    return str(resources.files('cvs.input.generate').joinpath(DEFAULT_TEMPLATE))


def read_json_object(path, what):
    """Return ``(object, raw_bytes)`` for a JSON file whose root must be an object."""
    try:
        with open(path, 'rb') as f:
            raw = f.read()
    except FileNotFoundError as exc:
        raise DetectionError(f'{what} not found: {path}') from exc
    except OSError as exc:
        raise DetectionError(f'{what} cannot be read: {path}: {exc.strerror}') from exc
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise DetectionError(f'{what} is not valid JSON: {path}: {exc}') from exc
    if not isinstance(data, dict):
        raise DetectionError(f'{what} must hold a JSON object: {path}')
    return data, raw


def check_output_path(output, *others):
    """Refuse an output path that is also the cluster file or the template."""
    target = os.path.realpath(output)
    for path in others:
        if not path:
            continue
        same = os.path.realpath(path) == target
        if not same and os.path.exists(output) and os.path.exists(path):
            same = os.path.samefile(output, path)
        if same:
            raise DetectionError(f'-o {output} would overwrite {path}')


def node_address(cluster, node):
    """The address other nodes reach ``node`` by: its ``vpc_ip`` when set, else its node_dict key."""
    entry = cluster.get('node_dict', {}).get(node) or {}
    vpc_ip = str(entry.get('vpc_ip') or '').strip() if isinstance(entry, dict) else ''
    return vpc_ip if vpc_ip and vpc_ip.upper() != 'NA' else node


def reference_node(cluster, golden_node=None):
    """Return ``(node, source, verified)`` for the node facts are read from.

    A golden node is one the operator vouches for. Without one the first node in
    node_dict is used, which nothing vouches for, so it is recorded as unverified.
    """
    node_dict = cluster.get('node_dict')
    if not isinstance(node_dict, dict) or not node_dict:
        raise DetectionError('the cluster file has no nodes in node_dict')
    nodes = list(node_dict)
    if golden_node:
        if golden_node not in nodes:
            raise DetectionError(f'--golden_node {golden_node} is not a node in the cluster file')
        return golden_node, 'golden_node', True
    return nodes[0], 'head_node', False


def head_address(cluster):
    """MASTER_ADDR candidates: the address other nodes reach the first node_dict entry by."""
    nodes = list(cluster.get('node_dict') or {})
    return [node_address(cluster, nodes[0])] if nodes else []


def head_host(cluster):
    """master_addr candidates: the first node_dict key, because MORI requires one of the cluster hosts."""
    return list(cluster.get('node_dict') or {})[:1]


# Facts the cluster file answers; they need no node probe.
CLUSTER_FACTS = {'MASTER_ADDR': head_address, 'master_addr': head_host}


def fact_keys():
    """Every key a reader exists for, in the order a built template lists them."""
    return list(host_facts.PROBES) + list(CLUSTER_FACTS)


def built_template(config_file=None):
    """Return ``(template, unclassified)`` built from ``config_file``, or from every installed config (CVS and extensions)."""
    roots = [config_file] if config_file else filter_roots(find_config_roots(), 'config_file')
    try:
        return detected_config_template.build_template(roots, fact_keys())
    except detected_config_template.TemplateError as exc:
        raise DetectionError(str(exc)) from exc


def write_new_template(path, config_file=None):
    """Build a template, write it to ``path``, say what it holds, and return it.

    With ``config_file`` only that config is scanned, so the template holds just the
    facts it needs; otherwise every installed config is. Unclassified placeholders do
    not stop detection: they are listed, and their config fields stay for a human.
    """
    source = config_file or 'the installed configs'
    template, unclassified = built_template(config_file)
    template = {'_built_from': source, **template}
    write_output(path, template, new_file=True)
    entries = list(_walk_template(template))
    ambiguous = sum(1 for *_, value in entries if value == DETECT_AMBIGUOUS)
    measured = sum(1 for p, *_ in entries if p[:1] == [MEASURED_ONLY])
    not_detected = sum(len(keys) for keys in template.get(detected_config_template.NOT_DETECTED, {}).values())
    print(f'Wrote a new template {path}, built from {source}')
    print(
        f'  detect: {len(entries) - ambiguous - measured}  detect-ambiguous: {ambiguous}  '
        f'measured only: {measured}  not detected: {not_detected}'
    )
    if not entries and not unclassified:
        print(f'  {source} holds no placeholder that CVS reads from a node; there is nothing to detect')
    if unclassified:
        print(f'  Unclassified placeholders, listed under {detected_config_template.UNCLASSIFIED} and not detected:')
        for field, configs in unclassified.items():
            print(f'    {field}: {", ".join(configs)}')
    return template


def load_or_create_template(path, config_file=None):
    """The template at ``path``; when there is no file there, a new one is built and written there.

    An existing file is never replaced, because it may hold pinned values, so it is
    followed as is even when ``config_file`` names a config to build from.
    """
    if os.path.lexists(path):
        template, _ = read_json_object(path, 'Template')
        if config_file:
            print(f'Note: {path} exists and is followed as is; --config_file {config_file} is not scanned')
        return template
    return write_new_template(path, config_file)


def ambiguous_marker(candidates):
    """``<ambiguous a|b>``, with a list-valued candidate written as ``x,y``."""
    texts = [','.join(map(str, c)) if isinstance(c, list) else str(c) for c in candidates]
    return f'<ambiguous {"|".join(texts)}>'


def resolve(directive, candidates):
    """Return ``(value, status)`` for a directive and its candidates.

    status is ``detected``, ``ambiguous`` or ``unavailable``; value is None when
    unavailable. A ``<detect>`` key with several readings is ambiguous too, because
    choosing one would hide a difference on the node.
    """
    if len(candidates) == 1:
        return candidates[0], 'detected'
    if candidates:
        return ambiguous_marker(candidates), 'ambiguous'
    if directive == DETECT_AMBIGUOUS:
        return NO_VALUE_MEASURED, 'ambiguous'
    return None, 'unavailable'


class Report:
    """What happened to each template key, for the console summary, ``_unavailable`` and ``_read_errors``."""

    def __init__(self):
        self.detected = []
        self.pinned = []
        self.ambiguous = {}
        self.unavailable = {}
        self.errors = {}


def _walk_template(template, prefix=''):
    """Yield ``(path, name, key, value)`` for every directive or pinned entry.

    ``path`` is the nesting in the output, ``name`` the entry's own name there and
    ``key`` the fact it is read as: ``fw_dict.CP_MEC1`` for a firmware id, the plain
    name inside ``_measured_only``. Other ``_`` keys are comments and are skipped.
    """
    for name, value in template.items():
        if name.startswith('_') and name != MEASURED_ONLY:
            continue
        if isinstance(value, dict):
            nested_prefix = '' if name == MEASURED_ONLY else f'{prefix}{name}.'
            for path, inner_name, key, inner_value in _walk_template(value, nested_prefix):
                yield [name] + path, inner_name, key, inner_value
            continue
        yield [], name, f'{prefix}{name}', value


def _place(output, path, name, value):
    target = output
    for part in path:
        target = target.setdefault(part, {})
    target[name] = value


def build_detected_config(template, lookup):
    """Apply the template's directives, reading candidates with ``lookup(key)``.

    Returns ``(output, report)``. ``lookup`` returns a candidate list and may raise;
    a raising key is resolved as if it had no candidates, with the error kept in
    ``_read_errors``, so one failed probe never stops the others.
    """
    output = {}
    report = Report()
    for path, name, key, directive in _walk_template(template):
        if directive not in (DETECT, DETECT_AMBIGUOUS):
            _place(output, path, name, directive)
            report.pinned.append(key)
            continue
        try:
            candidates = lookup(key)
        except Exception as exc:
            candidates = []
            report.errors[key] = f'{type(exc).__name__}: {exc}'
        value, status = resolve(directive, candidates)
        if status == 'unavailable':
            report.unavailable[key] = report.errors.get(key, 'not measured on the reference node')
            continue
        _place(output, path, name, value)
        if status == 'ambiguous':
            report.ambiguous[key] = value
        else:
            report.detected.append(key)
    if report.unavailable:
        output['_unavailable'] = dict(report.unavailable)
    if report.errors:
        output['_read_errors'] = dict(report.errors)
    return output, report


def provenance(node, source, verified, cluster_bytes):
    return {
        'source_node': node,
        'source': source,
        'verified': verified,
        'cluster_file_sha256': hashlib.sha256(cluster_bytes).hexdigest(),
        'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }


def node_lookup(reader, cluster):
    """A ``lookup`` for build_detected_config that reads one node through ``reader``."""

    def lookup(key):
        if key in CLUSTER_FACTS:
            return CLUSTER_FACTS[key](cluster)
        if not host_facts.has_probe(key):
            raise KeyError(f'no probe reads {key}')
        return host_facts.detect(reader, key)

    return lookup


def orchestrator_config(cluster, node):
    """The orchestrator config for reaching only ``node``; raises when the cluster file cannot reach it.

    Facts are read on the host itself, never inside a container, so a cluster file
    that selects the container orchestrator is still read over plain SSH here.
    """
    overrides = {'orchestrator': 'baremetal', 'container': {}, 'node_dict': {node: cluster['node_dict'][node]}}
    try:
        return OrchestratorConfig.from_configs(cluster, overrides=overrides)
    except ValueError as exc:
        raise DetectionError(f'the cluster file cannot be used to reach {node}: {exc}') from exc


def connect(cluster, node):
    """Return a baremetal orchestrator that reaches only ``node``."""
    return OrchestratorFactory.create_orchestrator(log, orchestrator_config(cluster, node))


def check_reachable(orch, node):
    out = orch.all.exec(f'echo {_REACHABLE_MARK}', timeout=host_facts.READ_TIMEOUT, print_console=False)
    if _REACHABLE_MARK not in str(out.get(node, '')):
        raise DetectionError(f'reference node {node} did not answer over SSH: {str(out.get(node, "")).strip()}')


def detect_from_cluster(cluster, cluster_bytes, template, golden_node=None):
    """Read the reference node and return ``(output, report)``; output starts with ``_provenance``."""
    node, source, verified = reference_node(cluster, golden_node)
    orch = connect(cluster, node)
    try:
        check_reachable(orch, node)
        reader = host_facts.FactReader(orch.all, node, node_address=node_address(cluster, node))
        detected, report = build_detected_config(template, node_lookup(reader, cluster))
    finally:
        orch.close()
    return {'_provenance': provenance(node, source, verified, cluster_bytes), **detected}, report


def local_node():
    """This node's name: the scheduler's name for it in a job step, else the hostname."""
    if is_managed_compute():
        name = get_backend().node_name()
        if name:
            return name
    return socket.gethostname()


def local_address(node):
    """The address ``node``'s name resolves to, which picks its front-end interface."""
    try:
        return socket.gethostbyname(node)
    except OSError:
        return node


def local_provenance(node, hosts):
    """Provenance of a local reading; in a job step it also names the job and hashes its node list."""
    prov = {
        'source_node': node,
        'source': 'local',
        'verified': False,
        'generated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    }
    if is_managed_compute():
        backend = get_backend()
        prov['scheduler'] = backend.name
        prov['job_id'] = backend.job_id()
        prov['node_list_sha256'] = hashlib.sha256('\n'.join(hosts).encode('utf-8')).hexdigest()
    return prov


def detect_local(template):
    """Read the node this process runs on and return ``(node, output, report)``.

    The facts the cluster file answers in SSH mode come from the job's node list in a job step,
    with its first node as the head node, as a managed cvs run orders them.
    """
    node = local_node()
    hosts = scheduler_hosts() if is_managed_compute() else [node]
    reader = host_facts.FactReader(host_facts.LocalHandle(node), node, node_address=local_address(node))
    detected, report = build_detected_config(template, node_lookup(reader, {'node_dict': {host: {} for host in hosts}}))
    return node, {'_provenance': local_provenance(node, hosts), **detected}, report


def write_output(path, output, new_file=False):
    """Write ``output`` as JSON; with ``new_file``, refuse a file that already exists, even one that just appeared."""
    text = json.dumps(output, indent=2) + '\n'
    try:
        with open(path, 'x' if new_file else 'w') as f:
            f.write(text)
    except FileExistsError as exc:
        raise DetectionError(f'{path} already exists; pass it with --template to reuse it') from exc
    except OSError as exc:
        raise DetectionError(f'cannot write {path}: {exc.strerror}') from exc


def print_summary(output_path, output, report):
    prov = output['_provenance']
    local = prov.get('source') == 'local'
    kind = 'this node' if local else 'golden node' if prov['verified'] else 'head node fallback, unverified'
    print(f'Wrote {output_path} from {prov["source_node"]} ({kind})')
    print(
        f'  detected: {len(report.detected)}  ambiguous: {len(report.ambiguous)}  '
        f'not measured: {len(report.unavailable)}  pinned: {len(report.pinned)}'
    )
    if report.ambiguous:
        print('  Ambiguous - answer these in the acceptance manifest overrides:')
        for key, marker in report.ambiguous.items():
            print(f'    {key}: {marker}')
    if report.unavailable:
        print('  Not measured - the matching config placeholders stay for a human:')
        for key, reason in report.unavailable.items():
            print(f'    {key}: {reason}')
    for key, error in report.errors.items():
        if key not in report.unavailable:
            print(f'  Read error for {key}: {error}')
    if not prov['verified'] and not local:
        print('  WARNING: no --golden_node given; every node will be compared with this unvetted node.')


def configure_logging(verbose):
    """Errors only by default; with ``verbose``, every command sent to the node and the SSH diagnostics."""
    if not verbose:
        set_log_level(logging.ERROR)
        return
    # The commands are logged at debug level, and the CLI installs no handler of its
    # own, so Python's fallback handler would show only warnings.
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter('%(levelname)s %(message)s'))
    log.addHandler(handler)
    set_log_level(logging.DEBUG)


class DetectedConfigJsonGenerator(GeneratorPlugin):
    """Generator plugin that writes detected_config_inputs.json from a reference node."""

    def get_name(self):
        return 'detected_config_json'

    def get_cli_status(self):
        return 'beta'

    def get_description(self):
        return 'Detect host and hardware facts from a reference node into detected_config_inputs.json'

    def get_parser(self):
        parser = argparse.ArgumentParser(description=self.get_description())
        parser.add_argument(
            '--cluster_file',
            help='Cluster file naming the nodes and SSH credentials; without it, only a new template is written',
        )
        parser.add_argument(
            '--golden_node',
            help='Node to read facts from, vetted as correct (default: the first node in node_dict, recorded unverified)',
        )
        parser.add_argument(
            '--template',
            required=True,
            nargs='?',
            const=DEFAULT_TEMPLATE,
            metavar='PATH',
            help='Detection template. An existing file is followed (CVS ships one at '
            f'{default_template_path()}); at a path with no file, a new template built from the placeholders '
            f'in the installed configs is written and followed. PATH defaults to ./{DEFAULT_TEMPLATE}',
        )
        parser.add_argument(
            '--config_file',
            metavar='PATH',
            help='Build a new template from this one config file instead of every installed config, '
            'so it holds only the facts that config needs. Used only when --template names a path with no file',
        )
        parser.add_argument('-o', '--output', default=DEFAULT_OUTPUT, help=f'Output file (default: ./{DEFAULT_OUTPUT})')
        parser.add_argument(
            '--local',
            action='store_true',
            help='Read the facts on the node this runs on, not over SSH: for a job step with one task per node. '
            'Needs an existing --template; takes no --cluster_file or --golden_node',
        )
        parser.add_argument(
            '--output_dir',
            metavar='DIR',
            help='With --local, write DIR/<node>.json instead of -o, so every node of a job step writes its own file',
        )
        parser.add_argument('--verbose', '-v', action='store_true', help='Show SSH and command logging')
        return parser

    def generate(self, args):
        configure_logging(args.verbose)
        if args.local or args.output_dir:
            self.generate_local(args)
            return
        try:
            if args.config_file:
                read_json_object(args.config_file, 'Config file')
            if not args.cluster_file:
                self.write_template_only(args)
                return
            check_output_path(args.output, args.cluster_file, args.template, args.config_file)
            cluster, cluster_bytes = read_json_object(args.cluster_file, 'Cluster file')
            node, _, _ = reference_node(cluster, args.golden_node)
            orchestrator_config(cluster, node)
            template = load_or_create_template(args.template, args.config_file)
            output, report = detect_from_cluster(cluster, cluster_bytes, template, args.golden_node)
            write_output(args.output, output)
        except DetectionError as exc:
            print(f'ERROR: {exc}', file=sys.stderr)
            sys.exit(1)
        print_summary(args.output, output, report)

    @staticmethod
    def generate_local(args):
        try:
            if not args.local:
                raise DetectionError('--output_dir needs --local')
            for flag, value in (('--cluster_file', args.cluster_file), ('--golden_node', args.golden_node)):
                if value:
                    raise DetectionError(f'{flag} does not go with --local, which reads the node it runs on')
            if args.config_file or not os.path.isfile(args.template):
                raise DetectionError(
                    '--local needs --template to name an existing template, because every node of a step reads it; '
                    'write one first with --template alone'
                )
            template, _ = read_json_object(args.template, 'Template')
            node, output, report = detect_local(template)
            path = args.output
            if args.output_dir:
                os.makedirs(args.output_dir, exist_ok=True)
                path = os.path.join(args.output_dir, f'{node}.json')
            check_output_path(path, args.template)
            write_output(path, output)
        except DetectionError as exc:
            print(f'ERROR: {exc}', file=sys.stderr)
            sys.exit(1)
        print_summary(path, output, report)

    @staticmethod
    def write_template_only(args):
        if args.golden_node:
            raise DetectionError('--golden_node needs --cluster_file, which says how to reach the node')
        if os.path.lexists(args.template):
            raise DetectionError(
                f'{args.template} already exists; pass --cluster_file to detect with it, '
                'or give --template a new path to write a new template'
            )
        write_new_template(args.template, args.config_file)


def main():
    generator = DetectedConfigJsonGenerator()
    generator.generate(generator.get_parser().parse_args())


if __name__ == '__main__':
    main()
