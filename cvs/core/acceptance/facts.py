'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Step 2: the cluster facts every generated config is filled from.

The facts file describes the cluster, not one attempt, so it lives at the top of the
workspace and is shared by every attempt. It is detected when missing (or with
--redetect) and otherwise reused, but only when it was read for this cluster file: facts
from another cluster would fill every config with the wrong values. Each attempt keeps a
copy of the facts it ran with.

With a Slurm job the facts are read as a step on every node (detected_config_json --local), and
the golden node's file is used; the others stay in the attempt's facts folder. A saved file is then
reused only when it was read on the same nodes, which a hash of the job's node list shows.
'''

import hashlib
import json
import os
from datetime import datetime, timezone

from cvs.core.acceptance.launcher import generator_environment, run_cvs

FACTS_NAME = 'detected_config_inputs.json'
TEMPLATE_NAME = 'detected_config_template.json'
FACTS_DIR = 'facts'
GENERATED_AT_FORMAT = '%Y-%m-%dT%H:%M:%SZ'
PROVENANCE_KEYS = (
    'source_node',
    'source',
    'verified',
    'cluster_file_sha256',
    'scheduler',
    'job_id',
    'node_list_sha256',
    'generated_at',
)


class FactsError(Exception):
    """The facts cannot be detected or reused; nothing has run."""


class Facts:
    """The facts file an attempt uses and its provenance for the summary."""

    def __init__(self, path, data, provenance):
        self.path = path
        self.data = data
        self.provenance = provenance


def describe_age(seconds):
    if seconds < 3600:
        return f'{max(int(seconds // 60), 0)} min'
    if seconds < 2 * 86400:
        return f'{int(seconds // 3600)} h'
    return f'{int(seconds // 86400)} days'


def _read_facts(path):
    """``(raw bytes, data)``: one read, so the bytes checked are the bytes the attempt keeps."""
    try:
        with open(path, 'rb') as handle:
            raw = handle.read()
        data = json.loads(raw.decode('utf-8'))
    except OSError as exc:
        raise FactsError(f'cannot read {path}: {exc.strerror}') from exc
    except ValueError as exc:
        raise FactsError(f'{path} is not valid JSON: {exc}') from exc
    if not isinstance(data, dict):
        raise FactsError(f'{path} does not hold a JSON object')
    return raw, data


def _set_aside(path):
    """Rename the old facts file with its time, so --redetect never destroys a reading."""
    stamp = datetime.fromtimestamp(os.path.getmtime(path)).strftime('%Y%m%d-%H%M%S')
    stem, ext = os.path.splitext(path)
    target = f'{stem}.{stamp}{ext}'
    count = 2
    while os.path.exists(target):
        target = f'{stem}.{stamp}-{count}{ext}'
        count += 1
    os.rename(path, target)
    return target


def _check_provenance(path, data, identity, golden_node, now):
    """The provenance of a reused file; raise FactsError when it was read for another cluster or node.

    ``identity`` is ``(key, value)``: the cluster file's hash over SSH, the job's node-list hash in a job.
    """
    prov = data.get('_provenance')
    key, value = identity
    if not isinstance(prov, dict) and key == 'node_list_sha256':
        raise FactsError(
            f'{path} has no _provenance, so it cannot show it was read on the nodes of this job. '
            'Pass --redetect to read the facts on them (the old file is kept)'
        )
    if not isinstance(prov, dict) and golden_node:
        raise FactsError(
            f'{path} has no _provenance, so it cannot show it was read from --golden_node {golden_node}. '
            'Pass --redetect to detect the facts from that node (the old file is kept)'
        )
    if not isinstance(prov, dict):
        print(
            f'WARNING: {path} has no _provenance (written by hand?); it is reused as it is and recorded as unverified',
            flush=True,
        )
        return {'source_node': None, 'source': 'unknown', 'verified': False, 'cluster_file_sha256': None}
    problems = []
    if prov.get(key) != value:
        problems.append(
            'it was detected with a different cluster file'
            if key == 'cluster_file_sha256'
            else 'it was read on other nodes than this job\'s'
        )
    if golden_node and prov.get('source_node') != golden_node:
        problems.append(f'it was read from {prov.get("source_node")}, not from --golden_node {golden_node}')
    if problems:
        raise FactsError(
            f'{path} does not match this run: {"; ".join(problems)}. Pass --redetect to detect the facts again '
            '(the old file is kept), or run with the cluster file or nodes it was detected with'
        )
    generated = prov.get('generated_at')
    try:
        when = datetime.strptime(generated, GENERATED_AT_FORMAT).replace(tzinfo=timezone.utc)
        age = f', detected {describe_age((now - when).total_seconds())} ago'
    except (TypeError, ValueError):
        age = ''
    print(f'Reusing {path} (read from {prov.get("source_node")}{age})', flush=True)
    if not prov.get('verified'):
        print('WARNING: those facts come from a node nobody vouched for (no --golden_node when detected)', flush=True)
    return {key: prov.get(key) for key in PROVENANCE_KEYS}


def _same_host(stem, node):
    """True when ``stem`` names ``node``, or one is the other's short form (``g38`` and ``g38.example``)."""
    return stem == node or stem.startswith(node + '.') or node.startswith(stem + '.')


def _node_facts_file(folder, node):
    """The facts file the detection step wrote for ``node``.

    A node names its file as the scheduler names it, else by its hostname, which can be the long
    form of the name the job lists (or the other way round); exactly one such file is that node's.
    Two different long names are never taken for one another.
    """
    path = os.path.join(folder, f'{node}.json')
    if os.path.isfile(path):
        return path
    written = sorted(os.listdir(folder)) if os.path.isdir(folder) else []
    same = [name for name in written if name.endswith('.json') and _same_host(name[: -len('.json')], node)]
    if len(same) == 1:
        return os.path.join(folder, same[0])
    raise FactsError(f'the detection step wrote no facts for {node}; it wrote: {", ".join(written) or "nothing"}')


def _detect_in_job(attempt, target, golden_node, workspace_file):
    """Read the facts on every node of the job as one step and save the golden node's file as ``workspace_file``."""
    template = os.path.join(attempt.workspace, TEMPLATE_NAME)
    if not os.path.exists(template):
        print('Writing the detection template on this host: cvs generate detected_config_json --template ' + template)
        code = run_cvs('generate', 'detected_config_json', '--template', template, env=generator_environment())
        if code != 0:
            raise FactsError(f'writing the detection template failed (exit {code}); see its output above')
    folder = os.path.join(attempt.path, FACTS_DIR)
    command = ['generate', 'detected_config_json', '--local', '--template', template, '--output_dir', folder]
    print(f'Detecting the cluster facts on every node of job {target.job_id}: cvs ' + ' '.join(command), flush=True)
    code = run_cvs(
        *command,
        env=target.step_environment(generator_environment()),
        prefix=target.step_prefix('facts'),
        on_interrupt=lambda: target.cancel('facts'),
    )
    if code != 0:
        raise FactsError(f'fact detection failed (exit {code}); see its output above')
    node = golden_node or target.nodes[0]
    path = _node_facts_file(folder, node)
    _, data = _read_facts(path)
    prov = data.get('_provenance') if isinstance(data.get('_provenance'), dict) else {}
    expected = {
        'scheduler': target.scheduler,
        'job_id': target.job_id,
        'node_list_sha256': target.job.node_list_sha256(),
    }
    wrong = {key: prov.get(key) for key, value in expected.items() if prov.get(key) != value}
    if wrong:
        raise FactsError(
            f'the facts step did not run in {target.scheduler} job {target.job_id} on the nodes checked '
            f'(it recorded {wrong}); the job may have changed'
        )
    if prov.get('source_node') != node:
        prov['source_host'] = prov.get('source_node')
    prov.update(source_node=node, source='golden_node' if golden_node else 'head_node', verified=bool(golden_node))
    data['_provenance'] = prov
    with open(workspace_file, 'w', encoding='utf-8') as handle:
        json.dump(data, handle, indent=2)
        handle.write('\n')


def prepare_facts(attempt, cluster_file, golden_node=None, redetect=False, now=None, target=None):
    """Detect or reuse the workspace's facts file, copy it into the attempt and return Facts.

    With ``target`` (a Slurm job) the facts are read as a step of the job instead of over SSH.
    """
    now = now or datetime.now(timezone.utc)
    workspace_file = os.path.join(attempt.workspace, FACTS_NAME)
    if target:
        identity = ('node_list_sha256', target.job.node_list_sha256())
    else:
        with open(cluster_file, 'rb') as handle:
            identity = ('cluster_file_sha256', hashlib.sha256(handle.read()).hexdigest())

    if redetect and os.path.exists(workspace_file):
        print(f'--redetect: kept the old facts file as {_set_aside(workspace_file)}', flush=True)
    reused = os.path.exists(workspace_file)
    if not reused and target:
        _detect_in_job(attempt, target, golden_node, workspace_file)
    elif not reused:
        command = ['generate', 'detected_config_json']
        command += ['--template', os.path.join(attempt.workspace, TEMPLATE_NAME), '--cluster_file', cluster_file]
        if golden_node:
            command += ['--golden_node', golden_node]
        command += ['-o', workspace_file]
        print('Detecting the cluster facts: cvs ' + ' '.join(command), flush=True)
        code = run_cvs(*command, env=generator_environment())
        if code != 0:
            raise FactsError(f'fact detection failed (exit {code}); see its output above')

    raw, data = _read_facts(workspace_file)
    if reused:
        provenance = _check_provenance(workspace_file, data, identity, golden_node, now)
    else:
        prov = data.get('_provenance') if isinstance(data.get('_provenance'), dict) else {}
        provenance = {key: prov.get(key) for key in PROVENANCE_KEYS}
    provenance['reused'] = reused
    provenance['file'] = workspace_file

    os.makedirs(attempt.config_gen_dir, exist_ok=True)
    copy = os.path.join(attempt.config_gen_dir, FACTS_NAME)
    with open(copy, 'wb') as handle:
        handle.write(raw)
    return Facts(copy, data, provenance)
