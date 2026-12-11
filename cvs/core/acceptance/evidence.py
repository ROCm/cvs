'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

The evidence section of the summary: what ran, on what, and how it compares with the BKC.

Without the CVS version, the inputs' hashes and the reference node's software, a summary
cannot be tied to the hardware and software it came from, or checked by someone who was not
there. Per-node inventory and measured values are not collected yet; their keys are present
and empty so the summary's shape stays the same when they are.
'''

import getpass
import hashlib
import os
import socket
import subprocess  # nosec B404 - runs git with an argument list to describe the CVS checkout
import sys

import cvs
from cvs.core.acceptance.manifest import is_pending
from cvs.lib.support_matrix.support_matrix_lib import parse_version
from cvs.main import get_version

GIT_TIMEOUT_SECONDS = 10
REFERENCE_FACTS = ('os_version', 'kernel_version', 'rocm_version', 'bios_version', 'gpu_name', 'gpu_count')
BKC_MATCH, BKC_MISMATCH, BKC_PENDING, BKC_NOT_EVALUATED = 'match', 'mismatch', 'bkc_pending', 'not_evaluated'
# The fact a BKC field is compared with on the reference node.
BKC_FACTS = {'rocm_version': 'rocm_version', 'rocm_min_version': 'rocm_version', 'sbios': 'bios_version'}


def sha256_file(path):
    try:
        with open(path, 'rb') as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError:
        return None


def _git(folder, *args):
    try:
        done = subprocess.run(  # nosec B603 B607 - git from PATH, fixed argument list, no shell
            ['git', '-C', folder, *args], capture_output=True, text=True, timeout=GIT_TIMEOUT_SECONDS, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def cvs_source():
    """The git state of the CVS checkout this runs from, or None for an installed package."""
    folder = os.path.dirname(os.path.dirname(os.path.abspath(cvs.__file__)))
    if not os.path.exists(os.path.join(folder, '.git')):
        return None
    sha = _git(folder, 'rev-parse', 'HEAD')
    if not sha:
        return None
    status = _git(folder, 'status', '--porcelain', '--untracked-files=no')
    return {
        'git_sha': sha,
        'commit_date': _git(folder, 'log', '-1', '--format=%cI'),
        'branch': _git(folder, 'rev-parse', '--abbrev-ref', 'HEAD'),
        'local_changes': bool(status) if status is not None else None,
    }


def _user():
    """The login name, or the numeric user id where the account has no password entry."""
    try:
        return getpass.getuser()
    except (OSError, KeyError):
        return str(os.getuid())


def describe_cluster(cluster_file, cluster, target=None):
    """How the nodes were reached: over SSH from a cluster file, or as steps of a Slurm job."""
    node_dict = cluster.get('node_dict') if isinstance(cluster.get('node_dict'), dict) else {}
    file_sha256 = sha256_file(cluster_file) if cluster_file else None
    if not target:
        return {'scheduler': 'ssh', 'file_sha256': file_sha256, 'nodes': list(node_dict)}
    return {
        'scheduler': target.scheduler,
        'job_id': target.job_id,
        'nodes': list(target.nodes),
        'gpus_per_node': target.job.gpus_per_node,
        'node_list_sha256': target.job.node_list_sha256(),
        'file_sha256': file_sha256,
    }


def describe_environment(manifest, cluster_file, cluster, facts, started_at, finished_at, duration_s, target=None):
    """Who ran what, where and when, and the hashes of every input."""
    source = cvs_source()
    return {
        'cvs_version': get_version().splitlines(),
        'cvs_source': source,
        'install': 'source checkout' if source else 'installed package',
        'runner_host': socket.gethostname(),
        'user': _user(),
        'command': ' '.join(sys.argv),
        'started_at': started_at,
        'finished_at': finished_at,
        'duration_s': duration_s,
        'cluster': describe_cluster(cluster_file, cluster, target),
        'manifest_sha256': manifest.sha256,
        'facts_sha256': sha256_file(facts.path),
        'reference_node': {key: facts.data.get(key) for key in REFERENCE_FACTS},
    }


def _compare(field, expected, measured):
    if measured is None:
        return BKC_NOT_EVALUATED
    if field == 'rocm_min_version':
        measured_version, minimum = parse_version(measured), parse_version(expected)
        if measured_version is None or minimum is None:
            return BKC_NOT_EVALUATED
        return BKC_MATCH if measured_version >= minimum else BKC_MISMATCH
    return BKC_MATCH if str(measured).strip() == str(expected).strip() else BKC_MISMATCH


def bkc_comparison(bkc, facts_data):
    """Each BKC value against the reference node's reading: match, mismatch, bkc_pending or not_evaluated.

    Only the reference node is read here; the host_configs_cvs tests compare every node with
    the BKC values written into their config.
    """
    rows = []
    for field, expected in bkc.items():
        if is_pending(expected):
            rows.append({'field': field, 'bkc': expected, 'measured': None, 'result': BKC_PENDING})
        elif field == 'gpu_firmware' and isinstance(expected, dict):
            readings = facts_data.get('fw_dict') if isinstance(facts_data.get('fw_dict'), dict) else {}
            for fw_id, version in expected.items():
                measured = readings.get(fw_id)
                rows.append(
                    {
                        'field': f'gpu_firmware.{fw_id}',
                        'bkc': version,
                        'measured': measured,
                        'result': _compare(field, version, measured),
                    }
                )
        elif field in BKC_FACTS:
            measured = facts_data.get(BKC_FACTS[field])
            rows.append(
                {'field': field, 'bkc': expected, 'measured': measured, 'result': _compare(field, expected, measured)}
            )
        else:
            rows.append({'field': field, 'bkc': expected, 'measured': None, 'result': BKC_NOT_EVALUATED})
    return rows


def collect_evidence(manifest, cluster_file, cluster, facts, started_at, finished_at, duration_s, target=None):
    return {
        'test_environment': describe_environment(
            manifest, cluster_file, cluster, facts, started_at, finished_at, duration_s, target
        ),
        'node_inventory': [],
        'bkc_comparison': bkc_comparison(manifest.bkc, facts.data),
        'measurements': [],
    }
