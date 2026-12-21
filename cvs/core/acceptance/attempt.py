'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

The workspace and the attempt folder of one cvs accept run.

The workspace holds everything for one site and is reused across attempts. Each attempt
gets a new ``accept-<timestamp>/`` folder in it, so an earlier attempt is never
overwritten and its results never reach a later attempt's report.
'''

import os
from datetime import datetime

DEFAULT_WORKSPACE = 'cvs_accept_workspace'
ATTEMPT_PREFIX = 'accept-'
DRY_RUN_SUFFIX = '-dry_run'
RERUNS_DIR = 'reruns'
RERUN_PREFIX = 'rerun-'
MANIFEST_COPY = 'acceptance_manifest.json'
SUMMARY_NAME = 'acceptance_compliance_summary.json'


def umask():
    """The process umask; os.umask can only read it by setting it."""
    mask = os.umask(0)
    os.umask(mask)
    return mask


class Attempt:
    """The folders and files of one attempt, all under ``root`` (and ``path`` for this pass)."""

    def __init__(self, workspace, path, dry_run=False, root=None, rerun_id=None):
        self.workspace = workspace
        self.path = path
        self.root = root or path
        self.rerun_id = rerun_id
        self.dry_run = dry_run
        self.config_gen_dir = None

    @classmethod
    def create(cls, workspace, dry_run=False, now=None):
        """Create the workspace if needed and a new attempt folder in it.

        The folder is created exclusively, so two attempts started in the same second get
        ``-2``, ``-3`` and never share one.
        """
        workspace = os.path.abspath(workspace)
        os.makedirs(workspace, exist_ok=True)
        stamp = (now or datetime.now()).strftime('%Y%m%d-%H%M%S')
        suffix = DRY_RUN_SUFFIX if dry_run else ''
        for count in range(1, 1000):
            name = f'{ATTEMPT_PREFIX}{stamp}{suffix}' + (f'-{count}' if count > 1 else '')
            path = os.path.join(workspace, name)
            try:
                os.mkdir(path)
            except FileExistsError:
                continue
            return cls(workspace, path, dry_run)
        raise RuntimeError(f'no free attempt folder name for {stamp} in {workspace}')

    @classmethod
    def for_rerun(cls, attempt_dir, dry_run=False):
        """Create a new ``reruns/rerun-NN`` pass folder inside an existing attempt folder."""
        root = os.path.abspath(attempt_dir)
        workspace = os.path.dirname(root)
        reruns_root = os.path.join(root, RERUNS_DIR)
        os.makedirs(reruns_root, exist_ok=True)
        suffix = DRY_RUN_SUFFIX if dry_run else ''
        for count in range(1, 1000):
            rerun_id = f'{RERUN_PREFIX}{count:02d}{suffix}'
            path = os.path.join(reruns_root, rerun_id)
            try:
                os.mkdir(path)
            except FileExistsError:
                continue
            return cls(workspace, path, dry_run=dry_run, root=root, rerun_id=rerun_id)
        raise RuntimeError(f'no free rerun folder name in {reruns_root}')

    def use_config_gen_dir(self, relative):
        self.config_gen_dir = os.path.join(self.path, relative)
        return self.config_gen_dir

    def junit_path(self, name):
        return os.path.join(self.path, 'junit', f'{name}.xml')

    def suite_workspace(self, name):
        return os.path.join(self.path, 'suites', name)

    def collect_workspace(self, name):
        return os.path.join(self.path, 'collect', name)

    @property
    def summary_path(self):
        return os.path.join(self.root, SUMMARY_NAME)

    def relative(self, path):
        """``path`` relative to the attempt root folder, the form every path in the summary takes."""
        return os.path.relpath(path, self.root)

    def save_manifest(self, manifest):
        """Write the exact bytes the manifest was validated from, read-only, and return the path.

        The copy is the record of what ran: the summary's hash is of these bytes, and a later
        edit to the operator's manifest does not change it. Who may read it follows the umask,
        like every other file of the attempt.
        """
        path = os.path.join(self.path, MANIFEST_COPY)
        with open(path, 'wb') as handle:
            handle.write(manifest.raw)
        os.chmod(path, 0o444 & ~umask())
        return path
