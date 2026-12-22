'''
Copyright 2026 Advanced Micro Devices, Inc.
All rights reserved. This notice is intended as a precaution against inadvertent publication and does not imply publication or any waiver of confidentiality.
The year included in the foregoing notice is the year of creation of the work.
All code contained here is Property of Advanced Micro Devices, Inc.

Build the consolidated report of an attempt with cvs consolidate-report.

The attempt folder holds only that attempt's suite runs, so pointing --log-dir at it reports
exactly what ran, never an earlier attempt. The report is built after the summary is written:
the summary is the record, and a report that cannot be built does not change any result.
'''

import os
from pathlib import Path

from cvs.core.acceptance.launcher import capture_cvs, run_cvs
from cvs.lib.report.consolidate.discovery import discover
from cvs.lib.report.consolidate.warning_log import WarningLog

REPORT_DIR = 'report'


def report_available():
    """True when this CVS has the cvs consolidate-report command; a probe that cannot start counts as no."""
    try:
        code, _ = capture_cvs('consolidate-report', '--help')
    except OSError:
        return False
    return code == 0


def runs_without_deck(attempt, execution):
    """The suite runs that started but left no Run Deck, which the consolidated report cannot show.

    A suite that fails before it writes its Run Deck is missing from the report, whose overview
    then reads as if everything shown passed; the summary still holds its results.
    """
    decks, _ = discover([Path(attempt.path)], WarningLog())
    sources = [Path(deck.source).resolve() for deck in decks]
    missing = []
    for record in execution.records:
        if record.run.installer or not record.started or not record.run_dir:
            continue
        run_dir = Path(record.run_dir).resolve()
        if not any(run_dir == source.parent or run_dir in source.parents for source in sources):
            missing.append(record.run.name)
    return missing


def build_report(attempt, log_dirs=None):
    """Run cvs consolidate-report on ``log_dirs`` (or ``attempt.path``) into ``report/``; return folder and exit code.

    The report opens with the attempt's acceptance summary, which is written before this runs.
    """
    folder = os.path.join(getattr(attempt, 'root', attempt.path), REPORT_DIR)
    os.makedirs(folder, exist_ok=True)
    source = ','.join(log_dirs) if log_dirs else attempt.path
    print(f'Building the consolidated report in {folder}', flush=True)
    return folder, run_cvs(
        'consolidate-report',
        '--log-dir',
        source,
        '--output',
        folder,
        '--acceptance_summary',
        attempt.summary_path,
    )
