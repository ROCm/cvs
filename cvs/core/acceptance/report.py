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

from cvs.core.acceptance.launcher import capture_cvs, run_cvs

REPORT_DIR = 'report'


def report_available():
    """True when this CVS has the cvs consolidate-report command; a probe that cannot start counts as no."""
    try:
        code, _ = capture_cvs('consolidate-report', '--help')
    except OSError:
        return False
    return code == 0


def build_report(attempt):
    """Run cvs consolidate-report on the attempt folder into ``report/``; return its folder and exit code."""
    folder = os.path.join(attempt.path, REPORT_DIR)
    os.makedirs(folder, exist_ok=True)
    print(f'Building the consolidated report in {folder}', flush=True)
    return folder, run_cvs('consolidate-report', '--log-dir', attempt.path, '--output', folder)
