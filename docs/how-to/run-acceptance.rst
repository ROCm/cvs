.. meta::
  :description: Run an AMD acceptance guide requirement by requirement with cvs accept and an acceptance manifest.
  :keywords: CVS, ROCm, cvs accept, acceptance manifest, acceptance guide, MI325X, compliance summary, AMD Instinct

*******************************
Run an acceptance guide
*******************************

.. note::

  ``cvs accept`` is a preview feature. The acceptance manifests, the results and the summary format may change in a later CVS release.

``cvs accept`` runs an acceptance guide requirement by requirement. An **acceptance manifest** lists every requirement of the guide, whether it is enabled, and the CVS suite and tests that verify it. ``cvs accept`` derives the suites to run from the enabled requirements, fills every suite config from your cluster's facts and your answers, runs each suite once, and judges each requirement from the results of its own tests.

CVS ships one manifest per guide. This release ships the AMD Instinct Customer Acceptance Guide, MI325X page.

Before you begin
================

- A cluster file for the nodes. See :doc:`/how-to/configure/cluster-config`.
- Passwordless SSH from the machine running ``cvs`` to the nodes.
- A node you trust to be configured correctly, passed as ``--golden_node``. Its readings fill the configs, and every node is compared with them.

Copy the manifest
=================

List the shipped manifests and copy the one for your guide into your workspace folder:

.. code:: bash

  cvs config list acceptance_manifest
  mkdir -p ./cvs_accept_workspace
  cvs config copy cluster_file/cluster.json --output ./cvs_accept_workspace/cluster.json
  cvs config copy acceptance_manifest/mi325x_acceptance_manifest_v1.json \
    --output ./cvs_accept_workspace/mi325x_acceptance_manifest.json

Edit the copy, not the shipped file, and leave ``guide.guide_version`` as it is: ``cvs accept`` uses it to find the shipped manifest your copy belongs to.

In the copy:

- ``acceptance_check_list`` lists every requirement in run order. Set ``enabled`` to ``false`` to leave one out, and say why in ``_reason``. A requirement CVS has no test for yet ships disabled, with its reason.
- ``suite_inputs.<suite>.config_overrides`` answers fields of that suite's config, with the same keys as ``cvs generate suite_config_json --override_config``. Suites that share a config share one generated file, so they must not set the same field to different values.
- ``global_config_overrides`` holds values that are the same for every suite, such as a shared folder. An entry fills a field only where the config ships a placeholder, and each entry can also be used as ``{name}`` inside any override value.
- ``bkc`` holds the guide's best known configuration. A value shown as ``<amd-pending: ...>`` is not supplied yet; until it is, nodes are compared with your golden node, and you answer the field yourself.

Detect the cluster facts
========================

``cvs accept`` reads the facts it needs from the golden node the first time it runs in a workspace, and writes them to ``<workspace>/detected_config_inputs.json``. To review them first, detect them into that file yourself (see :doc:`/how-to/configure/test-suite-config/detect-cluster-facts`):

.. code:: bash

  cvs generate detected_config_json \
    --template ./cvs_accept_workspace/detected_config_template.json \
    --cluster_file ./cvs_accept_workspace/cluster.json \
    --golden_node 192.168.1.11 \
    -o ./cvs_accept_workspace/detected_config_inputs.json

Later runs reuse the file only when it was detected with the same cluster file and, if you pass ``--golden_node``, from that node. Otherwise the run stops and says what differs. Pass ``--redetect`` to read the facts again; the old file is kept with its date in the name.

Check the plan with a dry run
=============================

.. code:: bash

  cvs accept --manifest ./cvs_accept_workspace/mi325x_acceptance_manifest.json \
    --cluster_file ./cvs_accept_workspace/cluster.json \
    --golden_node 192.168.1.11 --dry_run

The dry run checks the manifest, detects or reuses the facts, generates every config the plan needs, and prints the plan: the installers, then each suite with the requirements it serves. It installs and runs nothing.

If a field is still unanswered, the run lists each one with its file, its suites, the key to set and the marker it holds, and stops. Answer each in that suite's ``config_overrides`` (or in ``global_config_overrides``) and run the dry run again. The generated configs are rebuilt on every run, so editing them is not a fix.

Run the acceptance
==================

Run the same command without ``--dry_run``. The run can take many hours, so start it in ``tmux`` or ``screen``.

- The installers the plan needs run first, once each. A failed installer marks the suites that need it as not run; the others still run. ``--skip_install`` skips the installers when the tools are already in place; their config fields then need no answers.
- Each suite runs once, in the order of the guide. A failed suite does not stop the run. ``--fail_fast`` stops after the first failed suite instead, and the rest are reported as not run.
- Ctrl-C lets the running suite stop, marks the rest as not run and still writes the summary.

In this preview each suite runs all its tests, and each requirement is judged from the tests it lists.

Read the results
================

Every run creates a new folder in the workspace, ``accept-<timestamp>``, so an earlier attempt is never overwritten. It holds:

- ``acceptance_manifest.json``, a read-only copy of the manifest that ran.
- The generated configs, the override file each was generated with, and the facts used.
- Each suite's own run folder with its report and bundle, and its JUnit results.
- ``acceptance_compliance_summary.json``, the result.

The summary gives one result per requirement, in the guide's order. A requirement is:

- ``passed`` when every test it lists passed;
- ``failed`` when one failed or errored, was not collected, or its suite wrote no results;
- ``skipped`` when none failed but one was skipped: a skipped test does not meet the requirement;
- ``not_run`` when its suite did not run;
- ``disabled`` when the manifest turns it off, with the reason.

The run passes when every enabled requirement passed, except Record and Optional ones, which are reported without deciding the result. The summary and the last console line show this as ``display_verdict``, with the number of requirements passed over those enabled and over the whole guide. In this preview the verdict starts with ``Unlabeled``: the comparison with the shipped manifest that labels a run is not part of it yet.

The summary also records the CVS version, the hashes of the manifest, cluster file and facts, the golden node's software, and each BKC value against the golden node's reading.

``cvs accept`` exits ``0`` when the run passes, ``1`` when it does not, ``2`` when it stopped before any suite ran, and ``130`` when it was interrupted. It runs over SSH; it does not run inside a Slurm or SPUR job step.
