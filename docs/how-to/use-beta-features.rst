.. meta::
  :description: Turn on and use beta commands and beta test suites in CVS with the CVS_BETA environment variable.
  :keywords: CVS, ROCm, beta, CVS_BETA, cvs generate, cvs list, cvs run, feature status, AMD Instinct

**********************************
Use beta features
**********************************

Some CVS commands and test suites are released as **beta** before they are fully supported. A beta feature is complete, but it has not yet been tested end to end. Its options, files, and output might change in a later CVS release, so use it at your own risk and check its page again when you upgrade.

CVS hides beta features until you turn them on with the ``CVS_BETA`` environment variable.

Turn on beta features
=====================

Set ``CVS_BETA`` to ``1``, ``true``, ``yes``, or ``on`` (in any case). For every command in the shell:

.. code:: bash

  export CVS_BETA=1

For one command only:

.. code:: bash

  CVS_BETA=1 cvs generate

To turn beta features off again, unset the variable or set it to an empty value:

.. code:: bash

  unset CVS_BETA

When you start CVS inside a Slurm or SPUR job step, the step needs ``CVS_BETA`` in its environment as well.

What changes when it is set
===========================

The following table shows the behavior with and without ``CVS_BETA``.

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Where
     - Without ``CVS_BETA``
     - With ``CVS_BETA=1``
   * - Beta commands, for example in ``cvs generate``
     - Not listed; running one fails with ``Generator '<name>' not found``.
     - Listed and run. Each run first prints one line on stderr, for example ``cvs generate suite_config_json is a beta command (complete, but not tested end to end).``
   * - Beta test suites in ``cvs list -l`` and ``cvs config list -l``
     - Hidden, with their configs. One line on stderr says what is hidden, for example ``2 suites hidden; set CVS_BETA=1 to show them``.
     - Listed. Where the output has a platform or scheduler column, a beta entry is marked, for example ``mi300x(beta)``.
   * - Beta test suites in ``cvs run``
     - The run stops before it starts and names the status and the file that sets it.
     - The run starts.

A suite's status can differ by GPU and scheduler, so a suite can be supported on one platform and beta on another. See :ref:`cli-suite-support-status`.

Beta commands
=============

The following commands are currently in beta.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Command
     - Guide
   * - ``cvs generate detected_config_json``
     - :doc:`/how-to/configure/test-suite-config/detect-cluster-facts`
   * - ``cvs generate suite_config_json``
     - :doc:`/how-to/configure/test-suite-config/detect-cluster-facts`

Each command's page starts with a note that it is beta.

Preview features
================

``CVS_PREVIEW`` works the same way for preview features. A preview feature is still being built and may change or break, so it is not described in this documentation.

Report a problem
================

If a beta feature does not work as described, open an issue at `github.com/ROCm/cvs <https://github.com/ROCm/cvs/issues>`_. Include the CVS version (``cvs --version``), the command you ran, and its output.
