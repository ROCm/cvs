.. meta::
  :description: Install rccl-tests and, optionally, a custom RCCL library with the CVS install_rccl_tests suite before running RCCL performance tests on AMD Instinct GPU clusters.
  :keywords: CVS, RCCL, rccl-tests, install, build, Open MPI, ROCm, AMD Instinct, GPU, cluster

**************************
Install RCCL tests for CVS
**************************

The ``install_rccl_tests`` suite builds ``rccl-tests`` on the cluster so the RCCL suites can run. Run it before ``rccl_perf``, ``rccl_regression``, and ``rccl_pairwise``. It does not install ROCm or Open MPI.

- With ``rccl_lib_install`` set to ``False``, ``rccl-tests`` links the RCCL library shipped with ROCm.
- With ``rccl_lib_install`` set to ``True``, the suite also builds RCCL from source.
- ``nfs_install`` selects a build on the head node or a build on every node.

.. _rccl-install-set-up-config:

Set up config
=============

1. Copy the RCCL install configuration file:

   .. code:: bash

     cvs config copy rccl/rccl_tests_install_config.json --output ~/cvs_workspace/rccl/rccl_tests_install_config.json

2. Edit directory paths and any ``<changeme>`` placeholders:

   - ``rccl_tests_install_dir``, ``rccl_git_tag``, ``rccl_tests_git_tag``, ``ompi_install_dir``
   - ``nfs_install``, ``rccl_lib_install``

3. With ``rccl_lib_install`` set to ``True``, set ``rccl_lib_install_dir`` to a writable directory other than ``/opt/rocm/lib``, and set ``gpu_arch``. The shipped comments recommend ``therock-7.11`` for ``rccl_git_tag`` and ``rccl_tests_git_tag`` on ROCm 7.2.0. A remaining ``<changeme>`` stops CVS at startup.

For the complete field reference, see :doc:`/reference/configuration-files/network/rccl`.

.. _rccl-install-run-tests:

Run tests
=========

You can list all available RCCL install test cases using the CLI:

.. code:: bash

  cvs list install_rccl_tests

.. code:: text

  Available tests in install_rccl_tests:
  --------------------------------------------------------------------------------
    • test_install_rccl_tests

  Total: 1 tests

Prerequisites
~~~~~~~~~~~~~

Before running the install, confirm the following on the nodes that build:

- ROCm is installed. ``rocm_path`` defaults to ``/opt/rocm``. An empty value selects ``/opt/rocm/core-*`` when that directory exists, and otherwise ``/opt/rocm``.
- Open MPI is installed. ``<ompi_install_dir>/bin/mpirun`` must exist, and ``mpirun --version`` must print output that mentions MPI. The suite stops before it clones anything if this check fails.
- ``git`` is installed, and the node can reach ``https://github.com/ROCm/rocm-systems.git``.
- ``rccl_tests_install_dir`` is writable. The suite deletes that directory and clones into it again. With ``rccl_lib_install`` set to ``True``, it does the same to ``rccl_lib_install_dir``.
- On Ubuntu, passwordless sudo is available if build packages are missing. The suite runs ``sudo -n apt-get install`` on every node for ``pkg-config``, ``libdrm-dev``, ``libdrm-amdgpu1``, ``libnuma-dev``, ``libpci-dev``, ``build-essential``, ``cmake``, and ``git``. A failed install logs a warning and the run continues. On other distributions the suite installs no packages.

With shared storage
"""""""""""""""""""

Set ``nfs_install`` to ``True``. The suite clones and builds on the head node only. The install path must be the same path on every node.

Without shared storage
""""""""""""""""""""""

Set ``nfs_install`` to ``False``. Every node clones and builds locally at ``rccl_tests_install_dir``.

.. _rccl-install-run-baremetal:

Run on bare metal or with the container backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

1. Run the RCCL install suite:

   .. code:: bash

     cvs run install_rccl_tests \
       --cluster_file ~/cvs_workspace/cluster.json \
       --config_file ~/cvs_workspace/rccl/rccl_tests_install_config.json \
       --capture=tee-sys -vvv -s

2. Point the RCCL suites at the new binaries in ``rccl_config.json``:

   - ``rccl_test_params.rccl_tests_dir``: ``<rccl_tests_install_dir>/projects/rccl-tests/build`` for the shipped sparse checkout, or ``<rccl_tests_install_dir>/build`` for a full clone.
   - ``mpi_params.mpi_dir``: ``<ompi_install_dir>/bin``.
   - With ``rccl_lib_install`` set to ``True``, the custom library is under ``<rccl_lib_install_dir>/projects/rccl/build``. Put the directory that contains ``librccl.so`` on ``LD_LIBRARY_PATH`` in the ``env_source_script``. The shipped scripts add ``${RCCL_HOME}/lib``.

The suite passes when the ``rccl-tests`` build directory lists on every node that built it.

Each ``cvs run`` writes its pytest HTML report and log as described in :ref:`pytest-html-report-and-bundle`. Pass ``--workspace <shared path>`` to choose where the run directory is created.

See :doc:`/how-to/test-suites/network/rccl` to run the RCCL suites.

.. _rccl-install-run-managed:

Run on managed compute
~~~~~~~~~~~~~~~~~~~~~~

Follow :doc:`/how-to/run-on-managed-compute` to run the RCCL install on managed compute.

With ``nfs_install`` set to ``True``, the install path must be visible at the same path on every node that runs RCCL later.

Related resources
=================

- :doc:`/how-to/test-suites/network/rccl`
- :doc:`/reference/configuration-files/network/rccl`
- :doc:`/reference/cli/cvs-run`
