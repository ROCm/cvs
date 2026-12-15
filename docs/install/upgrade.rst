.. meta::
  :description: Upgrade CVS to the latest version on ROCm AMD Instinct GPU clusters using Makefile or pip from source on Linux.
  :keywords: CVS, ROCm, upgrade, install, AMD Instinct, GPU, AMD, pip, Makefile, Linux, cluster, update

**********************************************************
Upgrade Cluster Validation Suite (CVS) to the latest version
**********************************************************

Upgrade CVS after pulling the latest source from the repository. Follow the
method that matches how you originally installed CVS. 

Identify how CVS was installed
==============================

.. include:: /_includes/identify.rst

CVS upgrade paths
=================

Follow the instructions for the method you used to install CVS.

If installed with ``make install``
----------------------------------

.. code:: bash

  cd /path/to/cvs/source
  git pull
  make install
  source .cvs_venv/bin/activate

If installed manually in a custom venv
--------------------------------------

.. code:: bash

  cd /path/to/cvs/source
  git pull
  python setup.py sdist
  pip install --upgrade dist/cvs*.tar.gz

If installed as a Docker image
------------------------------

Rebuild the image from the updated source:

.. code:: bash

  cd /path/to/cvs/source
  git pull
  docker build --tag cvs:local \
    --build-arg CVS_USER="$(id -un)" \
    --build-arg CVS_UID="$(id -u)" \
    --build-arg CVS_GID="$(id -g)" \
    .
  docker run --rm cvs:local --version

Images from this release run as a non-root user. Workspace directories written
by an older image are owned by root; re-own them before the next run. Replace
``/path/to/workspace`` with the host directory mounted at the path passed to
``cvs run --workspace`` (for example, the source mounted at ``/workspace``):

.. code:: bash

  sudo chown -R "$(id -u):$(id -g)" /path/to/workspace

The new image replaces the old one locally. If you use a named container (``cvs-head``), stop and remove it before rebuilding so the new image is used on the next ``docker run``.

Verify
======

Run the following commands to verify the upgrade. Activate the venv first if
you installed with Makefile or pip. For a Docker install, use
``docker run --rm cvs:local --version`` and ``docker run --rm cvs:local list``.

.. code:: bash

  cvs --version
  cvs list

Expected output (suite names and totals vary by version):

.. code:: text
  
  (.cvs_venv) user@head-node:~/cvs$ cvs --version
  cvs: 0.4.0

  (.cvs_venv) user@head-node:~/cvs$ cvs list

  Available Tests
  ================================================================================

  Package: cvs
  --------------------------------------------------------------------------------

    cvs.tests.health (4 test suites)
      • agfhc_cvs
      • csp_qual_agfhc
      • rvs_cvs
      • transferbench_cvs

    cvs.tests.health.install (3 test suites)
      • install_agfhc
      • install_rvs
      • install_transferbench

    cvs.tests.ibperf (2 test suites)
      • ib_perf_bw_test
      • install_ibperf_tools
  <<truncated>>
  ================================================================================
  Total: 61 test suites across 1 package(s)

If ``cvs --version`` prints the updated version number and ``cvs list`` shows available test suites, the upgrade was successful.

Next steps
==========

- :doc:`/how-to/test-suites/index` — run tests against the cluster
- :doc:`/install/install` — full installation reference for all methods
- :doc:`/install/uninstall` — uninstall or downgrade CVS
