.. meta::
  :description: Install Cluster Validation Suite (CVS) on ROCm-based AMD Instinct GPU clusters using pip, Makefile, or Docker on Linux.
  :keywords: CVS, ROCm, install, AMD Instinct, GPU, pip, Makefile, Docker, Linux, AMD, cluster, setup

************************************************
Install Cluster Validation Suite (CVS) on ROCm
************************************************

This page covers all installation options for CVS: Makefile, pip, and Docker. If you want to install and run your first cluster-wide command in about 15 minutes, see :doc:`quickstart </install/quickstart>` instead.

System requirements
===================

CVS supports these GPUs:

- AMD Instinct™ MI355X
- AMD Instinct MI350X
- AMD Instinct MI325X
- AMD Instinct MI300X	

CVS supports the following Linux distributions and ROCm versions.

.. list-table::
   :widths: 3 3 4 4
   :header-rows: 1

   * - Operating system
     - Kernel
     - ROCm version
     - Python version (tested on)
   * - Ubuntu 24.04.5
     - 6.8 [GA], 6.14 [HWE]
     - 10.2.0
     - 3.12
   * - Ubuntu 22.04.5
     - 5.15 [GA], 6.8 [HWE]
     - 10.2.0
     - 3.10

.. note::

   CVS is compatible with the PLDM Bundle (Firmware) specified by ROCm 10.2.0. See `Kernel driver and firmware bundle support <https://rocm.docs.amd.com/en/latest/about/release-notes.html#kernel-driver-and-firmware-bundle-support>`_ for more information.

Install CVS
===========

CVS runs on the head node. Choose the installation method that fits your environment.

Choose an installation method
-----------------------------

You can install and run the CVS CLI in either of these ways:

#. **Python virtual environment** — install CVS with ``pip`` into a venv on the head node (``make install`` or manual setup). This is the usual choice for development and day-to-day use. See `Install in a Python virtual environment`_.

#. **Docker container** — build the CVS image and run ``cvs`` inside a container on the head node. The container connects to cluster nodes over SSH; it does not include ROCm or the workloads CVS launches on workers. See `Install and run in a Docker container`_.

In both cases CVS orchestrates tests on remote cluster nodes over SSH. The install location only affects where the **CLI** runs.

.. include:: /_includes/head-node.rst

Install in a Python virtual environment
---------------------------------------

Check the prerequisites, then choose one of the following venv installation methods.

Prerequisites
~~~~~~~~~~~~~

Meet the following prerequisites before installing CVS:

- Python 3.10 or later
- Git

Debian and Ubuntu systems
~~~~~~~~~~~~~~~~~~~~~~~~~

On Debian and Ubuntu distributions, the ``venv`` and ``setuptools`` modules are not included in the base Python package. Install them before proceeding:

.. code:: bash

  sudo apt install python3-venv python3-setuptools

Choose a virtual environment install method
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Within a Python virtual environment, you can install CVS in either of these ways:

#. **Makefile** — run ``make install`` from the repository root. CVS builds the package, creates ``.cvs_venv/``, and installs into it. This is the most direct path for most users. See `Install with Makefile`_.

#. **pip** — build a source distribution with ``python3 setup.py sdist``, create your own venv, and ``pip install`` the tarball. Use this when you need a custom venv name or location. See `Install with pip`_.

Install with Makefile
~~~~~~~~~~~~~~~~~~~~~

This is a quick way to install CVS from source.

1. Clone the repository and install using make:

   .. code:: bash

     git clone https://github.com/ROCm/cvs
     cd cvs
     make install

   ``make install``:

   - Builds the source distribution.
   - Creates a virtual environment in ``.cvs_venv/``.
   - Installs CVS in the virtual environment.

2. Activate the virtual environment:

   .. code:: bash

     source .cvs_venv/bin/activate

3. Verify the installation:

   .. code:: bash

     cvs --version
     cvs list

If ``cvs --version`` prints a version and ``cvs list`` shows available test suites, CVS is installed correctly.

Install with pip
~~~~~~~~~~~~~~~~

Use this method to install CVS in a custom virtual environment; this gives you more control over the virtual environment name and location:

1. Clone the repository:

   .. code:: bash

     git clone https://github.com/ROCm/cvs
     cd cvs

2. Build CVS:

   .. code:: bash

     python3 setup.py sdist

3. Create and activate a Python virtual environment, then install CVS:

   .. code:: bash

     python3 -m venv cvs_env  # or any custom name
     source cvs_env/bin/activate
     pip install dist/cvs*.tar.gz

4. Verify the installation:

   .. code:: bash

     cvs --version
     cvs list

If ``cvs --version`` prints a version and ``cvs list`` shows available test suites, CVS is installed correctly.

Install and run in a Docker container
-------------------------------------

CVS can run as the head-node CLI in a Docker container. The image connects to
the cluster over SSH; it does not contain ROCm or the workloads that CVS
launches on cluster nodes.

Prerequisites
~~~~~~~~~~~~~

Meet the following prerequisites before installing CVS in a Docker container.

- Docker Engine on the system from which you run CVS.
- Network access from that system to every cluster node over SSH.
- A cluster file and test configuration file prepared as described below.
- An SSH private key that the cluster file references. Do not copy the key into
  the image; mount it read-only at runtime. The key must be readable by the
  container user configured in the build step below.

Build and verify the image
~~~~~~~~~~~~~~~~~~~~~~~~~~

From the repository root, build the image and verify the installed CLI:

.. code:: bash

  docker build --tag cvs:local \
    --build-arg CVS_USER="$(id -un)" \
    --build-arg CVS_UID="$(id -u)" \
    --build-arg CVS_GID="$(id -g)" \
    .
  docker run --rm cvs:local --version
  docker run --rm cvs:local config list-dirs

The image runs CVS as a non-root user. These build arguments give that user
your name, UID and GID, so it can read your mounted SSH key and write your
mounted workspace. With the sample cluster file, ``{user-id}`` resolves to that
user.
Without them, the user is ``cvs`` with UID and GID 1000. The build refuses
UID 0. From a root shell, omit the arguments and give UID 1000 read access
to the key and write access to the workspace.

Choose a container run mode
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The image sets ``ENTRYPOINT`` to ``cvs``. You can use it in either of these ways:

#. **Long-running container** — override the entrypoint to ``bash`` and keep the container running while you invoke ``cvs`` interactively or with ``docker exec``. Use this when exploring configs or running several commands without restarting the container. See `Long-running container`_.

#. **Run to completion** — pass ``cvs`` subcommands as container arguments (for example ``docker run … cvs:local run …``). The container starts, runs the command, and exits. This is the usual choice for CI and one-shot test runs. See `Run to completion`_.

Long-running container
~~~~~~~~~~~~~~~~~~~~~~

Override the entrypoint to ``bash`` for an interactive shell:

.. code:: bash

  docker run -it --rm --entrypoint bash cvs:local

Inside the container, ``cvs`` is on ``PATH``:

.. code:: bash

  cvs --version
  cvs list

To keep a container running in the background instead of an interactive shell:

.. code:: bash

  docker run -d --name cvs-head --entrypoint bash cvs:local -c "sleep infinity"

Run ``cvs`` with ``docker exec``:

.. code:: bash

  docker exec -it cvs-head cvs --version
  docker exec -it cvs-head cvs list

Run to completion
~~~~~~~~~~~~~~~~~

Pass ``cvs`` subcommands directly as container arguments:

.. code:: bash

  docker run --rm cvs:local --version
  docker run --rm cvs:local list

The following example runs a test suite. Replace ``<testSuiteName>`` with a name
from ``cvs list``. Prepare a cluster file (``--cluster_file``) and test suite
config (``--config_file``) first—see :doc:`Set up a cluster file
</how-to/configure/cluster-config>`, :doc:`Set up test configs
</how-to/configure/test-suite-config/index>`, and :doc:`Run tests </how-to/test-suites/index>`.
Create a host workspace, mount it at ``/workspace`` (read-write) so configs and
run artifacts land on the host, and mount the SSH private key read-only; set
``--config_file`` to the matching JSON under ``/workspace/``. Pass
``--workspace /workspace`` so the pytest HTML report and text log land on that
bind mount under ``/workspace/cvs_runs/`` (the image venv is not on the mount):

.. code:: bash

  mkdir -p ~/cvs_workspace

  docker run --rm --init --network host \
    --mount type=bind,src="$HOME/cvs_workspace",dst=/workspace \
    --mount type=bind,src="$HOME/.ssh/id_rsa",dst=/run/secrets/cvs_ssh_key,readonly \
    cvs:local run <testSuiteName> \
      --cluster_file /workspace/cluster.json \
      --config_file /workspace/<path-to-config.json> \
      --workspace /workspace \
      --capture=tee-sys -vvv -s

``--network host`` gives CVS the same network reachability as the Docker host
on Linux. Remove it only after confirming the bridge network can reach all
cluster nodes. CVS's normal bare-metal execution does not need a Docker socket
inside this image. When the cluster file selects the CVS container backend,
the image still communicates with the remote nodes over SSH; those remote SSH
users need Docker access as documented in :doc:`/how-to/run-with-containers`.
Output paths used only on the head node must be writable by the container user,
for example under ``/workspace`` or that user's home directory.

Preflight also writes ``reporting.artifacts_root_dir`` on every cluster node, so
that path must be writable by the container user and the SSH user on each node.
If the cluster file ``username`` differs from your host user, build with
``CVS_USER`` set to the cluster username and ``CVS_UID`` and ``CVS_GID`` set to
your host IDs. The default ``/home/{user-id}/preflight`` then resolves to the
same username in both places.


Next steps
==========

After installing CVS, complete the following steps to configure your cluster and run tests.

- :doc:`/how-to/configure/cluster-config` — configure the cluster file.
- :doc:`/how-to/configure/test-suite-config/index` — copy and edit test suite configs.
- :doc:`/how-to/test-suites/index` — run tests.
