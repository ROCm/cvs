.. meta::
  :description: Configure the CVS cluster file (cluster.json) to define SSH credentials, node topology, and backends for AMD Instinct GPU clusters.
  :keywords: CVS, ROCm, configure, cluster, cluster.json, AMD Instinct, GPU, AMD, SSH, JSON, Linux, bare metal

*********************************************************
Configure the Cluster Validation Suite (CVS) cluster file
*********************************************************

The cluster file (``--cluster_file``) tells CVS how to reach your cluster nodes: SSH credentials, which hosts to use, and whether to run on bare metal or in containers. You pass it to ``cvs run``, ``cvs exec``, and ``cvs scp``.

On a Slurm or SPUR cluster, you can skip this file when ``cvs run`` is launched as a job step (see :doc:`/how-to/run-on-managed-compute` for more information).

For the complete field reference — every parameter, its type, default value, the container block schema, and the ``lifetime`` state matrix — see :doc:`/reference/cluster/cluster-file`.

Prerequisites
=============

Meet the following prerequisites before you create a cluster file:

- Passwordless SSH from the head node to every worker is required. See :doc:`/reference/cluster/passwordless-ssh` for more information.
- For container-based suites, use ``cluster_container.json`` and see :doc:`/how-to/run-with-containers` for more information.

Create a cluster file
=====================

You can create ``cluster.json`` in either of these ways:

- **Copy a template and edit manually** — use ``cvs config copy`` to copy ``cluster.json`` (or ``cluster_container.json`` for container runs), then edit SSH credentials, the head node, and worker addresses. For smaller clusters this is convenient. See `Copy a cluster file template`_.
- **Generate from a host list** — use ``cvs generate cluster_json`` with a hosts file or comma-separated host list to build ``cluster.json`` from your node inventory. Use this when you have many nodes or when you already maintain a host list. See `Generate a cluster JSON file`_.

Copy a cluster file template
============================

CVS ships cluster templates under |cvs-input|_. Copy them with ``cvs config copy``:

.. code:: bash

  cvs config copy cluster.json --output ~/cvs_workspace/cluster.json
  cvs config copy cluster_container.json --output ~/cvs_workspace/cluster_container.json

Edit ``cluster.json`` and replace every ``<changeme>`` placeholder with your head node address and node addresses, one ``node_dict`` entry per node. ``{user-id}`` in ``username`` and ``priv_key_file`` becomes the user running ``cvs``; replace it if you SSH as a different user or your key is elsewhere. CVS exits with an error if any ``<changeme>`` remains unresolved.

Generate a cluster JSON file
============================

For many nodes, generate ``cluster.json`` from a hosts file or comma-separated host list:

**Option 1: hosts file**

.. code:: bash

  cvs generate cluster_json \
    --input_hosts_file /tmp/hosts.txt \
    --output_json_file ~/cvs_workspace/cluster.json \
    --username myuser --key_file ~/.ssh/id_rsa --head_node 192.168.1.10

The hosts file supports one IP or hostname per line, ranges like ``192.168.1.11-15``, and bracket notation like ``server[01-05]``.

**Option 2: comma-separated hosts**

.. code:: bash

  cvs generate cluster_json \
    --hosts "192.168.1.10,192.168.1.11-15,server[01-05]" \
    --output_json_file ~/cvs_workspace/cluster.json \
    --username myuser --key_file ~/.ssh/id_rsa --head_node 192.168.1.10

Next steps
==========

- :doc:`/how-to/configure/test-suite-config/index` — copy and edit a test suite config file. Every test suite requires its own config with cluster-specific values before you can run it.
- :doc:`/how-to/test-suites/index` — run a test suite against the cluster.


.. |cvs-input| replace:: ``cvs/input/``
.. _cvs-input: https://github.com/ROCm/cvs/tree/main/cvs/input/
