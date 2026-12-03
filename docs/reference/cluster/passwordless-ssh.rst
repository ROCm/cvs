.. meta::
  :description: How to configure passwordless SSH key-based authentication between the head node and CVS cluster worker nodes for automated test execution.
  :keywords: SSH, passwordless, authorized_keys, CVS, cluster, ROCm, key-based authentication, head node, GPU, AMD

***************************************************************************
Set up passwordless SSH for Cluster Validation Suite (CVS) cluster nodes
***************************************************************************

CVS requires SSH key-based access from the head node to every cluster worker. Passwordless login must work for the user named in ``cluster.json`` (``username`` and ``priv_key_file``).

Follow these steps to configure passwordless SSH between the head node and each worker node.

.. tip::

  Perform these steps in reverse order (child node first, then head node) if you require passwordless login from a head node to a child node.

1. On the head node, display your public key:

   .. code:: bash

     cat ~/.ssh/id_rsa.pub

2. On each worker node, add that key to ``authorized_keys``:

   .. code:: bash

     echo "paste-your-public-key-here" >> ~/.ssh/authorized_keys
     chmod 600 ~/.ssh/authorized_keys

3. Verify login from the head node:

   .. code:: bash

     ssh username@remote_host_ip

4. If the username is the same on both nodes, you can use the IP only:

   .. code:: bash

     ssh remote_host_ip

You can use any SSH key type, not only RSA. Point ``priv_key_file`` in :doc:`/reference/cluster/cluster-file` at the matching private key.

See also :doc:`/how-to/configure/cluster-config` for generating and editing ``cluster.json``.

Distribute a cluster key between nodes
======================================

The ``ssh_keys_distribution`` suite uploads one keypair to every node, adds it to ``authorized_keys``, and writes a ``Host`` block to ``~/.ssh/config`` so the nodes can SSH to each other. It needs the head-node access set up above.

.. warning::

  The ``Host`` block sets ``StrictHostKeyChecking no`` and ``UserKnownHostsFile /dev/null``, so SSH skips host-key checks for every host it matches. It stays in ``~/.ssh/config`` after the suite ends.

  - On a shared home, the file is the same on every node that mounts it, so the change applies to everyone who logs in as that user on any of those nodes.
  - The ``Host`` pattern is derived from the node names and ``vpc_ip`` values in ``cluster.json``. It is often a wildcard, such as ``10.1.*`` or ``gpu-*``, that can match hosts outside the cluster. Set ``ssh_config_host_pattern`` to list only your nodes.
  - With ``ssh_config_write_mode`` set to ``overwrite``, the suite replaces the whole file.

1. Copy the config and replace every ``<changeme>``:

   .. code:: bash

     cvs config copy cluster_key_distribution/ssh_key_distribute_config.json \
       --output ~/cvs_workspace/ssh_key_distribute_config.json

   If ``remote_ssh_dir`` is on a shared home, set ``ssh_dir_nfs_shared`` to ``true`` so only the head node writes the shared files.

2. Back up ``~/.ssh/config`` on every node. Use your ``remote_ssh_dir`` if it is not ``~/.ssh``. A node with no ``~/.ssh/config`` gets an empty file and an empty backup. The command keeps an existing ``config.pre-cvs``, so running it again does not replace the backup with a file CVS already changed:

   .. code:: bash

     cvs exec --cmd 'test -f ~/.ssh/config.pre-cvs || { mkdir -p -m 700 ~/.ssh && touch ~/.ssh/config && cp -p ~/.ssh/config ~/.ssh/config.pre-cvs; }' \
       --cluster_file ~/cvs_workspace/cluster.json

3. Run the suite:

   .. code:: bash

     cvs run ssh_keys_distribution \
       --cluster_file ~/cvs_workspace/cluster.json \
       --config_file ~/cvs_workspace/ssh_key_distribute_config.json

To undo the change, restore the backup from step 2:

.. code:: bash

  cvs exec --cmd 'test ! -f ~/.ssh/config.pre-cvs || mv ~/.ssh/config.pre-cvs ~/.ssh/config' \
    --cluster_file ~/cvs_workspace/cluster.json

Run on managed compute
----------------------

In a Slurm or SPUR job step (see :doc:`/how-to/run-on-managed-compute`), rank 0 copies the key files into its own ``remote_ssh_dir`` instead of sending them to each node. The keys reach every node only when ``remote_ssh_dir`` is on storage shared by every node, such as a shared home; otherwise the suite fails on every node but rank 0. ``cvs exec`` uses SSH, so on a shared home run the quoted backup and restore commands once in a shell on any node instead.
