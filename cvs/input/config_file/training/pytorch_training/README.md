# PyTorch Training (LLM) — Config and Threshold Files

The documentation for the PyTorch Training **configuration and threshold files**
lives in the CVS docs and is the single source of truth:

* **Configuration & threshold reference:** docs/reference/configuration-files/training/pytorch_training.rst
* **Running the suites:** docs/how-to/test-suites/training/pytorch_training.rst

The config files and their sibling `_threshold.json` files live in this
directory, named
`<gpu>_pytorch_training_<model>-<precision>_<mode>_<profile>_config.json`.

Replace every placeholder before use; any remaining `<changeme...>` marker
stops the run at config load.

| Placeholder | Replace with |
|---|---|
| `<changeme-models-host-path>` | Directory holding one Hugging Face snapshot per model, mounted read-only at `/models` |
| `<changeme-training-data-host-path>` | Directory holding the raw corpus (`datasets/wikitext/wikitext-103-raw-v1`), mounted read-only at `/data` |
| `<changeme-token-cache-host-path>` | Writable directory for the token cache; one shared directory for a distributed run |
| `<changeme-local-scratch-host-path>` | Writable node-local disk for the checkpoint round trip |
| `<changeme-ib-hca-list>` | `NCCL_IB_HCA`: the RDMA devices NCCL uses, for example `rdma0,rdma1` |
| `<changeme-ib-gid-index>` | `NCCL_IB_GID_INDEX` for your fabric |
| `<changeme-socket-ifname>` | `NCCL_SOCKET_IFNAME`: the interface for NCCL bootstrap traffic |

The distributed configs mount the host's `libibverbs.so.1` and Broadcom
`libbnxt_re-rdmav34.so` read-only and set `training.host_libibverbs`, because
the image's libibverbs cannot open Thor2 devices. `docker run` fails when a
mounted host path is missing, so on nodes without that library delete the two
mounts and the `host_libibverbs` line.

The how-to lists which workload each config runs and how the models and the
corpus must be laid out.
