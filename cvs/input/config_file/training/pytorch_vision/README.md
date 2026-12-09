# PyTorch Vision Training — Config and Threshold Files

The documentation for the PyTorch Vision **configuration and threshold files**
lives in the CVS docs and is the single source of truth:

* **Configuration & threshold reference:** docs/reference/configuration-files/training/pytorch_vision.rst
* **Running the suites:** docs/how-to/test-suites/training/pytorch_vision.rst

The config files and their sibling `_threshold.json` files live in this
directory, named
`<gpu>_pytorch_vision_<model>_<mode>_<profile>_config.json`.

Replace every placeholder before use; any remaining `<changeme...>` marker
stops the run at config load.

| Placeholder | Replace with |
|---|---|
| `<changeme-imagenet-host-path>` | ImageNet-1k root laid out as `train/<label>/*.JPEG` and `val/<label>/*.JPEG` |
| `<changeme-cvs-vision-host-path>` | Directory holding the Hugging Face cache and the COCO, ADE20K and CIFAR-10 datasets |
| `<changeme-checkpoint-host-path>` | Writable host directory with room for a sharded Qwen2.5-VL checkpoint (W10, W11) |
| `<changeme-ib-hca-list>` | `NCCL_IB_HCA`: the RDMA devices NCCL uses, for example `rdma0,rdma1` |
| `<changeme-ib-gid-index>` | `NCCL_IB_GID_INDEX` for your fabric |
| `<changeme-socket-ifname>` | `NCCL_SOCKET_IFNAME`: the interface for NCCL bootstrap traffic |

The how-to lists which workload (W1 to W11) each config runs and how each
dataset must be laid out.
