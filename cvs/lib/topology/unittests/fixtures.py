"""Sanitized MI455 DPX TransferBench table for topology tests."""

MI455_DPX_TOPOLOGY = """TransferBench v1.71.01
8 GPU device(s)
NIC # | Device Name | Active | PCIe Bus ID | NUMA | Closest GPU(s)
0 | ionic_0 | Yes | 1000:01:00.0 | -1 | 0,1
1 | ionic_1 | Yes | 1000:02:00.0 | -1 | 2,3
2 | ionic_2 | Yes | 1000:03:00.0 | -1 | 4,5
3 | ionic_3 | Yes | 1000:04:00.0 | -1 | 6,7
4 | bng_re0 | Yes | 0000:05:00.0 | -1 | 0

GPU | PCIe Bus
GPU 0 | 1000:10:00.0
GPU 1 | 1000:10:00.1
GPU 2 | 1000:11:00.0
GPU 3 | 1000:11:00.1
GPU 4 | 1000:12:00.0
GPU 5 | 1000:12:00.1
GPU 6 | 1000:13:00.0
GPU 7 | 1000:13:00.1
"""
