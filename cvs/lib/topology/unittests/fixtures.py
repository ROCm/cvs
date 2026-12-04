"""Sanitized MI455 DPX TransferBench table for topology tests."""

import json

SINGLE_SWITCH_CHASSIS = 'b4:db:91:9b:bb:a4'
SINGLE_SWITCH_NAME = 'Celestica-DS5000'


def lldp_interface(netdev, sysname, chassis_id, port_id, mgmt_ip='10.0.0.1', named=True):
    """Return one lldpcli interface entry."""
    info = {'id': {'value': chassis_id}, 'descr': 'Switch', 'mgmt-ip': mgmt_ip}
    chassis = {sysname: info} if named else info
    return {netdev: {'chassis': chassis, 'port': {'id': {'value': port_id}, 'descr': 'Ethernet'}}}


def lldp_json(entries):
    """Encode lldpcli's single or multi-interface JSON shape."""
    return json.dumps({'lldp': {'interface': entries[0] if len(entries) == 1 else entries} if entries else {}})


def link_probe_output(lldp_text, ip_text):
    """Return a tagged host probe response."""
    return f'CVS_LLDP_BEGIN\n{lldp_text}\nCVS_LLDP_END\nCVS_IPV4_BEGIN\n{ip_text}\nCVS_IPV4_END'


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
