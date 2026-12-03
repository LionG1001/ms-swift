"""Bind each training worker to CPUs local to its MUSA device."""

import os
from pathlib import Path
import re
import sys


PCI_LINE = re.compile(r"^\s*(\d+)\s+\S+\s+\|\s*([0-9a-fA-F]{4,8}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])\s*\|")


def device_nodes(gmi_file, devices=Path("/sys/bus/pci/devices")):
    slots = {}
    for line in gmi_file.read_text().splitlines():
        match = PCI_LINE.match(line)
        if match is None:
            continue
        gpu, address = match.groups()
        domain, bus, slot = address.lower().split(":")
        node = int((devices / f"{domain[-4:]}:{bus}:{slot}" / "numa_node").read_text())
        if node < 0:
            raise RuntimeError(f"No CPU NUMA node for MUSA device {gpu}.")
        slots[int(gpu)] = node

    visible = os.environ.get("MUSA_VISIBLE_DEVICES")
    gpu_order = [int(gpu) for gpu in visible.split(",")] if visible else sorted(slots)
    if len(gpu_order) != 8 or set(gpu_order) != slots.keys():
        raise RuntimeError("CPU NUMA binding expects eight visible MUSA GPU ordinals.")
    return [slots[gpu] for gpu in gpu_order]


def bind_rank(mapping, nodes=Path("/sys/devices/system/node")):
    rank = int(os.environ["LOCAL_RANK"])
    node = int(mapping.split(",")[rank])
    candidates = set()
    for cpu_range in (nodes / f"node{node}" / "cpulist").read_text().strip().split(","):
        limits = cpu_range.split("-")
        candidates.update(range(int(limits[0]), int(limits[-1]) + 1))
    chosen = candidates & os.sched_getaffinity(0)
    if not chosen:
        raise RuntimeError(f"The launcher assigned no CPUs local to GPU NUMA node {node}.")
    os.sched_setaffinity(0, chosen)
    return {"local_rank": rank, "node": node, "allowed_cpu_count": len(os.sched_getaffinity(0))}


if __name__ == "__main__":
    print(",".join(map(str, device_nodes(Path(sys.argv[1])))))
