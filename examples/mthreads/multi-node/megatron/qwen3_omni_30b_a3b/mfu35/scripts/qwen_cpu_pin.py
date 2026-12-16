"""Bind each opted-in training rank to CPUs local to its GPU."""

import os
import subprocess
from pathlib import Path

_tcp_cpus = set()


def parse_cpu_list(value):
    cpus = set()
    for term in value.strip().split(','):
        start, _, end = term.partition('-')
        cpus.update(range(int(start), int(end or start) + 1))
    return cpus


def gpu_cpu_affinities(topology):
    affinities = {}
    for line in topology.splitlines():
        fields = line.split()
        if len(fields) >= 4 and fields[0].startswith('GPU') and fields[0][3:].isdigit() and fields[-1].isdigit():
            affinities[int(fields[0][3:])] = parse_cpu_list(fields[-2])
    return affinities


def tcp_thread_cpus():
    """Return the selected CPU for this rank's TCP helper."""
    return _tcp_cpus


def install():
    global _tcp_cpus
    if os.environ.get('QWEN_CPU_PIN') != '1':
        return
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    try:
        topology = subprocess.run(
            ['mthreads-gmi', 'topo', '-m'],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
        affinities = gpu_cpu_affinities(topology)
        local = affinities[rank]
        cpus = local & os.sched_getaffinity(0)
        if not cpus:
            raise ValueError("The process CPU mask excludes the GPU's local CPUs")
        peers = sorted(index for index, affinity in affinities.items() if affinity == local)
        cores = sorted(
            {
                min(
                    cpus
                    & parse_cpu_list(
                        Path(
                            f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list',
                        ).read_text()
                    )
                )
                for cpu in cpus
            }
        )
        os.sched_setaffinity(0, cpus)
    except (AttributeError, KeyError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f'QWEN_CPU_PIN rank={rank}: {error}', flush=True)
        return
    if len(cores) >= len(peers):
        helper_cores = cores[-len(peers) :]
        _tcp_cpus = {helper_cores[peers.index(rank)]}
    print(f'QWEN_CPU_PIN rank={rank} cpus={sorted(cpus)} tcp_helper={sorted(_tcp_cpus)}', flush=True)
