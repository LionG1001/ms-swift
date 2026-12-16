"""Bind each opted-in training rank to CPUs local to its GPU."""

import os
import subprocess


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
        if (len(fields) >= 4 and fields[0].startswith('GPU') and fields[0][3:].isdigit() and fields[-1].isdigit()):
            affinities[int(fields[0][3:])] = parse_cpu_list(fields[-2])
    return affinities


def install():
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
        os.sched_setaffinity(0, cpus)
    except (AttributeError, KeyError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"QWEN_CPU_PIN rank={rank}: {error}", flush=True)
        return
    print(f"QWEN_CPU_PIN rank={rank} cpus={sorted(cpus)}", flush=True)
