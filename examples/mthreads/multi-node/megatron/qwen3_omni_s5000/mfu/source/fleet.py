"""Credential-safe helper for the four S5000 nodes used for the 2026-12-01 reproduction.

Password is read from MUSA_LAB_PASSWORD (never printed, never written). Usage:

  python fleet.py probe                 # environment probe on all hosts
  python fleet.py run <host> <command>  # run one remote command
  python fleet.py put <host> <local> <remote>
  python fleet.py get <host> <remote> <local>
"""

import os
import sys
import time

import paramiko

# Remote output is UTF-8 (Chinese paths, mojibake from remote GBK shells); the
# Windows console may be GBK, so encode defensively instead of crashing mid-run.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

# 33.21 / 33.23 were added on 2026-12-08 for the four-node attempt (goal: does PP4 pass 30%).
HOSTS = ("10.121.32.16", "10.121.32.17", "10.121.32.20", "10.121.33.6",
         "10.121.33.21", "10.121.33.23")
USER = os.environ.get("FLEET_SSH_USER", "mccxadmin")

PROBE = r"""
echo "host=$(hostname) kernel=$(uname -r) cpu=$(nproc) mem_g=$(free -g | awk '/Mem:/{print $2}')"
echo "driver=$(mthreads-gmi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
echo "gmi=$(mthreads-gmi -q -d DRIVER_VERSION 2>/dev/null | grep -i 'Driver Version' | head -1)"
echo "--- gpus (mem used / total, processes) ---"
mthreads-gmi -q -d MEMORY 2>/dev/null | grep -E '^\s*[0-7]\s|MiB' | paste - - 2>/dev/null | head -8
mthreads-gmi 2>/dev/null | grep -E '^\s*[0-7]\s+MTT' | head -8
echo "procs=$(mthreads-gmi 2>/dev/null | awk '/Processes:/{p=1;next} p&&$2~/^[0-9]+$/' | wc -l)"
echo "--- docker ---"
docker info --format 'runtimes={{range $k,$v := .Runtimes}}{{$k}} {{end}} root={{.DockerRootDir}}' 2>/dev/null
docker images --format '{{.Repository}}:{{.Tag}} {{.ID}} {{.Size}}' 2>/dev/null | grep -iE 'training-suite|c9e86903' | head
docker ps --format '{{.Names}} | {{.Image}} | {{.Status}}' 2>/dev/null | head
echo "--- storage ---"
df -h /data /mnt/his_test 2>/dev/null | tail -n +1
mount | grep -E 'his_test' | head -3
echo "--- shared root ---"
root=/mnt/his_test/liang.geng/musa_sft_20261126
ls "$root" 2>&1 | head
echo "models: $(ls "$root/models" 2>&1 | head -3 | tr '\n' ' ')"
echo "trials: $(ls "$root/trials" 2>&1 | wc -l)"
echo "source: $(ls "$root/source" 2>&1 | tr '\n' ' ')"
echo "fixtures/qwen: $(ls "$root/fixtures/qwen" 2>&1 | tr '\n' ' ')"
echo "--- net ---"
ip -br addr 2>/dev/null | grep -E 'bond0|ens1np0' | head
ls /dev/infiniband 2>/dev/null | head -3 | tr '\n' ' '; echo
echo "--- images dir on nfs ---"
ls -la /mnt/his_test/liang.geng/ 2>&1 | head
"""


def client_for(host: str) -> paramiko.SSHClient:
    password = os.environ.get("MUSA_LAB_PASSWORD")
    if not password:
        raise SystemExit("MUSA_LAB_PASSWORD environment variable is not set")
    last = None
    for attempt in range(1, 5):  # sshd on these nodes resets connections under load
        cli = paramiko.SSHClient()
        cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        try:
            cli.connect(host, username=USER, password=password, timeout=20,
                        allow_agent=False, look_for_keys=False)
            return cli
        except (paramiko.SSHException, OSError) as exc:
            last = exc
            cli.close()
            time.sleep(2 * attempt)
    raise SystemExit(f"{host}: SSH failed after retries: {type(last).__name__}: {last}")


def run(host: str, command: str, timeout: int = 3600) -> int:
    cli = client_for(host)
    try:
        _stdin, stdout, stderr = cli.exec_command(command, timeout=timeout, get_pty=True)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        if out:
            sys.stdout.write(out)
        if err:
            sys.stderr.write(err)
        return stdout.channel.recv_exit_status()
    finally:
        cli.close()


def probe() -> int:
    rc_all = 0
    for host in HOSTS:
        print(f"===== {host} =====", flush=True)
        try:
            rc = run(host, PROBE, timeout=180)
        except Exception as exc:  # report, do not abort the fleet scan
            print(f"  SSH FAILED: {type(exc).__name__}: {exc}")
            rc = 97
        if rc != 0:
            rc_all = rc
    return rc_all


def sftp(host: str, mode: str, a: str, b: str) -> int:
    cli = client_for(host)
    try:
        sftp = cli.open_sftp()
        try:
            getattr(sftp, mode)(a, b)
        finally:
            sftp.close()
        return 0
    finally:
        cli.close()


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    mode = sys.argv[1]
    if mode == "probe":
        return probe()
    if len(sys.argv) < 3 or sys.argv[2] not in HOSTS:
        raise SystemExit(f"host must be one of {HOSTS}")
    host = sys.argv[2]
    if mode == "run":
        return run(host, " ".join(sys.argv[3:]))
    if mode in ("put", "get"):
        if len(sys.argv) != 5:
            raise SystemExit(f"usage: fleet.py {mode} <host> <src> <dst>")
        return sftp(host, "put" if mode == "put" else "get", sys.argv[3], sys.argv[4])
    raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    sys.exit(main())
