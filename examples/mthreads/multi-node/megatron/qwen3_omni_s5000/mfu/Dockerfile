# Qwen3-Omni-30B-A3B SFT MFU delivery image — JD training-image recipe (2026-11-10 version) + /opt/qwen-omni-mfu layer.
# Base = training-suite v2.2.2 (registry.mthreads.com/mcconline; 四季青 harbor.mthreads.com:4433/his-test).
ARG BASE_IMAGE=registry.mthreads.com/mcconline/training-suite:v2.2.2
FROM ${BASE_IMAGE}

# Keep build-time RUN steps free of host driver mounts.
ENV MTHREADS_VISIBLE_DEVICES=void
USER root

# tini and system/network/RDMA tools (netcat-openbsd provides netcat).
RUN apt-get update --fix-missing && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
       vim curl dnsutils iputils-ping tcpdump telnet net-tools tini \
       iproute2 pciutils iperf3 qperf rdma-core ibverbs-utils infiniband-diags \
       nuttcp perftest traceroute netcat-openbsd lsof python3-pip openssh-server && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# jupyter (JD spec). torch4keras RUN from the spec is intentionally omitted: it would
# `pip install torch` and may replace the measured torch 2.9.0.post1 / torch-musa stack.
RUN pip --no-cache-dir install jupyter

# code-server
COPY assets/code-server-4.105.1-linux-amd64.tar.gz /opt/
RUN cd /opt && \
    tar -zxf code-server-4.105.1-linux-amd64.tar.gz && \
    mv code-server-4.105.1-linux-amd64 code-server && \
    rm -f code-server-4.105.1-linux-amd64.tar.gz

COPY assets/config.yaml /opt/code-server/
COPY assets/extensions.tar.gz /opt/code-server/
RUN cd /opt/code-server/ && \
    tar -zxf extensions.tar.gz && \
    rm -f extensions.tar.gz

ENV CODE_SERVER_ENABLED=true \
    CODE_SERVER_VERSION=4.105.1 \
    CODE_SERVER_HOME=/opt/code-server \
    CODE_SERVER_CONFIG=/opt/code-server/config.yaml \
    PATH=/opt/code-server/bin:${PATH}

# moer requires SSH port 22. Optional *.conf files may be absent.
RUN sed -i 's/^[[:space:]]*Port[[:space:]]\+62216/Port 22/' \
        /etc/ssh/sshd_config /etc/ssh/ssh_config && \
    (sed -i 's/^[[:space:]]*Port[[:space:]]\+62216/Port 22/' \
        /etc/ssh/sshd_config.d/*.conf /etc/ssh/ssh_config.d/*.conf 2>/dev/null || true)

ENV LD_LIBRARY_PATH=/usr/lib64/:/lib64/:/usr/lib:/usr/local/musa/lib:/usr/local/openmpi/lib

# Remove only zero-byte driver placeholders, preserving real driver files.
# Update shell initialization too, since it can override Docker's ENV.
RUN python3 -c 'from pathlib import Path; \
    paths = [p for d in ("/usr/lib/x86_64-linux-gnu", "/usr/lib64") for p in Path(d).glob("libmusa.so*")]; \
    empty = [p for p in paths if p.is_file() and p.stat().st_size == 0]; \
    [p.unlink() for p in sorted(empty, key=lambda p: not p.is_symlink())]' && \
    for rc in /root/.bashrc /etc/profile.d/musa_mpi.sh; do \
        if [ -f "$rc" ]; then \
            sed -i '/^[[:space:]]*export[[:space:]]\+LD_LIBRARY_PATH=/d' "$rc"; \
        fi; \
        printf '\nexport LD_LIBRARY_PATH=%s\n' "$LD_LIBRARY_PATH" >> "$rc"; \
    done

# ---------------------------------------------------------------------------
# Qwen3-Omni MFU delivery layer: launchers, patches, stage base, deps and docs.
# Adds files under /opt/qwen-omni-mfu only (see /opt/qwen-omni-mfu/docs/GUIDE.md).
# ---------------------------------------------------------------------------
COPY source/ /opt/qwen-omni-mfu/source/
COPY base/ /opt/qwen-omni-mfu/base/
COPY deps/ /opt/qwen-omni-mfu/deps/
COPY docs/ /opt/qwen-omni-mfu/docs/
COPY launch.sh run_node.sh /opt/qwen-omni-mfu/
RUN chmod +x /opt/qwen-omni-mfu/*.sh /opt/qwen-omni-mfu/source/*.sh 2>/dev/null || true; \
    find /opt/qwen-omni-mfu -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; \
    printf 'qwen-omni-mfu v1-20261203 base=registry.mthreads.com/mcconline/training-suite:v2.2.2\n' > /opt/qwen-omni-mfu/IMAGE_ID

# mt-container-toolkit supplies the real driver when the container starts.
ENV MTHREADS_VISIBLE_DEVICES=all

# Inherit the training image's working directory and default command.
