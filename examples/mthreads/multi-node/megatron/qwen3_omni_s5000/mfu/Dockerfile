# Qwen3-Omni-30B-A3B SFT on MUSA S5000 — packaged delivery image.
# Base image is byte-identical to the one all measurements ran on (runtime stack unchanged):
#   torch/torch-musa 2.9.0.post1, ms-swift 4.5.3, Megatron Core 0.19.1, mcore-bridge 1.6.3,
#   TE 2.13.0, MCCL 2.11.4. This layer only ADDS files under /opt/qwen-omni-mfu.
FROM dockerhub.kubekey.local/his-test/training-suite:v2.2.0
LABEL org.opencontainers.image.title="qwen-omni-mfu" \
      org.opencontainers.image.description="Qwen3-Omni-30B-A3B SFT MFU-optimized launchers and patches on training-suite v2.2.0" \
      org.opencontainers.image.version="v2.2.0-20261203" \
      org.opencontainers.image.base.name="dockerhub.kubekey.local/his-test/training-suite:v2.2.0"
COPY source/ /opt/qwen-omni-mfu/source/
COPY base/ /opt/qwen-omni-mfu/base/
COPY deps/ /opt/qwen-omni-mfu/deps/
COPY docs/ /opt/qwen-omni-mfu/docs/
COPY launch.sh run_node.sh /opt/qwen-omni-mfu/
RUN chmod +x /opt/qwen-omni-mfu/*.sh /opt/qwen-omni-mfu/source/*.sh /opt/qwen-omni-mfu/source/*.py 2>/dev/null || true; \
    find /opt/qwen-omni-mfu -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null || true; \
    printf 'qwen-omni-mfu v2.2.0-20261203 base=training-suite:v2.2.0 (01bdabb0)\n' > /opt/qwen-omni-mfu/IMAGE_ID
WORKDIR /repro
