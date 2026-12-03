#!/usr/bin/env python3
"""Register the S5000 callback and run Megatron full-parameter SFT."""
import faulthandler
import os
import signal
import sys

faulthandler.register(signal.SIGUSR1, all_threads=True)

import s5000_megatron_callback  # noqa: F401
from swift.megatron.callbacks.default_flow import DefaultFlowCallback

_orig_on_step_end = DefaultFlowCallback.on_step_end


def _on_step_end(self):
    _orig_on_step_end(self)
    # Smoke test: do not write a 30B checkpoint or run eval after step 10.
    if os.environ.get("S5000_SKIP_SAVE", "1") == "1":
        self.state.should_save = False
        self.state.should_eval = False


DefaultFlowCallback.on_step_end = _on_step_end


class _BoundedLine:
    """Drop the tail of a line longer than `limit` characters.

    The first step prints every audio token on one line. A web terminal stops
    reading that line, the pipe fills, and rank 0 blocks before the step runs.
    """

    def __init__(self, stream, limit=4096):
        self.stream = stream
        self.limit = limit
        self.buf = []
        self.size = 0
        self.dropping = False

    def write(self, data):
        if isinstance(data, (bytes, bytearray)):
            data = data.decode("utf-8", "replace")
        out = []
        for ch in data:
            if ch in "\n\r":
                if self.dropping:
                    out.append(f" ... <line truncated>{ch}")
                else:
                    out.append("".join(self.buf) + ch)
                self.buf = []
                self.size = 0
                self.dropping = False
            elif self.dropping:
                continue
            else:
                self.buf.append(ch)
                self.size += 1
                if self.size >= self.limit:
                    out.append("".join(self.buf))
                    self.buf = []
                    self.size = 0
                    self.dropping = True
        if out:
            self.stream.write("".join(out))
            self.stream.flush()
        return len(data)

    def flush(self):
        self.stream.flush()

    def fileno(self):
        return self.stream.fileno()

    def isatty(self):
        return False


def _cap_stdio():
    sys.stdout = _BoundedLine(sys.stdout)
    sys.stderr = _BoundedLine(sys.stderr)


def _enable_profiler():
    import s5000_profiler_callback  # noqa: F401

    if os.environ.get("S5000_PROFILE", "0") != "1":
        return
    if "s5000_profiler" in sys.argv:
        return
    if "--callbacks" in sys.argv:
        sys.argv.insert(sys.argv.index("--callbacks") + 1, "s5000_profiler")
    else:
        sys.argv.extend(["--callbacks", "s5000_profiler"])


if __name__ == "__main__":
    from swift.megatron.pipelines.train.sft import megatron_sft_main

    import patch_megatron_logits
    import patch_moe_a2a_overlap

    patch_megatron_logits.install()
    patch_moe_a2a_overlap.install()
    if os.environ.get("SFT_QWEN_SYNC_DTOH") == "1":
        from patch_megatron_routing_copy import install
        install()
        if os.environ.get("RANK") == "0":
            print("Qwen MoE routing metadata uses blocking device-to-host copies", flush=True)
    _enable_profiler()
    _cap_stdio()
    sys.argv[0] = "megatron-sft"
    megatron_sft_main()
