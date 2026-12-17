# EP4 route packets in the peer arena

The router produces up to eight active expert IDs and BF16 probabilities per token. The existing packet format stores each ID and probability in one 32-bit word. This option replaces only the two small collectives for these packets. It keeps activation fanout, expert ownership, the physical weight order and the activation fold unchanged.

## Data flow

* In forward each rank publishes 16,384 × 8 words. Each consumer pulls all four segments in process-group order into a 65,536 × 8 tensor. A rank publishes 512 KiB.
* In backward each rank publishes four contiguous segments of 16,384 × 8 BF16 gradients, totalling 1 MiB. A consumer reads its segment from each producer and sums the four contributions. A valid slot belongs to exactly one expert on one lane. The other lanes contribute positive zero. The addition is important even for signed zero. This reduction must not be used for dense gradients that have multiple owners.
* The direct region is reused only between completed exchanges. Activation relays from the other EP4 group start at 32 MiB (28 MiB with local input reads) and fold relays start at 256 MiB. Every exchange waits for the previous consumption epoch before overwriting memory. Each producer signals readiness after its local write. Consumers signal completion after reading. A change of stream waits on the previous completion event.
* The initial dispatch selects the permutation ABI. The next dispatch votes for activation fanout and for packet transport across all four ranks. The autograd node records the transport chosen by that forward, including during recomputation. If any peer leaves packet transport disabled, the group retains MCCL. The metadata path falls back until the vote completes. A changed shape or topology after activation raises an error.

## Run and verify

Use a fresh WORK with the BF16 PP2, EP4, TP1 recipe and fixed 8192-token microbatches of two samples. Keep the same optimizer schedule on both sides of a comparison. The parent branch is the EP4 fold implementation. Use the same launcher and environment on every rank.

```bash
export QWEN_EP_FANOUT=1 QWEN_LOCAL_ROUTE_PACKETS=1 QWEN_COMPACT_PERMUTATION=1
export QWEN_ROUTE_IPC=1
bash launch_hosts.sh hostfile
```

For the control set QWEN_ROUTE_IPC to 0, its default. Each rank checks the first 32 calls in each direction against MCCL using identical inputs and a bitwise comparison. A mismatch raises an exception. Peer timeouts are checked in the verification path, at the inherited step boundary and during teardown. A device timeout invalidates the run. It does not initiate a collective retry. Inspect QWEN_ROUTE_IPC for calls and checks on all ranks. For the 17/31 split with one full MoE recompute layer in the first stage, N steps should give 576N−2 forward and 544N−1 backward calls in stage one, and 992N−2 in both directions in stage two. The first checkpointed layer runs again after the vote.

Test with OMP_NUM_THREADS=2 TRITON_INTERPRET=1 python3 -B -m unittest discover -s tests from this directory. The CPU tests cover transport selection on the autograd node, the check limit, corruption and buffer rejection. They mock the communication library. GPU testing is required for ordering and cross-device visibility.
