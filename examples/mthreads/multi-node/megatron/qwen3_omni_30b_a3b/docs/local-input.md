# EP4 fanout from the local input

An EP4 producer publishes 16,384 rows with 2,048 BF16 values each. The four peers need the same input rows for different experts. A consumer can read its own input directly, even for rows that were published to a relay for other consumers. This removes up to 32 MiB of remote reads per rank per fanout relative to the original half-direct layout. The exact byte count depends on the routing mask. The output rows, compact indices, probability slots and expert ownership stay unchanged.

## Layout and ordering

The direct segment uses 7,168 rows (28 MiB). The remaining 9,216 rows travel in four stripes of 2,304 rows each. Each relay reserves the first 28 MiB for its own EP4 group and uses the rest of the 64 MiB fanout area for the other group. The two EP groups exchange the option together with their IPC handles. All eight devices must agree before the boundary moves. If any device opts out, both groups retain the original 32 MiB boundary and read every published row. The packet buffers stay within the smallest direct segment.

The producer retains the original contiguous tensor and its version until the consumer has submitted its reads on the same stream. This includes the temporary copy created for a strided backward gradient. The ordinary publication, ready and consumption barriers still run. For the first four nonempty calls in each direction, a second kernel reads every row from the published buffers, including local rows. It runs before the consumption signal. Compare output and probability words bitwise and reject changed inputs.

## Usage

Use the pinned BF16 TP1 EP4 PP2 example and a new WORK. Deploy the same Python and MUSA library sources on all ranks. This can be tested with or without the optional route packet transport.

```bash
export QWEN_EP_FANOUT=1 QWEN_LOCAL_ROUTE_PACKETS=1 QWEN_COMPACT_PERMUTATION=1
export QWEN_SELF_ROWS=1
bash launch_hosts.sh hostfile
```

Verify QWEN_SELF_ROWS active=True and checks=[4, 4] on each rank. Both direction counts should match QWEN_EP_FANOUT. Treat a timeout or mismatch as a failed run. To roll back both the direct input read and the split, restart all workers with QWEN_SELF_ROWS=0 (default).

Run OMP_NUM_THREADS=2 TRITON_INTERPRET=1 python3 -B -m unittest discover -s tests in this directory. CPU tests cover voting, mutation, zero rows, signed zero and verification limits. Multi-device tests are required to check actual peer access and ordering.
