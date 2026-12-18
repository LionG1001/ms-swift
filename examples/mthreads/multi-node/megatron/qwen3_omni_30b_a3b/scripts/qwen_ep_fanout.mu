// Two independent EP4 groups share eight cards. Each optional fold exchange
// occupies a separate region beyond the original 64 MiB fanout buffer.
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <cstdint>
#include <cstring>
#include <musa/atomic>
#include <new>

#ifndef OMNI_EP_ROWS
#define OMNI_EP_ROWS 16384
#endif
static_assert(OMNI_EP_ROWS == 16384 || OMNI_EP_ROWS == 2048);
namespace {
constexpr int cards = 8, width = 4, rows = OMNI_EP_ROWS, cols = 256, slots = 8;
constexpr int original_rows = rows / 2, local_rows = 7 * (rows / 16);
static_assert(local_rows < original_rows && (rows - local_rows) % width == 0);
constexpr int bad = -1;
struct Signals {
    unsigned ready, consumed, timeout;
};
struct Remote {
    uint4* box[cards];
    Signals* flags[cards];
};
struct State {
    int rank;
    int capacity;
    unsigned epoch, pending;
    int sum_blocks=480;
    Remote peers;
};
#define TRY(call)                                      \
    do {                                               \
        auto status = (call);                          \
        if (status != musaSuccess) return int(status); \
    } while (0)

#if OMNI_PUSH_ROWS
constexpr int pushed_rows = rows / 8;
static_assert(original_rows == rows / 2 && original_rows >= local_rows);
template <int direct, int pushed>
__global__ void multi_publish(Remote p, int rank, const uint4* x) {
    constexpr int stripe = (rows - direct) / width;
    static_assert(width * pushed <= width * rows);
    static_assert(pushed < direct && (rows - direct) % width == 0);
    const int lane = rank % width, first = rank - lane;
    const int peer = blockIdx.y % width;
    int count;
    uint4* dst;
    if (blockIdx.y < width) {
        count = stripe;
        x += (direct + ((peer + lane) % width) * stripe) * cols;
        dst = p.box[width - first + peer] + (direct + lane * stripe) * cols;
    } else if (peer == lane) {
        count = direct;
        dst = p.box[rank];
    } else {
        count = pushed;
        dst = p.box[first + peer] + (rows + lane * pushed) * cols;
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count * cols; i += gridDim.x * blockDim.x) dst[i] = x[i];
}
#endif

template <int direct>
__global__ void publish_rows(Remote p, int rank, const uint4* x) {
    constexpr int stripe = (rows - direct) / width;
    int lane = rank % width;
    int peer = blockIdx.y;
    int count = peer == width ? direct : stripe;
    const uint4* src = x;
    uint4* dst = p.box[rank];
    if (peer != width) {
        src += (direct + ((peer + lane) % width) * stripe) * cols;
        dst = p.box[width - (rank - lane) + peer] + (direct + lane * stripe) * cols;
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count * cols; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

__global__ void wait_group(Remote p, int rank, unsigned epoch, bool ready) {
    const auto start = clock64();
    const int first = rank / width * width;
    for (int i = first; i < first + width; ++i) {
        auto& word = ready ? p.flags[i]->ready : p.flags[i]->consumed;
        musa::atomic_ref<unsigned, musa::thread_scope_system> value(word);
        while (value.load(musa::std::memory_order_acquire) < epoch) {
            if (clock64() - start > 5000000000ULL) {
                p.flags[rank]->timeout = epoch;
                return;
            }
        }
    }
}
__global__ void signal(unsigned* address, unsigned epoch) {
    musa::atomic_ref<unsigned, musa::thread_scope_system> value(*address);
    value.store(epoch, musa::std::memory_order_release);
}

template <bool with_probs, int direct, bool read_local>
__global__ void scatter(Remote p, int first, int lane, const int64_t* index, const uint16_t* probs, uint4* y,
                        uint16_t* out, const uint4* input) {
    constexpr int stripe = (rows - direct) / width;
    for (int pos = blockIdx.x; pos < width * rows; pos += gridDim.x) {
        int src = (pos + lane) % width;
        // Interleave the 16 equal row stripes across the grid, only changing CTA order.
        int ordinal = pos / width;
        int row = (ordinal % 16) * (rows / 16) + ordinal / 16;
        int token = src * rows + row;
        const auto* dst = index + slots * token;
        if (dst[0] < 0) continue;
        const uint4* x;
        if (read_local && src == lane)
            x = input + row * cols;
#if OMNI_PUSH_ROWS
        else if (read_local && row < pushed_rows)
            x = p.box[first + lane] + (rows + src * pushed_rows + row) * cols;
#endif
        else if (row < direct)
            x = p.box[first + src] + row * cols;
        else {
            int section = (row - direct) / stripe;
            int relay = (section + width - src) % width;
            x = p.box[width - first + relay] + (src * stripe + row - section * stripe) * cols;
        }
        uint4 v = x[threadIdx.x];
#pragma unroll
        for (int j = 0; j < slots; ++j) {
            auto target = dst[j];
            if (target < 0) break;
            y[target * cols + threadIdx.x] = v;
        }
        if (with_probs && threadIdx.x < slots) {
            auto target = dst[threadIdx.x];
            if (target >= 0) out[target] = probs[token * slots + threadIdx.x];
        }
    }
}

// Source and destination each own a different phase of the exchange.
// Within a phase all ranks use the same stripe assignment.
constexpr int relay = 6, bands = 16, stripe_rows = rows / bands / width;
constexpr int relay_rows = relay * stripe_rows;
constexpr int extra = width * rows + width * (width - 1) * relay_rows;

struct alignas(16) Pack {
    __mt_bfloat162_raw pair[4];
};

// During a fold, the direct publication region is idle and belongs exclusively
// to this EP4. The first 64 KiB hold one presence byte per source and row.
// Publish all flags, including zeros, before signaling readiness.
static_assert(width * rows <= local_rows * cols * sizeof(uint4));
static_assert(rows % 256 == 0);
__global__ void mark_present(Remote p, int rank, const int64_t* index) {
    int lane = rank % width, dst = blockIdx.y;
    auto* valid = reinterpret_cast<uint8_t*>(p.box[rank - lane + dst]) + lane * rows;
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    valid[row] = index[(dst * rows + row) * slots] >= 0;
}

template <bool sparse>
__device__ inline uint4* address(const Remote& p, int first, int src, int dst, int row) {
    constexpr int push = sparse ? 5 : 6;
    int band = row % bands;
    if (src == dst || band < push) return p.box[first + dst] + (src * rows + row) * cols;
    if (band >= push + relay) return p.box[first + src] + (dst * rows + row) * cols;
    // Give each directed nonlocal pair a private slot on every relay.
    int via = (src + dst + row / bands) % width;
    int slot = src * (width - 1) + dst - int(dst > src);
    int offset = slot * relay_rows + (band - push) * stripe_rows + row / (bands * width);
    return p.box[width - first + via] + (width * rows + offset) * cols;
}

template <bool sparse>
__global__ void collect(Remote p, int rank, const int64_t* index, const uint4* input, const uint16_t* dp,
                        uint16_t* packed) {
    int lane = rank % width, first = rank - lane;
    for (int pos = blockIdx.x; pos < width * rows; pos += gridDim.x) {
        int dest = (pos + lane) % width;
        int row = pos / width;
        int token = dest * rows + row;
        const auto* map = index + slots * token;
        if (sparse && map[0] < 0) {
            if (dp && threadIdx.x < slots) packed[token * slots + threadIdx.x] = 0;
            continue;
        }
        auto* slot = address<sparse>(p, first, lane, dest, row);
        // Match TE's local FP32 accumulation in expert order.
        float2 acc[4] = {};
#pragma unroll
        for (int j = 0; j < slots; ++j) {
            int target = map[j];
            if (target < 0) break;
            auto data = __builtin_bit_cast(Pack, input[target * cols + threadIdx.x]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                auto v = __bfloat1622float2(data.pair[k]);
                acc[k].x += v.x;
                acc[k].y += v.y;
            }
        }
        Pack result{};
#pragma unroll
        for (int k = 0; k < 4; ++k)
            result.pair[k] = static_cast<__mt_bfloat162_raw>(__floats2bfloat162_rn(acc[k].x, acc[k].y));
        slot[threadIdx.x] = __builtin_bit_cast(uint4, result);
        if (dp && threadIdx.x < slots) {
            int target = map[threadIdx.x];
            packed[token * slots + threadIdx.x] = target >= 0 ? dp[target] : 0;
        }
    }
}

template <bool sparse, bool join = false>
__global__ void final_sum(Remote p, int rank, const uint8_t* order, uint4* y, const uint8_t* valid, const uint4* grad = nullptr) {
    int dest = rank % width, first = rank - dest;
    for (int row = blockIdx.x; row < rows; row += gridDim.x) {
        int mask = order[row];
        Pack extra_grad;
        if constexpr (join) extra_grad = __builtin_bit_cast(Pack, grad[row * cols + threadIdx.x]);
        Pack data[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int src = (mask >> (2 * k)) & 3;
            // A missing source contributes positive zero at its original position.
            // Keep all three rounded BF16 additions, even on completely empty rows.
            uint4 value = {};
            if (!sparse || valid[src * rows + row])
                value = address<sparse>(p, first, src, dest, row)[threadIdx.x];
            data[k] = __builtin_bit_cast(Pack, value);
        }
        Pack result{};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            __mt_bfloat162 value = data[0].pair[k];
#pragma unroll
            for (int j = 1; j < 4; ++j) value = __hadd2(value, __mt_bfloat162(data[j].pair[k]));
            if constexpr (join) value = __hadd2(__mt_bfloat162(extra_grad.pair[k]), value);
            result.pair[k] = static_cast<__mt_bfloat162_raw>(value);
        }
        y[row * cols + threadIdx.x] = __builtin_bit_cast(uint4, result);
    }
}
}  // namespace

extern "C" int pushed_layout() {
#if OMNI_PUSH_ROWS
    return 1;
#else
    return 0;
#endif
}
extern "C" size_t handle_size() { return sizeof(musaIpcMemHandle_t); }
extern "C" const char* fanout_error(int code) {
    return code == bad ? "Invalid fanout device, shape, epoch or topology" : musaGetErrorString(musaError_t(code));
}
extern "C" int create_arena(State** state, int rank, int fold, void* handle) {
    int device = -1;
    TRY(musaGetDevice(&device));
    if (rank < 0 || rank >= cards || rank != device) return bad;
    auto* s = new (std::nothrow) State{};
    if (!s) return bad;
    *state = s;
    s->rank = rank;
    s->capacity = fold == -1 ? rows / 64 : rows + (fold ? extra : 0);
    auto& p = s->peers;
    TRY(musaMalloc(&p.box[rank], s->capacity * cols * sizeof(uint4) + sizeof(Signals)));
    p.flags[rank] = reinterpret_cast<Signals*>(p.box[rank] + s->capacity * cols);
    TRY(musaMemset(p.flags[rank], 0, sizeof(Signals)));
    TRY(musaDeviceSynchronize());
    musaIpcMemHandle_t token{};
    TRY(musaIpcGetMemHandle(&token, p.box[rank]));
    std::memcpy(handle, &token, sizeof(token));
    return 0;
}
extern "C" int connect_arena(State* s, const char* handles) {
    for (int i = 0; i < cards; ++i)
        if (i != s->rank) {
            int access = 0;
            TRY(musaDeviceCanAccessPeer(&access, s->rank, i));
            if (!access) return bad;
            musaIpcMemHandle_t token{};
            std::memcpy(&token, handles + i * sizeof(token), sizeof(token));
            void* ptr = nullptr;
            TRY(musaIpcOpenMemHandle(&ptr, token, musaIpcMemLazyEnablePeerAccess));
            s->peers.box[i] = static_cast<uint4*>(ptr);
            s->peers.flags[i] = reinterpret_cast<Signals*>(s->peers.box[i] + s->capacity * cols);
        }
    return 0;
}
template <int direct>
static int publish_impl(State* s, const uint4* input, musaStream_t stream) {
    if (!input || uintptr_t(input) % 16 || s->epoch == UINT32_MAX) return bad;
    if (s->epoch) wait_group<<<1, 1, 0, stream>>>(s->peers, s->rank, s->epoch, false);
    ++s->epoch;
    publish_rows<direct><<<dim3(64, 5), 256, 0, stream>>>(s->peers, s->rank, input);
    signal<<<1, 1, 0, stream>>>(&s->peers.flags[s->rank]->ready, s->epoch);
    return musaGetLastError();
}
extern "C" int publish(State* s, const uint4* input, musaStream_t stream) {
    return publish_impl<original_rows>(s, input, stream);
}
extern "C" int publish_local(State* s, const uint4* input, musaStream_t stream) {
#if OMNI_PUSH_ROWS
    if (!input || uintptr_t(input) % 16 || s->epoch == UINT32_MAX || s->capacity != rows + extra) return bad;
    if (s->epoch) wait_group<<<1, 1, 0, stream>>>(s->peers, s->rank, s->epoch, false);
    ++s->epoch;
    multi_publish<original_rows, pushed_rows><<<dim3(48, 8), cols, 0, stream>>>(s->peers, s->rank, input);
    TRY(musaGetLastError());
    signal<<<1, 1, 0, stream>>>(&s->peers.flags[s->rank]->ready, s->epoch);
    return musaGetLastError();
#else
    return publish_impl<local_rows>(s, input, stream);
#endif
}

template <int direct, bool read_local>
static int dispatch_rows(State* s, const int64_t* idx, const uint16_t* probs, uint4* y, uint16_t* out,
                         musaStream_t stream, const uint4* input) {
    int first = s->rank / width * width;
    if (probs)
        scatter<true, direct, read_local><<<480, cols, 0, stream>>>(
            s->peers, first, s->rank % width, idx, probs, y, out, input);
    else
        scatter<false, direct, read_local><<<480, cols, 0, stream>>>(
            s->peers, first, s->rank % width, idx, nullptr, y, out, input);
    return musaGetLastError();
}

template <int direct, bool read_local>
static int consume_impl(State* s, const int64_t* idx, const uint16_t* probs, uint4* y, uint16_t* out, int n,
                        musaStream_t stream, const uint4* input, uint4* ref, uint16_t* ref_p) {
    if (!s->epoch || !idx || n < 0 || n > rows * width * slots || (n && (!y || uintptr_t(y) % 16)) ||
        (n && probs && !out) || (read_local && (!input || uintptr_t(input) % 16)) ||
        (ref && (uintptr_t(ref) % 16 || (probs && !ref_p))))
        return bad;
    wait_group<<<1, 1, 0, stream>>>(s->peers, s->rank, s->epoch, true);
    if (n) {
        TRY((dispatch_rows<direct, read_local>(s, idx, probs, y, out, stream, input)));
        // The reference reads the published rows before any peer can reuse the buffer.
        if (ref) TRY((dispatch_rows<direct, false>(s, idx, probs, ref, ref_p, stream, nullptr)));
    }
    signal<<<1, 1, 0, stream>>>(&s->peers.flags[s->rank]->consumed, s->epoch);
    return musaGetLastError();
}

extern "C" int consume(State* s, const int64_t* idx, const uint16_t* probs, uint4* y, uint16_t* out, int n,
                       musaStream_t stream) {
    return consume_impl<original_rows, false>(s, idx, probs, y, out, n, stream, nullptr, nullptr, nullptr);
}
extern "C" int consume_local(State* s, const int64_t* idx, const uint16_t* probs, uint4* y, uint16_t* out, int n,
                             musaStream_t stream, const uint4* input, uint4* ref, uint16_t* ref_p) {
#if OMNI_PUSH_ROWS
    return consume_impl<original_rows, true>(s, idx, probs, y, out, n, stream, input, ref, ref_p);
#else
    return consume_impl<local_rows, true>(s, idx, probs, y, out, n, stream, input, ref, ref_p);
#endif
}
template <bool sparse>
static int fold_impl(State* s, const int64_t* idx, const uint4* x, const uint16_t* dp, uint16_t* packed,
                         const uint8_t* order, uint4* y, int n, musaStream_t stream) {
    if (s->capacity != rows + extra || !order || !idx || !y || n < 0 || n > rows * width * slots ||
        (n && (!x || uintptr_t(x) % 16)) || (dp && !packed) || s->epoch == UINT32_MAX)
        return bad;
    Remote p = s->peers;
    for (auto& ptr : p.box) ptr += rows * cols;
    if (s->epoch) wait_group<<<1, 1, 0, stream>>>(p, s->rank, s->epoch, false);
    ++s->epoch;
    if (sparse) {
        mark_present<<<dim3(rows / 256, width), 256, 0, stream>>>(s->peers, s->rank, idx);
        TRY(musaGetLastError());
    }
    collect<sparse><<<480, cols, 0, stream>>>(p, s->rank, idx, x, dp, packed);
    TRY(musaGetLastError());
    signal<<<1, 1, 0, stream>>>(&p.flags[s->rank]->ready, s->epoch);
    wait_group<<<1, 1, 0, stream>>>(p, s->rank, s->epoch, true);
    const auto* valid = reinterpret_cast<const uint8_t*>(s->peers.box[s->rank]);
    final_sum<sparse><<<480, cols, 0, stream>>>(p, s->rank, order, y, valid);
    TRY(musaGetLastError());
    signal<<<1, 1, 0, stream>>>(&p.flags[s->rank]->consumed, s->epoch);
    return musaGetLastError();
}
// Sparse reverse exchange. The router has its own packet arena. No waiting for
// remote writers until the stream has finished computing the router VJP.
#include "qwen_route_join.muh"
#include "qwen_sum_grid.muh"
#include "qwen_fold_residual.muh"

extern "C" int fold_rows(State* s, const int64_t* idx, const uint4* x, const uint16_t* dp, uint16_t* packed,
                         const uint8_t* order, uint4* y, int n, musaStream_t stream) {
    return fold_impl<false>(s, idx, x, dp, packed, order, y, n, stream);
}
extern "C" int fold_nonempty(State* s, const int64_t* idx, const uint4* x, const uint16_t* dp, uint16_t* packed,
                         const uint8_t* order, uint4* y, int n, musaStream_t stream) {
    return fold_impl<true>(s, idx, x, dp, packed, order, y, n, stream);
}
extern "C" int read_timeout(State* s, unsigned* epoch) {
    return musaMemcpy(epoch, &s->peers.flags[s->rank]->timeout, sizeof(*epoch), musaMemcpyDeviceToHost);
}
extern "C" int disconnect_arena(State* s) {
    for (int i = 0; i < cards; ++i)
        if (i != s->rank && s->peers.box[i]) {
            TRY(musaIpcCloseMemHandle(s->peers.box[i]));
            s->peers.box[i] = nullptr;
        }
    return 0;
}
extern "C" int release_arena(State* s) {
    TRY(musaFree(s->peers.box[s->rank]));
    delete s;
    return 0;
}

// The first 2 MiB of each rank's direct publication region are private
// to the corresponding EP4 group. Peer relays start at 28 or 32 MiB.
// Reuse this address range *between* activation and fold exchanges.
namespace {
constexpr int ag_words = rows * slots * sizeof(int32_t) / sizeof(uint4);
constexpr int rs_words = rows * slots * sizeof(uint16_t) / sizeof(uint4);
static_assert(ag_words * width <= local_rows * cols);
static_assert(rs_words * width <= local_rows * cols);

template<bool reduce>
__global__ void packet_send(Remote p, int rank, const uint4* input) {
    const int peer = blockIdx.y;
    const int n = reduce ? rs_words : ag_words;
    auto* dst = p.box[rank] + (reduce ? peer * n : 0);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        dst[i] = input[(reduce ? peer * n : 0) + i];
}

template<bool reduce>
__global__ void packet_receive(Remote p, int rank, uint4* output) {
    const int lane = rank % width;
    const int peer = blockIdx.y;
    const int n = reduce ? rs_words : ag_words;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        if constexpr (!reduce) {
            auto* src = p.box[rank - lane + peer];
            output[peer * n + i] = src[i];
        } else {
            // Each valid top-8 slot has exactly one owner. All other
            // contributors are +0. Keep the three BF16 additions for -0.
            Pack parts[width];
#pragma unroll
            for (int j = 0; j < width; ++j) {
                auto* src = p.box[rank - lane + j] + lane * n;
                parts[j] = __builtin_bit_cast(Pack, src[i]);
            }
            Pack result{};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                __mt_bfloat162 v = parts[0].pair[k];
#pragma unroll
                for (int j = 1; j < width; ++j) v = __hadd2(v, __mt_bfloat162(parts[j].pair[k]));
                result.pair[k] = static_cast<__mt_bfloat162_raw>(v);
            }
            output[i] = __builtin_bit_cast(uint4, result);
        }
    }
}

template<bool reduce>
int exchange_packets(State* s, const uint4* input, uint4* output, musaStream_t stream) {
    constexpr int blocks = 16;
    auto& p = s->peers;
    if (s->epoch) wait_group<<<1, 1, 0, stream>>>(p, s->rank, s->epoch, false);
    ++s->epoch;
    packet_send<reduce><<<dim3(blocks, reduce ? width : 1), 256, 0, stream>>>(
        p, s->rank, input);
    TRY(musaGetLastError());
    signal<<<1, 1, 0, stream>>>(&p.flags[s->rank]->ready, s->epoch);
    wait_group<<<1, 1, 0, stream>>>(p, s->rank, s->epoch, true);
    packet_receive<reduce><<<dim3(blocks, reduce ? 1 : width), 256, 0, stream>>>(p,s->rank,output);
    TRY(musaGetLastError());
    signal<<<1, 1, 0, stream>>>(&p.flags[s->rank]->consumed, s->epoch);
    return musaGetLastError();
}
}  // namespace

extern "C" int route_packets(State* s, const uint4* input, uint4* output, int reduce, musaStream_t stream) {
    if (s->capacity==rows/64 && reduce!=1) return bad;
    if (!input || !output || uintptr_t(input) % 16 || uintptr_t(output) % 16 || s->epoch == UINT32_MAX) return bad;
    if (reduce == 0) return exchange_packets<false>(s, input, output, stream);
    if (reduce == 1) return exchange_packets<true>(s, input, output, stream);
    return bad;
}
