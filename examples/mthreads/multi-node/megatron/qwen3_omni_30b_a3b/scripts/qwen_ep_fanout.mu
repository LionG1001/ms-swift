// Two independent EP4 groups share eight links' endpoints. A GPU owns the first
// half of its arena. The other group uses the second half as passive storage.
#include <musa_runtime.h>

#include <cstdint>
#include <cstring>
#include <musa/atomic>
#include <new>

namespace {
constexpr int cards = 8, width = 4, rows = 16384, cols = 256, slots = 8;
constexpr int direct = rows / 2, stripe = direct / width;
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
    unsigned epoch;
    Remote peers;
};
#define TRY(call)                                      \
    do {                                               \
        auto status = (call);                          \
        if (status != musaSuccess) return int(status); \
    } while (0)

__global__ void publish_rows(Remote p, int rank, const uint4* x) {
    int lane = rank % width;
    int peer = blockIdx.y;
    int count = peer == width ? direct : stripe;
    const uint4* src = x;
    uint4* dst = p.box[rank];
    if (peer != width) {
        src += (direct + ((peer + lane) % width) * stripe) * cols;
        dst = p.box[width - (rank - lane) + peer] + (direct + lane * stripe) * cols;
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count * cols; i += gridDim.x * blockDim.x)
        dst[i] = src[i];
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

template <bool with_probs>
__global__ void scatter(Remote p, int first, int lane, const int64_t* index, const uint16_t* probs, uint4* y,
                        uint16_t* out) {
    for (int pos = blockIdx.x; pos < width * rows; pos += gridDim.x) {
        int src = (pos + lane) % width;
        // Interleave the 16 equal row stripes across the grid, only changing CTA order.
        int ordinal = pos / width;
        int row = (ordinal % 16) * (rows / 16) + ordinal / 16;
        int token = src * rows + row;
        const auto* dst = index + slots * token;
        if (dst[0] < 0) continue;
        const uint4* x;
        if (row < direct)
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
}  // namespace

extern "C" size_t handle_size() { return sizeof(musaIpcMemHandle_t); }
extern "C" const char* fanout_error(int code) {
    return code == bad ? "Invalid fanout device, shape, epoch or topology" : musaGetErrorString(musaError_t(code));
}
extern "C" int create_arena(State** state, int rank, void* handle) {
    int device = -1;
    TRY(musaGetDevice(&device));
    if (rank < 0 || rank >= cards || rank != device) return bad;
    auto* s = new (std::nothrow) State{};
    if (!s) return bad;
    *state = s;
    s->rank = rank;
    auto& p = s->peers;
    TRY(musaMalloc(&p.box[rank], rows * cols * sizeof(uint4) + sizeof(Signals)));
    p.flags[rank] = reinterpret_cast<Signals*>(p.box[rank] + rows * cols);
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
            s->peers.flags[i] = reinterpret_cast<Signals*>(s->peers.box[i] + rows * cols);
        }
    return 0;
}
extern "C" int publish(State* s, const uint4* input, musaStream_t stream) {
    if (!input || uintptr_t(input) % 16 || s->epoch == UINT32_MAX) return bad;
    if (s->epoch) wait_group<<<1, 1, 0, stream>>>(s->peers, s->rank, s->epoch, false);
    ++s->epoch;
    publish_rows<<<dim3(64, 5), 256, 0, stream>>>(s->peers, s->rank, input);
    signal<<<1, 1, 0, stream>>>(&s->peers.flags[s->rank]->ready, s->epoch);
    return musaGetLastError();
}
extern "C" int consume(State* s, const int64_t* idx, const uint16_t* probs, uint4* y, uint16_t* out, int n,
                       musaStream_t stream) {
    if (!s->epoch || !idx || n < 0 || n > rows * width * slots || (n && (!y || uintptr_t(y) % 16)) ||
        (n && probs && !out))
        return bad;
    int first = s->rank / width * width;
    wait_group<<<1, 1, 0, stream>>>(s->peers, s->rank, s->epoch, true);
    if (n) {
        if (probs)
            scatter<true><<<480, cols, 0, stream>>>(s->peers, first, s->rank % width, idx, probs, y, out);
        else
            scatter<false><<<480, cols, 0, stream>>>(s->peers, first, s->rank % width, idx, probs, y, out);
        TRY(musaGetLastError());
    }
    signal<<<1, 1, 0, stream>>>(&s->peers.flags[s->rank]->consumed, s->epoch);
    return musaGetLastError();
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
