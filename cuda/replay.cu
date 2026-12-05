#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>

namespace {
constexpr unsigned Threads = 128;
constexpr unsigned MaxWidth = 64;
constexpr unsigned MaxLayers = 8;
using Clock = std::chrono::steady_clock;

uint64_t ns_since(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

struct Row {
    double features[9];
    uint64_t last_access, last_subtree_access, rank;
};

struct Update {
    uint64_t slot;
    Row row;
};

struct Timing {
    uint64_t upload_bytes, download_bytes, pack_ns, wait_ns;
    double upload_ms, kernel_ms, download_ms;
};

struct Model {
    unsigned count;
    unsigned widths[MaxLayers];
    unsigned relu[MaxLayers];
    double* values;
};

struct Winner {
    uint64_t key, rank;
};

__device__ Winner minimum(Winner a, Winner b) {
    return (a.key < b.key || (a.key == b.key && a.rank < b.rank)) ? a : b;
}

__device__ Winner reduce(Winner value) {
    __shared__ Winner scratch[Threads];
    auto i = threadIdx.x;
    scratch[i] = value;
    __syncthreads();
    for (unsigned step = Threads / 2; step; step /= 2) {
        if (i < step) {
            scratch[i] = minimum(scratch[i], scratch[i + step]);
        }
        __syncthreads();
    }
    return scratch[0];
}

__device__ Winner score(const Row& row, uint64_t event, Model model) {
    double input[MaxWidth], output[MaxWidth];
    const double* values = model.values;
    for (unsigned i = 0; i < 9; ++i) {
        double value = row.features[i];
        if (i == 1) value = 100.0 / (100.0 + double(event - row.last_access));
        if (i == 8) value = 100.0 / (100.0 + double(event - row.last_subtree_access));
        input[i] = (value - values[i]) / values[9 + i];
    }
    values += 18;
    unsigned inputs = 9;
    for (unsigned layer = 0; layer < model.count; ++layer) {
        unsigned outputs = model.widths[layer];
        for (unsigned j = 0; j < outputs; ++j) {
            double x = *values++;
            for (unsigned i = 0; i < inputs; ++i) {
                x += input[i] * (*values++);
            }
            output[j] = model.relu[layer] ? fmax(x, 0.0) : x;
        }
        for (unsigned j = 0; j < outputs; ++j) input[j] = output[j];
        inputs = outputs;
    }
    // IEEE total order, matching Rust f64::total_cmp.
    uint64_t bits = __double_as_longlong(input[0]);
    return {bits ^ ((bits >> 63) ? UINT64_MAX : (uint64_t(1) << 63)), row.rank};
}

__global__ void scatter(Row* rows, const Update* updates, unsigned count) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) rows[updates[i].slot] = updates[i].row;
}

__global__ void score_blocks(const Row* rows, unsigned count, uint64_t event, Model model, Winner* blocks) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    Winner current = i < count ? score(rows[i], event, model) : Winner{UINT64_MAX, UINT64_MAX};
    Winner winner = reduce(current);
    if (threadIdx.x == 0) blocks[blockIdx.x] = winner;
}

__global__ void select_victim(const Winner* blocks, unsigned count, uint64_t* result) {
    Winner current{UINT64_MAX, UINT64_MAX};
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        current = minimum(current, blocks[i]);
    }
    Winner winner = reduce(current);
    if (threadIdx.x == 0) *result = winner.rank;
}

#define CUDA_TRY(expression) do { auto error = (expression); if (error != cudaSuccess) return error; } while (0)

template <typename T, bool Pinned = false>
struct Buffer {
    T* data = nullptr;
    size_t capacity = 0;

    void release() {
        if (!data) return;
        if constexpr (Pinned) cudaFreeHost(data);
        else cudaFree(data);
        data = nullptr;
    }

    ~Buffer() { release(); }

    size_t bytes() const { return capacity * sizeof(T); }

    size_t required_capacity(size_t size) const {
        if (size <= capacity) return capacity;
        auto next = capacity ? capacity * 2 : 256;
        while (next < size) next *= 2;
        return next;
    }

    bool plan(size_t size, uint64_t budget, uint64_t& live, uint64_t& peak) const {
        if (size <= capacity) return true;
        uint64_t replacement = required_capacity(size) * sizeof(T);
        // Growth allocates the replacement before freeing the old buffer.
        if (replacement > budget - live) return false;
        if (live + replacement > peak) peak = live + replacement;
        live += replacement - bytes();
        return true;
    }

    cudaError_t reserve(size_t size, size_t keep = 0) {
        if (size <= capacity) return cudaSuccess;
        Buffer replacement;
        replacement.capacity = required_capacity(size);
        if constexpr (Pinned) {
            CUDA_TRY(cudaMallocHost(&replacement.data, replacement.capacity * sizeof(T)));
        } else {
            CUDA_TRY(cudaMalloc(&replacement.data, replacement.capacity * sizeof(T)));
            if (keep) CUDA_TRY(cudaMemcpy(replacement.data, data, keep * sizeof(T), cudaMemcpyDeviceToDevice));
        }
        release();
        data = replacement.data;
        capacity = replacement.capacity;
        replacement.data = nullptr;
        return cudaSuccess;
    }
};

struct Replay {
    Buffer<Row> rows;
    Buffer<Update> updates;
    Buffer<Winner> blocks;
    Buffer<double> weights;
    Buffer<uint64_t> result;
    Buffer<uint64_t, true> host_result;
    Buffer<Row, true> host_rows;
    Buffer<Update, true> host_updates;
    size_t previous_count = 0;
    uint64_t device_budget = UINT64_MAX;
    uint64_t device_peak = 0;
    Model model{};
    cudaStream_t stream = nullptr;
    cudaEvent_t events[4]{};

    ~Replay() {
        if (stream) cudaStreamSynchronize(stream);
        for (auto event : events) if (event) cudaEventDestroy(event);
        if (stream) cudaStreamDestroy(stream);
    }
};
} // namespace

extern "C" int tvc_cuda_create(
    const double* weights, size_t size, const unsigned* widths,
    const unsigned* relu, unsigned layers, uint64_t budget, void** out
) {
    std::unique_ptr<Replay> replay(new (std::nothrow) Replay);
    if (!replay) return cudaErrorMemoryAllocation;
    replay->device_budget = budget;
    uint64_t live = 0;
    if (!replay->weights.plan(size, budget, live, replay->device_peak)
        || !replay->result.plan(1, budget, live, replay->device_peak)) return -1;
    CUDA_TRY(cudaStreamCreateWithFlags(&replay->stream, cudaStreamNonBlocking));
    for (auto& event : replay->events) CUDA_TRY(cudaEventCreate(&event));
    CUDA_TRY(replay->weights.reserve(size));
    CUDA_TRY(replay->result.reserve(1));
    CUDA_TRY(replay->host_result.reserve(1));
    CUDA_TRY(cudaMemcpy(replay->weights.data, weights, size * sizeof(double), cudaMemcpyHostToDevice));
    replay->model.count = layers;
    replay->model.values = replay->weights.data;
    std::memcpy(replay->model.widths, widths, layers * sizeof(unsigned));
    std::memcpy(replay->model.relu, relu, layers * sizeof(unsigned));
    *out = replay.release();
    return cudaSuccess;
}

extern "C" int tvc_cuda_choose(
    void* context, const Row* rows, unsigned count, const Update* updates,
    unsigned update_count, bool resident, uint64_t event, uint64_t* rank, Timing* timing
) {
    auto& replay = *static_cast<Replay*>(context);
    auto started = Clock::now();
    unsigned blocks = (count - 1) / Threads + 1;
    uint64_t live = replay.rows.bytes() + replay.blocks.bytes() + replay.updates.bytes()
        + replay.weights.bytes() + replay.result.bytes();
    auto peak = replay.device_peak;
    if (!replay.rows.plan(count, replay.device_budget, live, peak)
        || !replay.blocks.plan(blocks, replay.device_budget, live, peak)
        || (resident && !replay.updates.plan(update_count, replay.device_budget, live, peak))) return -1;
    CUDA_TRY(replay.rows.reserve(count, resident ? replay.previous_count : 0));
    CUDA_TRY(replay.blocks.reserve(blocks));

    size_t bytes = 0;
    if (resident) {
        CUDA_TRY(replay.updates.reserve(update_count));
        CUDA_TRY(replay.host_updates.reserve(update_count));
        bytes = update_count * sizeof(Update);
        if (bytes) std::memcpy(replay.host_updates.data, updates, bytes);
    } else {
        CUDA_TRY(replay.host_rows.reserve(count));
        bytes = count * sizeof(Row);
        std::memcpy(replay.host_rows.data, rows, bytes);
    }
    replay.device_peak = peak;
    timing->pack_ns = ns_since(started);
    timing->upload_bytes = bytes;
    timing->download_bytes = sizeof(*rank);

    auto stream = replay.stream;
    CUDA_TRY(cudaEventRecord(replay.events[0], stream));
    if (resident && bytes) {
        CUDA_TRY(cudaMemcpyAsync(replay.updates.data, replay.host_updates.data, bytes, cudaMemcpyHostToDevice, stream));
    } else if (!resident) {
        CUDA_TRY(cudaMemcpyAsync(replay.rows.data, replay.host_rows.data, bytes, cudaMemcpyHostToDevice, stream));
    }
    CUDA_TRY(cudaEventRecord(replay.events[1], stream));
    if (resident && update_count) {
        scatter<<<(update_count - 1) / Threads + 1, Threads, 0, stream>>>(replay.rows.data, replay.updates.data, update_count);
        CUDA_TRY(cudaGetLastError());
    }
    score_blocks<<<blocks, Threads, 0, stream>>>(replay.rows.data, count, event, replay.model, replay.blocks.data);
    CUDA_TRY(cudaGetLastError());
    select_victim<<<1, Threads, 0, stream>>>(replay.blocks.data, blocks, replay.result.data);
    CUDA_TRY(cudaGetLastError());
    CUDA_TRY(cudaEventRecord(replay.events[2], stream));
    CUDA_TRY(cudaMemcpyAsync(replay.host_result.data, replay.result.data, sizeof(*rank), cudaMemcpyDeviceToHost, stream));
    CUDA_TRY(cudaEventRecord(replay.events[3], stream));
    auto waiting = Clock::now();
    CUDA_TRY(cudaStreamSynchronize(stream));
    timing->wait_ns = ns_since(waiting);
    float upload, kernel, download;
    CUDA_TRY(cudaEventElapsedTime(&upload, replay.events[0], replay.events[1]));
    CUDA_TRY(cudaEventElapsedTime(&kernel, replay.events[1], replay.events[2]));
    CUDA_TRY(cudaEventElapsedTime(&download, replay.events[2], replay.events[3]));
    timing->upload_ms = upload;
    timing->kernel_ms = kernel;
    timing->download_ms = download;
    replay.previous_count = count;
    *rank = *replay.host_result.data;
    return cudaSuccess;
}

extern "C" const char* tvc_cuda_error(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}

extern "C" uint64_t tvc_cuda_device_peak(void* context) {
    return static_cast<Replay*>(context)->device_peak;
}

extern "C" void tvc_cuda_destroy(void* context) {
    delete static_cast<Replay*>(context);
}
