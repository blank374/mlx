// Copyright © 2026 Apple Inc.

#include "mlx/backend/cuda/device.h"

#include <cub/detail/launcher/cuda_runtime.cuh>
#include <cub/device/dispatch/dispatch_radix_sort.cuh>
#include <cuda/cmath>
#include <type_traits>

namespace mlx::core::cu {
namespace {

struct RowOffsets {
  int64_t row;
  int64_t width;

  __host__ __device__ int64_t operator[](int64_t i) const {
    return (row + i) * width;
  }

  __host__ __device__ RowOffsets& operator+=(int64_t n) {
    row += n;
    return *this;
  }
};

struct RadixLauncher {
  CommandEncoder& encoder;
  const array& out;
  const array* alternate;
  dim3 grid;
  dim3 block;
  uint32_t smem;

  template <typename F, typename... Args>
  cudaError_t doit(F kernel, Args... args) const {
    // Each pass depends on the last writer of the result buffers.
    encoder.set_output_array(out);
    if (alternate) {
      encoder.set_output_array(*alternate);
    }
    encoder.add_kernel_node_ex(kernel, grid, block, {}, smem, args...);
    return cudaSuccess;
  }
};

struct RadixLauncherFactory : cub::detail::TripleChevronFactory {
  CommandEncoder& encoder;
  const array& out;
  const array* alternate;

  RadixLauncher operator()(dim3 grid, dim3 block, size_t smem, cudaStream_t)
      const {
    return {encoder, out, alternate, grid, block, static_cast<uint32_t>(smem)};
  }
};

template <typename Value>
void dispatch_radix(
    CommandEncoder& encoder,
    const array& out,
    const array* alternate,
    cub::DoubleBuffer<uint32_t>& keys,
    cub::DoubleBuffer<Value>& values) {
  // CUB 3.1.3 exposes the launcher factory only in the dispatch layer.
  constexpr auto order = cub::SortOrder::Ascending;
  using Policy = cub::detail::radix::policy_hub<uint32_t, Value, int>;
  using Decomposer = cub::detail::identity_decomposer_t;
  using Source = cub::detail::radix_sort::DeviceSegmentedRadixSortKernelSource<
      typename Policy::MaxPolicy,
      order,
      uint32_t,
      Value,
      RowOffsets,
      RowOffsets,
      int,
      Decomposer>;
  using Dispatch = cub::DispatchSegmentedRadixSort<
      order,
      uint32_t,
      Value,
      RowOffsets,
      RowOffsets,
      int,
      Policy,
      Decomposer,
      Source,
      RadixLauncherFactory>;

  int width = out.shape(-1);
  size_t bytes = 0;
  auto dispatch = [&](void* workspace) {
    return Dispatch::Dispatch(
        workspace,
        bytes,
        keys,
        values,
        out.size(),
        out.size() / width,
        RowOffsets{0, width},
        RowOffsets{1, width},
        0,
        32,
        /* is_overwrite_okay = */ alternate != nullptr,
        encoder.stream(),
        Source{},
        RadixLauncherFactory{{}, encoder, out, alternate});
  };
  CHECK_CUDA_ERROR(dispatch(nullptr));
  CHECK_CUDA_ERROR(dispatch(allocate_workspace(encoder, bytes)));
}

template <typename T>
__global__ void prepare_argsort(
    const T* in,
    uint32_t* keys,
    uint32_t* indices,
    int width,
    size_t size) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size) {
    return;
  }
  if constexpr (std::is_same_v<T, float>) {
    // Equal keys keep all NaNs and both signs of zero in input order.
    uint32_t bits = __float_as_uint(in[i]);
    uint32_t mag = bits & 0x7fffffff;
    if (mag > 0x7f800000) {
      keys[i] = UINT32_MAX;
    } else if (mag == 0) {
      keys[i] = 0x80000000u;
    } else {
      keys[i] = (bits >> 31) ? ~bits : bits ^ 0x80000000u;
    }
  } else {
    keys[i] = in[i];
  }
  indices[i] = i % width;
}

void radix_argsort(CommandEncoder& encoder, const array& in, array& out) {
  auto temporary = [&]() {
    return array(malloc_async(out.nbytes(), encoder), out.shape(), uint32);
  };
  auto k0 = temporary();
  auto k1 = temporary();
  auto indices = temporary();
  encoder.add_temporary(k0);
  encoder.add_temporary(k1);
  encoder.set_output_array(out);
  auto prepare = [&]<typename T>(const T* data) {
    encoder.add_kernel_node(
        prepare_argsort<T>,
        cuda::ceil_div(out.size(), 256),
        256,
        data,
        gpu_ptr<uint32_t>(k0),
        gpu_ptr<uint32_t>(out),
        in.shape(-1),
        in.size());
  };
  if (in.dtype() == float32) {
    prepare(gpu_ptr<float>(in));
  } else {
    prepare(gpu_ptr<uint32_t>(in));
  }

  cub::DoubleBuffer<uint32_t> keys(
      gpu_ptr<uint32_t>(k0), gpu_ptr<uint32_t>(k1));
  cub::DoubleBuffer<uint32_t> values(
      gpu_ptr<uint32_t>(out), gpu_ptr<uint32_t>(indices));
  dispatch_radix(encoder, out, &indices, keys, values);
  if (values.selector) {
    encoder.add_temporary(out);
    out.copy_shared_buffer(indices);
  } else {
    encoder.add_temporary(indices);
  }
}

} // namespace

bool try_radix_sort(
    CommandEncoder& encoder,
    const array& in,
    array& out,
    bool argsort) {
  if (in.dtype() != uint32 && !(argsort && in.dtype() == float32)) {
    return false;
  }

  int width = in.shape(-1);
  // A nearly empty second merge tile is expensive. Long key-only
  // sorts also benefit from avoiding the global merge passes.
  size_t rows = in.size() / width;
  bool partial_tile = width > 4096 && width <= 4608 && rows >= 128;
  bool long_keys = !argsort && width >= 65536 && rows >= 32;
  if (!partial_tile && !long_keys) {
    return false;
  }
  // The non-overwriting key path needs an aligned workspace of input size.
  if (!argsort && in.nbytes() > INT32_MAX - 511) {
    return false;
  }
  int sm_count;
  CHECK_CUDA_ERROR(cudaDeviceGetAttribute(
      &sm_count,
      cudaDevAttrMultiProcessorCount,
      encoder.device().cuda_device()));
  if (rows < sm_count) {
    return false;
  }

  out.set_data(malloc_async(out.nbytes(), encoder));
  encoder.set_input_array(in);
  if (argsort) {
    radix_argsort(encoder, in, out);
  } else {
    cub::DoubleBuffer<uint32_t> keys(
        const_cast<uint32_t*>(gpu_ptr<uint32_t>(in)), gpu_ptr<uint32_t>(out));
    cub::DoubleBuffer<cub::NullType> values;
    dispatch_radix(encoder, out, nullptr, keys, values);
  }
  return true;
}

} // namespace mlx::core::cu
