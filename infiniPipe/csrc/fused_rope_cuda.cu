#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

namespace {

constexpr int kThreadsPerWarp = 32;

template <typename scalar_t>
__device__ void fused_rope_block_forward(const scalar_t* src, const float* freqs, scalar_t* dst,
                                         int s_id, int offset, int h, int d, int rotary_dim) {
  extern __shared__ float shared_mem_cos_sin[];
  float* shared_mem_cos = shared_mem_cos_sin;
  float* shared_mem_sin = shared_mem_cos_sin + rotary_dim;
  int tid = threadIdx.x * blockDim.y + threadIdx.y;
  for (int i = tid; i < rotary_dim; i += blockDim.x * blockDim.y) {
    sincosf(freqs[s_id * rotary_dim + i], &shared_mem_sin[i], &shared_mem_cos[i]);
  }
  __syncthreads();

  for (int h_id = threadIdx.y; h_id < h; h_id += blockDim.y) {
    for (int d_id = threadIdx.x; d_id < rotary_dim; d_id += blockDim.x) {
      const int idx = offset + h_id * d + d_id;
      const int pair_idx = (d_id < rotary_dim / 2) ? d_id + rotary_dim / 2 : d_id - rotary_dim / 2;
      const scalar_t value = src[idx];
      const scalar_t cos_value = static_cast<scalar_t>(shared_mem_cos[d_id]);
      const scalar_t sin_value = static_cast<scalar_t>(shared_mem_sin[d_id]);
      const scalar_t rotated =
          (d_id < rotary_dim / 2) ? static_cast<scalar_t>(-static_cast<float>(src[offset + h_id * d + pair_idx]))
                                  : src[offset + h_id * d + pair_idx];
      dst[idx] = value * cos_value + rotated * sin_value;
    }
  }

  if (d > rotary_dim) {
    for (int d_id = rotary_dim + threadIdx.x; d_id < d; d_id += blockDim.x) {
      for (int h_id = threadIdx.y; h_id < h; h_id += blockDim.y) {
        const int idx = offset + h_id * d + d_id;
        dst[idx] = src[idx];
      }
    }
  }
}

template <typename scalar_t>
__device__ void fused_rope_block_backward(const scalar_t* src, const float* freqs, scalar_t* dst,
                                          int s_id, int offset, int h, int d, int rotary_dim) {
  extern __shared__ float shared_mem_cos_sin[];
  float* shared_mem_cos = shared_mem_cos_sin;
  float* shared_mem_sin = shared_mem_cos_sin + rotary_dim;
  int tid = threadIdx.x * blockDim.y + threadIdx.y;
  for (int i = tid; i < rotary_dim; i += blockDim.x * blockDim.y) {
    sincosf(freqs[s_id * rotary_dim + i], &shared_mem_sin[i], &shared_mem_cos[i]);
  }
  __syncthreads();

  for (int h_id = threadIdx.y; h_id < h; h_id += blockDim.y) {
    for (int d_id = threadIdx.x; d_id < rotary_dim; d_id += blockDim.x) {
      const int idx = offset + h_id * d + d_id;
      const int pair_idx = (d_id < rotary_dim / 2) ? d_id + rotary_dim / 2 : d_id - rotary_dim / 2;
      const scalar_t value = src[idx];
      const scalar_t cos_value = static_cast<scalar_t>(shared_mem_cos[d_id]);
      const scalar_t sin_value = static_cast<scalar_t>(shared_mem_sin[d_id]);
      const scalar_t rotated =
          (d_id < rotary_dim / 2) ? src[offset + h_id * d + pair_idx]
                                  : static_cast<scalar_t>(-static_cast<float>(src[offset + h_id * d + pair_idx]));
      dst[idx] = value * cos_value + rotated * sin_value;
    }
  }

  if (d > rotary_dim) {
    for (int d_id = rotary_dim + threadIdx.x; d_id < d; d_id += blockDim.x) {
      for (int h_id = threadIdx.y; h_id < h; h_id += blockDim.y) {
        const int idx = offset + h_id * d + d_id;
        dst[idx] = src[idx];
      }
    }
  }
}

template <typename scalar_t>
__global__ void fused_rope_forward_thd_kernel(const scalar_t* src, const float* freqs,
                                              scalar_t* dst, int h, int d, int rotary_dim) {
  const int token_idx = blockIdx.x;
  const int offset = token_idx * h * d;
  fused_rope_block_forward(src, freqs, dst, token_idx, offset, h, d, rotary_dim);
}

template <typename scalar_t>
__global__ void fused_rope_backward_thd_kernel(const scalar_t* src, const float* freqs,
                                               scalar_t* dst, int h, int d, int rotary_dim) {
  const int token_idx = blockIdx.x;
  const int offset = token_idx * h * d;
  fused_rope_block_backward(src, freqs, dst, token_idx, offset, h, d, rotary_dim);
}

template <typename scalar_t>
torch::Tensor fused_rope_impl(const torch::Tensor& input, const torch::Tensor& freqs,
                              bool backward) {
  auto input_contig = input.contiguous();
  auto output = torch::empty_like(input_contig);
  const int token_count = static_cast<int>(input_contig.size(0));
  const int h = static_cast<int>(input_contig.size(1));
  const int d = static_cast<int>(input_contig.size(2));
  const int rotary_dim = static_cast<int>(freqs.size(2));
  int warps_per_block = h < 16 ? 4 : 8;
  dim3 blocks(token_count);
  dim3 threads(kThreadsPerWarp, warps_per_block);
  const int shared_mem_size = 2 * rotary_dim * sizeof(float);
  auto stream = at::cuda::getCurrentCUDAStream(input.device().index()).stream();

  if (backward) {
    fused_rope_backward_thd_kernel<<<blocks, threads, shared_mem_size, stream>>>(
        reinterpret_cast<const scalar_t*>(input_contig.data_ptr()), freqs.data_ptr<float>(),
        reinterpret_cast<scalar_t*>(output.data_ptr()), h, d, rotary_dim);
  } else {
    fused_rope_forward_thd_kernel<<<blocks, threads, shared_mem_size, stream>>>(
        reinterpret_cast<const scalar_t*>(input_contig.data_ptr()), freqs.data_ptr<float>(),
        reinterpret_cast<scalar_t*>(output.data_ptr()), h, d, rotary_dim);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
}

}  // namespace

torch::Tensor fused_rope_forward_cuda(const torch::Tensor& input, const torch::Tensor& freqs) {
  return AT_DISPATCH_SWITCH(
      input.scalar_type(), "fused_rope_forward",
      AT_DISPATCH_CASE(
          at::ScalarType::Half,
          [&] {
            using scalar_t = c10::Half;
            return fused_rope_impl<scalar_t>(input, freqs, false);
          })
          AT_DISPATCH_CASE(
              at::ScalarType::BFloat16,
              [&] {
                using scalar_t = c10::BFloat16;
                return fused_rope_impl<scalar_t>(input, freqs, false);
              }));
}

torch::Tensor fused_rope_backward_cuda(const torch::Tensor& grad_output, const torch::Tensor& freqs) {
  return AT_DISPATCH_SWITCH(
      grad_output.scalar_type(), "fused_rope_backward",
      AT_DISPATCH_CASE(
          at::ScalarType::Half,
          [&] {
            using scalar_t = c10::Half;
            return fused_rope_impl<scalar_t>(grad_output, freqs, true);
          })
          AT_DISPATCH_CASE(
              at::ScalarType::BFloat16,
              [&] {
                using scalar_t = c10::BFloat16;
                return fused_rope_impl<scalar_t>(grad_output, freqs, true);
              }));
}
