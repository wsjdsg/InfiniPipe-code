#include <torch/extension.h>

torch::Tensor fused_rope_forward_cuda(const torch::Tensor& input, const torch::Tensor& freqs);
torch::Tensor fused_rope_backward_cuda(const torch::Tensor& grad_output,
                                       const torch::Tensor& freqs);

namespace {

void check_inputs(const torch::Tensor& input, const torch::Tensor& freqs) {
  TORCH_CHECK(input.is_cuda(), "fused_rope expects CUDA input");
  TORCH_CHECK(freqs.is_cuda(), "fused_rope expects CUDA freqs");
  TORCH_CHECK(input.dim() == 3, "fused_rope expects thd input with shape [token, head, dim]");
  TORCH_CHECK(freqs.dim() == 3, "fused_rope expects freqs with shape [token, 1, dim]");
  TORCH_CHECK(freqs.size(1) == 1, "fused_rope expects freqs with shape [token, 1, dim]");
  TORCH_CHECK(freqs.size(0) == input.size(0),
              "fused_rope freqs length must match token count");
  TORCH_CHECK(input.scalar_type() == torch::kHalf || input.scalar_type() == torch::kBFloat16,
              "fused_rope only supports fp16 and bf16 inputs");
  TORCH_CHECK(freqs.scalar_type() == torch::kFloat32, "fused_rope expects float32 freqs");
  TORCH_CHECK(freqs.size(2) % 2 == 0, "fused_rope expects an even rotary dimension");
}

}  // namespace

torch::Tensor fused_rope_forward(const torch::Tensor& input, const torch::Tensor& freqs) {
  check_inputs(input, freqs);
  return fused_rope_forward_cuda(input, freqs);
}

torch::Tensor fused_rope_backward(const torch::Tensor& grad_output, const torch::Tensor& freqs) {
  check_inputs(grad_output, freqs);
  return fused_rope_backward_cuda(grad_output, freqs);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_rope_forward", &fused_rope_forward, "Fused RoPE forward", py::arg("input"),
        py::arg("freqs"));
  m.def("fused_rope_backward", &fused_rope_backward, "Fused RoPE backward",
        py::arg("grad_output"), py::arg("freqs"));
}
