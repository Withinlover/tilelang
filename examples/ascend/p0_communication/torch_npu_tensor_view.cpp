// Optional launcher adapter. HCOMM, not PyTorch, owns the allocation.
#include <cstdint>
#include <torch/extension.h>
#include "torch_npu/csrc/aten/common/from_blob.h"

at::Tensor TensorFromAddress(uintptr_t address, const std::vector<int64_t> &shape,
                             const std::string &dtype, int device) {
  TORCH_CHECK(address != 0, "a non-null HCOMM pointer is required");
  at::ScalarType type;
  if (dtype == "int32") {
    type = at::kInt;
  } else if (dtype == "float32") {
    type = at::kFloat;
  } else {
    TORCH_CHECK(dtype == "uint64", "unexpected P0 dtype");
    type = at::kUInt64;
  }
  auto npu = at::Device(at::DeviceType::PrivateUse1, device);
  return at_npu::native::from_blob(reinterpret_cast<void *>(address), shape, npu,
                                   at::TensorOptions().device(npu).dtype(type));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("tensor_from_address", &TensorFromAddress);
}
