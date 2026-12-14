// XLA FFI handler that launches a CUDA kernel (a CUfunction loaded elsewhere,
// for example from an NVRTC cubin) on the stream XLA gives it. This lets a
// kernel run inside jax.jit and jax.vmap as an ordinary XLA custom call.
//
// The handler uses only the stable C API of xla/ffi/api/c_api.h, so one
// source builds against every JAX that ships it. The CUDA driver functions it
// needs are looked up in the already loaded libcuda, so the build needs
// neither cuda.h nor libcuda.
//
// Kernel parameters, packed in one blob (CU_LAUNCH_PARAM_BUFFER_POINTER):
//   a device pointer for each operand, in order; then one for each result;
//   then the int32 values of attribute "scalars". A by-value struct of
//   pointers has the same layout as the flat pointers.
//
// Batching (vmap): attribute "ranks" gives the rank of each buffer without
// batch dimensions (operands, then results). Extra leading dimensions are
// batch dimensions. The kernel is launched once per batch element, with every
// pointer moved to that element. An operand whose leading dimension has size
// 1, or that has no batch dimension, is not moved.
//
// Attributes. Integers are int64; strings carry comma-separated integers.
//   function      CUfunction address (required)
//   gx, gy, gz    grid size, blocks (default 1)
//   bx, by, bz    block size, threads (default 1)
//   smem          dynamic shared memory per block, bytes (default 0)
//   smem_operand  index of an int32 operand that holds a count, or -1 (the
//                 default). With it the handler reads the count of each
//                 batch element back from the device and launches that
//                 element with max(count * smem_per_count, smem_floor)
//                 bytes, at most smem. A kernel that stages only the table
//                 rows a call uses then gets blocks no larger than those
//                 rows need, and more of them run at once.
//   smem_per_count, smem_floor  bytes, see smem_operand (default 0)
//   zero_outputs  1 to set every result to zero bytes before the launch
//   scalars       int32 kernel parameters after the pointers (string)
//   ranks         unbatched rank of each buffer, operands then results
//                 (string, required)
//   session       ignored; differs between processes, so that a compiled
//                 program cached on disk is never reused with the function
//                 address of another process
//
// Reading a count back waits for the stream, so the handler must not be
// recorded in a command buffer (a CUDA graph), which would keep one size
// for every call: its metadata declares no trait, and must stay so.
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

#include "xla/ffi/api/c_api.h"

namespace {

// CUDA driver types and constants, as declared in cuda.h (a stable ABI).
using CUresult = int;
using CUstream = void*;
using CUfunction = void*;
using CUdeviceptr = unsigned long long;  // NOLINT(runtime/int)
constexpr CUresult kCudaSuccess = 0;
void* const kLaunchParamEnd = nullptr;
void* const kLaunchParamBufferPointer = reinterpret_cast<void*>(1);
void* const kLaunchParamBufferSize = reinterpret_cast<void*>(2);

constexpr size_t kPointerBytes = sizeof(uint64_t);
constexpr size_t kScalarBytes = sizeof(int32_t);
constexpr int kDecimal = 10;
// Largest grid, block or shared-memory size cuLaunchKernel takes (unsigned).
constexpr int64_t kMaxLaunchValue = UINT32_MAX;
constexpr const char* kDriverLibrary = "libcuda.so.1";

struct Driver {
  CUresult (*launch)(CUfunction, unsigned, unsigned, unsigned, unsigned,
                     unsigned, unsigned, unsigned, CUstream, void**,
                     void**) = nullptr;
  CUresult (*memset_async)(CUdeviceptr, unsigned char, size_t,
                           CUstream) = nullptr;
  CUresult (*stream_synchronize)(CUstream) = nullptr;
  CUresult (*copy_to_host_async)(void*, CUdeviceptr, size_t,
                                 CUstream) = nullptr;
  CUresult (*error_string)(CUresult, const char**) = nullptr;
  std::string error;  // empty when all functions were found
};

Driver LoadDriver() {
  Driver d;
  void* lib = dlopen(kDriverLibrary, RTLD_NOW);
  if (lib == nullptr) {
    d.error = std::string("cannot load ") + kDriverLibrary;
    return d;
  }
  const char* missing = nullptr;
  auto find = [&](auto* slot, const char* name) {
    *slot = reinterpret_cast<std::remove_reference_t<decltype(*slot)>>(
        dlsym(lib, name));
    if (*slot == nullptr && missing == nullptr) missing = name;
  };
  find(&d.launch, "cuLaunchKernel");
  find(&d.memset_async, "cuMemsetD8Async");
  find(&d.stream_synchronize, "cuStreamSynchronize");
  find(&d.copy_to_host_async, "cuMemcpyDtoHAsync_v2");
  find(&d.error_string, "cuGetErrorString");
  if (missing != nullptr) {
    d.error = std::string(kDriverLibrary) + " lacks " + missing +
              ", which the launcher uses; update the NVIDIA driver";
  }
  return d;
}

const Driver& GetDriver() {
  static const Driver driver = LoadDriver();
  return driver;
}

struct Failure {
  XLA_FFI_Error_Code code;
  std::string message;
};

XLA_FFI_Error* MakeError(const XLA_FFI_Api* api, const Failure& failure) {
  XLA_FFI_Error_Create_Args args{};
  args.struct_size = XLA_FFI_Error_Create_Args_STRUCT_SIZE;
  args.message = failure.message.c_str();
  args.errc = failure.code;
  return api->XLA_FFI_Error_Create(&args);
}

XLA_FFI_Error* Invalid(const XLA_FFI_Api* api, const std::string& message) {
  return MakeError(api, {XLA_FFI_Error_Code_INVALID_ARGUMENT,
                         "striker ffi_launch: " + message});
}

XLA_FFI_Error* CudaError(const XLA_FFI_Api* api, CUresult result,
                         const char* what) {
  const char* text = nullptr;
  GetDriver().error_string(result, &text);
  return MakeError(api, {XLA_FFI_Error_Code_INTERNAL,
                         std::string("striker ffi_launch: ") + what + ": " +
                             (text != nullptr ? text : "unknown error")});
}

struct Attrs {
  int64_t function = 0;
  int64_t smem = 0;
  int64_t smem_operand = -1;
  int64_t smem_per_count = 0;
  int64_t smem_floor = 0;
  int64_t zero_outputs = 0;
  int64_t grid[3] = {1, 1, 1};
  int64_t block[3] = {1, 1, 1};
  std::vector<int32_t> scalars;
  std::vector<int64_t> ranks;
  bool has_function = false;
  bool has_ranks = false;
};

// Parses comma-separated decimal integers; false on any other text.
bool ParseInts(const std::string& text, std::vector<int64_t>* values) {
  const char* p = text.c_str();
  while (*p != '\0') {
    char* end = nullptr;
    const int64_t v = std::strtoll(p, &end, kDecimal);
    if (end == p || (*end != ',' && *end != '\0')) return false;
    values->push_back(v);
    p = (*end == ',') ? end + 1 : end;
  }
  return true;
}

// Stores an integer attribute; false if the name is not one of them.
bool SetInteger(const std::string& name, int64_t v, Attrs* a) {
  if (name == "function") {
    a->function = v;
    a->has_function = true;
  } else if (name == "smem") {
    a->smem = v;
  } else if (name == "smem_operand") {
    a->smem_operand = v;
  } else if (name == "smem_per_count") {
    a->smem_per_count = v;
  } else if (name == "smem_floor") {
    a->smem_floor = v;
  } else if (name == "zero_outputs") {
    a->zero_outputs = v;
  } else if (name == "gx") {
    a->grid[0] = v;
  } else if (name == "gy") {
    a->grid[1] = v;
  } else if (name == "gz") {
    a->grid[2] = v;
  } else if (name == "bx") {
    a->block[0] = v;
  } else if (name == "by") {
    a->block[1] = v;
  } else if (name == "bz") {
    a->block[2] = v;
  } else if (name == "session") {
    return true;
  } else {
    return false;
  }
  return true;
}

// cuLaunchKernel takes unsigned 32-bit grid, block and shared-memory sizes.
bool CheckLaunchShape(const Attrs& a, std::string* bad) {
  const char* names[] = {"gx", "gy", "gz", "bx", "by", "bz"};
  const int64_t sizes[] = {a.grid[0],  a.grid[1],  a.grid[2],
                           a.block[0], a.block[1], a.block[2]};
  for (int i = 0; i < 6; ++i) {
    if (sizes[i] < 1 || sizes[i] > kMaxLaunchValue) {
      *bad = std::string(names[i]) + " is " + std::to_string(sizes[i]) +
             ", outside [1, " + std::to_string(kMaxLaunchValue) + "]";
      return false;
    }
  }
  if (a.smem < 0 || a.smem > kMaxLaunchValue) {
    *bad = "smem is " + std::to_string(a.smem) + ", outside [0, " +
           std::to_string(kMaxLaunchValue) + "]";
    return false;
  }
  if (a.smem_per_count < 0 || a.smem_per_count > kMaxLaunchValue ||
      a.smem_floor < 0 || a.smem_floor > kMaxLaunchValue) {
    *bad = "smem_per_count is " + std::to_string(a.smem_per_count) +
           " and smem_floor is " + std::to_string(a.smem_floor) +
           ": both must be in [0, " + std::to_string(kMaxLaunchValue) + "]";
    return false;
  }
  if (a.smem_operand < -1) {
    *bad = "smem_operand is " + std::to_string(a.smem_operand) +
           ", must be an operand's index or -1";
    return false;
  }
  return true;
}

// Returns false and sets *bad if an attribute is unknown or has a wrong type,
// or a launch size does not fit cuLaunchKernel.
bool ReadAttrs(const XLA_FFI_Attrs& in, Attrs* a, std::string* bad) {
  for (int64_t i = 0; i < in.size; ++i) {
    const XLA_FFI_ByteSpan* n = in.names[i];
    const std::string name(n->ptr, n->len);
    if (in.types[i] == XLA_FFI_AttrType_STRING) {
      const auto* s = static_cast<const XLA_FFI_ByteSpan*>(in.attrs[i]);
      const std::string text(s->ptr, s->len);
      std::vector<int64_t> v;
      if (!ParseInts(text, &v)) {
        *bad = "attribute " + name + " is not comma-separated integers: '" +
               text + "'";
        return false;
      }
      if (name == "scalars") {
        for (int64_t x : v) {
          if (x < INT32_MIN || x > INT32_MAX) {
            *bad = "scalar " + std::to_string(x) + " does not fit in int32";
            return false;
          }
          a->scalars.push_back(static_cast<int32_t>(x));
        }
      } else if (name == "ranks") {
        for (int64_t x : v) {
          if (x < 0) {
            *bad = "rank " + std::to_string(x) + " is negative";
            return false;
          }
        }
        a->ranks = v;
        a->has_ranks = true;
      } else {
        *bad = "unknown string attribute " + name;
        return false;
      }
      continue;
    }
    if (in.types[i] != XLA_FFI_AttrType_SCALAR) {
      *bad = "attribute " + name + " is not an integer or a string";
      return false;
    }
    const auto* sc = static_cast<const XLA_FFI_Scalar*>(in.attrs[i]);
    if (sc->dtype != XLA_FFI_DataType_S64) {
      *bad = "attribute " + name + " must be int64 (dtype code " +
             std::to_string(sc->dtype) + ")";
      return false;
    }
    if (!SetInteger(name, *static_cast<const int64_t*>(sc->value), a)) {
      *bad = "unknown attribute " + name;
      return false;
    }
  }
  return CheckLaunchShape(*a, bad);
}

// Bytes per element, 0 for a type the launcher does not handle.
int64_t ElementBytes(XLA_FFI_DataType t) {
  switch (t) {
    case XLA_FFI_DataType_PRED:
    case XLA_FFI_DataType_S8:
    case XLA_FFI_DataType_U8:
      return 1;
    case XLA_FFI_DataType_F16:
    case XLA_FFI_DataType_BF16:
      return 2;
    case XLA_FFI_DataType_S32:
    case XLA_FFI_DataType_U32:
    case XLA_FFI_DataType_F32:
      return 4;
    case XLA_FFI_DataType_F64:
    case XLA_FFI_DataType_S64:
    case XLA_FFI_DataType_U64:
      return 8;
    default:
      return 0;
  }
}

// Byte stride of every batch dimension of every buffer: the pointer of batch
// element (i_0, ..., i_{m-1}) is data + sum_j i_j * strides[buffer][j].
// `lead` holds the batch dimensions (the first result's). Returns false and
// sets *bad if a buffer's batch dimensions do not fit them.
bool BatchStrides(const std::vector<XLA_FFI_Buffer*>& bufs,
                  const std::vector<int64_t>& ranks, int64_t m,
                  const int64_t* lead,
                  std::vector<std::vector<int64_t>>* strides,
                  std::string* bad) {
  for (size_t i = 0; i < bufs.size(); ++i) {
    const XLA_FFI_Buffer* b = bufs[i];
    const std::string who = "buffer " + std::to_string(i);
    const int64_t batch_dims = b->rank - ranks[i];
    const int64_t elem = ElementBytes(b->dtype);
    if (elem == 0) {
      *bad = who + " has an unsupported dtype (code " +
             std::to_string(b->dtype) + ")";
      return false;
    }
    if (batch_dims < 0 || (batch_dims != 0 && batch_dims != m)) {
      *bad = who + " has " + std::to_string(batch_dims) +
             " batch dimensions, the first result has " + std::to_string(m);
      return false;
    }
    std::vector<int64_t> stride(m, 0);
    if (batch_dims == m) {
      int64_t run = elem;
      for (int64_t d = b->rank - 1; d >= m; --d) run *= b->dims[d];
      for (int64_t j = m - 1; j >= 0; --j) {
        if (b->dims[j] == lead[j]) {
          stride[j] = run;
        } else if (b->dims[j] != 1) {
          *bad = who + " batch dimension " + std::to_string(j) + " is " +
                 std::to_string(b->dims[j]) + ", expected 1 or " +
                 std::to_string(lead[j]);
          return false;
        }
        run *= b->dims[j];
      }
    }
    strides->push_back(stride);
  }
  return true;
}

// Offset of batch element `index` in a buffer with these strides, bytes.
uint64_t ElementOffset(const std::vector<int64_t>& stride,
                       const std::vector<int64_t>& index) {
  int64_t offset = 0;
  for (size_t j = 0; j < index.size(); ++j) offset += index[j] * stride[j];
  return static_cast<uint64_t>(offset);
}

// Moves `index` to the next batch element (an odometer over the dims).
void NextElement(const int64_t* dims, std::vector<int64_t>* index) {
  for (int64_t j = static_cast<int64_t>(index->size()) - 1; j >= 0; --j) {
    if (++(*index)[j] < dims[j]) break;
    (*index)[j] = 0;
  }
}

// Reads the int32 count of every batch element from the device. The copies
// run on XLA's stream, after the work that made the counts, and the wait
// ends when they are done. Returns kCudaSuccess or the failing call's code,
// with its name in *what.
CUresult ReadCounts(const Driver& driver, CUstream stream,
                    const XLA_FFI_Buffer* buffer,
                    const std::vector<int64_t>& stride, const int64_t* dims,
                    std::vector<int32_t>* counts, const char** what) {
  std::vector<int64_t> index(stride.size(), 0);
  for (int32_t& count : *counts) {
    const CUresult r = driver.copy_to_host_async(
        &count,
        reinterpret_cast<CUdeviceptr>(buffer->data) +
            ElementOffset(stride, index),
        sizeof(count), stream);
    if (r != kCudaSuccess) {
      // The copies already queued write into counts: wait for them.
      driver.stream_synchronize(stream);
      *what = "cuMemcpyDtoHAsync";
      return r;
    }
    NextElement(dims, &index);
  }
  // A failure here is usually an earlier kernel's (the stream's errors are
  // sticky).
  *what = "cuStreamSynchronize (an earlier operation on the stream may "
          "have failed)";
  return driver.stream_synchronize(stream);
}

}  // namespace

// Read top to bottom: the metadata call, the argument checks, the counts
// that size each launch's shared memory, zeroing the outputs, then the
// launch loop over the batch.
// size-limit-ok: one FFI handler; most of its branches are error returns.
extern "C" XLA_FFI_Error* LaunchKernel(XLA_FFI_CallFrame* frame) {
  const XLA_FFI_Api* api = frame->api;
  // XLA calls a handler once at registration to read its API version.
  if (frame->extension_start != nullptr &&
      frame->extension_start->type == XLA_FFI_Extension_Metadata) {
    auto* ext =
        reinterpret_cast<XLA_FFI_Metadata_Extension*>(frame->extension_start);
    ext->metadata->api_version.major_version = XLA_FFI_API_MAJOR;
    ext->metadata->api_version.minor_version = XLA_FFI_API_MINOR;
    // Not XLA_FFI_HANDLER_TRAITS_COMMAND_BUFFER_COMPATIBLE: see the top.
    ext->metadata->traits = 0;
    return nullptr;
  }
  const Driver& driver = GetDriver();
  if (!driver.error.empty()) return Invalid(api, driver.error);

  Attrs a;
  std::string bad;
  if (!ReadAttrs(frame->attrs, &a, &bad)) return Invalid(api, bad);
  if (!a.has_function || !a.has_ranks) {
    return Invalid(api, "attributes function and ranks are required");
  }
  if (frame->rets.size < 1) return Invalid(api, "needs at least one result");

  std::vector<XLA_FFI_Buffer*> bufs;
  for (int64_t i = 0; i < frame->args.size; ++i) {
    if (frame->args.types[i] != XLA_FFI_ArgType_BUFFER) {
      return Invalid(api, "operand " + std::to_string(i) +
                              " is not a buffer (argument type " +
                              std::to_string(frame->args.types[i]) + ")");
    }
    bufs.push_back(static_cast<XLA_FFI_Buffer*>(frame->args.args[i]));
  }
  const size_t n_operands = bufs.size();
  for (int64_t i = 0; i < frame->rets.size; ++i) {
    bufs.push_back(static_cast<XLA_FFI_Buffer*>(frame->rets.rets[i]));
  }
  if (a.ranks.size() != bufs.size()) {
    return Invalid(api, "ranks has " + std::to_string(a.ranks.size()) +
                            " entries for " + std::to_string(bufs.size()) +
                            " buffers");
  }

  XLA_FFI_Stream_Get_Args stream_args{};
  stream_args.struct_size = XLA_FFI_Stream_Get_Args_STRUCT_SIZE;
  stream_args.ctx = frame->ctx;
  if (XLA_FFI_Error* e = api->XLA_FFI_Stream_Get(&stream_args)) return e;
  CUstream stream = reinterpret_cast<CUstream>(stream_args.stream);

  // The first result fixes the batch dimensions.
  const XLA_FFI_Buffer* first = bufs[n_operands];
  const int64_t m = first->rank - a.ranks[n_operands];
  if (m < 0) {
    return Invalid(api, "the first result has fewer dimensions than its rank");
  }
  std::vector<std::vector<int64_t>> strides;
  if (!BatchStrides(bufs, a.ranks, m, first->dims, &strides, &bad)) {
    return Invalid(api, bad);
  }
  int64_t batch = 1;
  for (int64_t j = 0; j < m; ++j) batch *= first->dims[j];

  // Shared memory of each element's launch: the attribute, or with a count
  // operand what that element's count needs, if less.
  std::vector<unsigned> smem(batch, static_cast<unsigned>(a.smem));
  if (a.smem_operand >= 0 && batch > 0) {
    if (a.smem_operand >= static_cast<int64_t>(n_operands)) {
      return Invalid(api, "smem_operand " + std::to_string(a.smem_operand) +
                              " is not an operand");
    }
    const XLA_FFI_Buffer* holder = bufs[a.smem_operand];
    int64_t elements = 1;
    for (int64_t d = 0; d < holder->rank; ++d) elements *= holder->dims[d];
    if (holder->dtype != XLA_FFI_DataType_S32 || elements < 1) {
      return Invalid(api, "smem_operand " + std::to_string(a.smem_operand) +
                              " is not an int32 operand with a value");
    }
    std::vector<int32_t> counts(batch, 0);
    const char* what = nullptr;
    const CUresult r = ReadCounts(driver, stream, holder,
                                  strides[a.smem_operand], first->dims,
                                  &counts, &what);
    if (r != kCudaSuccess) return CudaError(api, r, what);
    for (int64_t element = 0; element < batch; ++element) {
      int64_t bytes =
          (counts[element] > 0 ? counts[element] : 0) * a.smem_per_count;
      if (bytes < a.smem_floor) bytes = a.smem_floor;
      if (bytes < a.smem) smem[element] = static_cast<unsigned>(bytes);
    }
  }

  if (a.zero_outputs != 0) {
    for (size_t i = n_operands; i < bufs.size(); ++i) {
      int64_t bytes = ElementBytes(bufs[i]->dtype);
      for (int64_t d = 0; d < bufs[i]->rank; ++d) bytes *= bufs[i]->dims[d];
      if (bytes == 0) continue;
      CUresult r = driver.memset_async(
          reinterpret_cast<CUdeviceptr>(bufs[i]->data), 0,
          static_cast<size_t>(bytes), stream);
      if (r != kCudaSuccess) return CudaError(api, r, "cuMemsetD8Async");
    }
  }

  // The parameter blob is rewritten for each batch element.
  const size_t n_pointers = bufs.size();
  std::vector<unsigned char> blob(kPointerBytes * n_pointers +
                                  kScalarBytes * a.scalars.size());
  if (!a.scalars.empty()) {
    std::memcpy(blob.data() + kPointerBytes * n_pointers, a.scalars.data(),
                kScalarBytes * a.scalars.size());
  }
  size_t blob_size = blob.size();
  void* extra[] = {kLaunchParamBufferPointer, blob.data(),
                   kLaunchParamBufferSize,    &blob_size,
                   kLaunchParamEnd};

  std::vector<int64_t> index(m, 0);
  for (int64_t element = 0; element < batch; ++element) {
    for (size_t i = 0; i < n_pointers; ++i) {
      const uint64_t p = reinterpret_cast<uint64_t>(bufs[i]->data) +
                         ElementOffset(strides[i], index);
      std::memcpy(blob.data() + kPointerBytes * i, &p, kPointerBytes);
    }
    CUresult r = driver.launch(
        reinterpret_cast<CUfunction>(a.function),
        static_cast<unsigned>(a.grid[0]), static_cast<unsigned>(a.grid[1]),
        static_cast<unsigned>(a.grid[2]), static_cast<unsigned>(a.block[0]),
        static_cast<unsigned>(a.block[1]), static_cast<unsigned>(a.block[2]),
        smem[element], stream, nullptr, extra);
    if (r != kCudaSuccess) return CudaError(api, r, "cuLaunchKernel");
    NextElement(first->dims, &index);
  }
  return nullptr;
}
