#include "geometry.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
template <class T>
struct Device {
  T* p = nullptr;
  ~Device() {
    if (p) cudaFree(p);
  }
  bool allocate(std::size_t n) {
    return cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)) ==
           cudaSuccess;
  }
  bool upload(const T* v, std::size_t n) {
    return cudaMemcpy(p, v, n * sizeof(T), cudaMemcpyHostToDevice) ==
           cudaSuccess;
  }
  bool download(T* v, std::size_t n) {
    return cudaMemcpy(v, p, n * sizeof(T), cudaMemcpyDeviceToHost) ==
           cudaSuccess;
  }
};
bool budget(int device, std::size_t bytes) {
  std::size_t free = 0, total = 0;
  return device >= 0 && cudaSetDevice(device) == cudaSuccess &&
         cudaMemGetInfo(&free, &total) == cudaSuccess &&
         bytes <= std::min<std::size_t>(512ULL * 1024 * 1024, free / 4);
}
__global__ void pairs(const double* a, int w, int h, const int* offsets,
                      double* sums, std::uint64_t* counts) {
  __shared__ double s[256];
  __shared__ std::uint64_t n[256];
  const int lane = threadIdx.x, j = blockIdx.y;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * 256 + lane;
  double v = 0.;
  std::uint64_t count = 0;
  if (i < static_cast<std::size_t>(w) * h) {
    const int r = static_cast<int>(i / w), c = static_cast<int>(i % w),
              rr = r + offsets[2 * j], cc = c + offsets[2 * j + 1];
    if (rr >= 0 && rr < h && cc >= 0 && cc < w) {
      const double x = a[i], y = a[static_cast<std::size_t>(rr) * w + cc];
      if (isfinite(x) && isfinite(y)) {
        const double d = x - y;
        v = d * d;
        count = 1;
      }
    }
  }
  s[lane] = v;
  n[lane] = count;
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (lane < stride) {
      s[lane] += s[lane + stride];
      n[lane] += n[lane + stride];
    }
    __syncthreads();
  }
  if (lane == 0) {
    const auto t = static_cast<std::size_t>(j) * gridDim.x + blockIdx.x;
    sums[t] = s[0];
    counts[t] = n[0];
  }
}
__global__ void rgba(const double* a, std::size_t n, double lo, double hi,
                     int clip, const double* lut, int colors, double* out) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double x = a[i];
  int k = colors + 2;
  if (isfinite(x)) {
    const double u = hi == lo ? 0. : (x - lo) / (hi - lo);
    if (u < 0.)
      k = clip ? 0 : colors;
    else if (u > 1.)
      k = clip ? colors - 1 : colors + 1;
    else {
      k = static_cast<int>(u * colors);
      if (k >= colors) k = colors - 1;
    }
  }
  for (int c = 0; c < 4; ++c) out[4 * i + c] = lut[4 * k + c];
}
}
extern "C" GEOFATHOM_API int gf_figure_cuda_info(int device,
                                                 int* info) noexcept {
  if (!info || device < 0) return -1;
  cudaDeviceProp p{};
  if (cudaGetDeviceProperties(&p, device) != cudaSuccess ||
      cudaRuntimeGetVersion(info + 2) != cudaSuccess ||
      cudaDriverGetVersion(info + 3) != cudaSuccess)
    return -1;
  info[0] = p.major;
  info[1] = p.minor;
  return 0;
}
extern "C" GEOFATHOM_API int gf_figure_cuda_pairs(
    int device, const double* a, int w, int h, const int* offsets, int k,
    double* sums, std::uint64_t* counts) noexcept {
  if (!a || !offsets || !sums || !counts || w < 1 || h < 1 || k < 1 || k > 128)
    return -1;
  const auto n = static_cast<std::size_t>(w) * h;
  if (n > 4000000) return -1;
  for (int j = 0; j < 2 * k; ++j)
    if (offsets[j] < -4000000 || offsets[j] > 4000000) return -1;
  const auto blocks = (n + 255) / 256, total = blocks * k;
  if (!budget(device, n * 8 + 2 * k * sizeof(int) + 16 * total)) return -1;
  try {
    Device<double> da, ds;
    Device<int> shifts;
    Device<std::uint64_t> dn;
    if (!da.allocate(n) || !shifts.allocate(2 * k) || !ds.allocate(total) ||
        !dn.allocate(total) || !da.upload(a, n) ||
        !shifts.upload(offsets, 2 * k))
      return -1;
    pairs<<<dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(k)),
            256>>>(da.p, w, h, shifts.p, ds.p, dn.p);
    if (cudaGetLastError() != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess)
      return -1;
    std::vector<double> ss(total);
    std::vector<std::uint64_t> nn(total);
    if (!ds.download(ss.data(), total) || !dn.download(nn.data(), total))
      return -1;
    for (int j = 0; j < k; ++j) {
      double sum = 0., c = 0.;
      std::uint64_t count = 0;
      for (std::size_t i = 0; i < blocks; ++i) {
        auto t = j * blocks + i;
        const double y = ss[t] - c, next = sum + y;
        c = (next - sum) - y;
        sum = next;
        count += nn[t];
      }
      if (!std::isfinite(sum)) return -1;
      sums[j] = sum;
      counts[j] = count;
    }
    return 0;
  } catch (...) {
    return -1;
  }
}
extern "C" GEOFATHOM_API int gf_figure_cuda_rgba(int device, const double* a,
                                                 std::size_t n, double lo,
                                                 double hi, int clip,
                                                 const double* lut, int colors,
                                                 double* out) noexcept {
  if (!a || !lut || !out || !n || n > 4000000 || colors < 1 || colors > 65536 ||
      !std::isfinite(lo) || !std::isfinite(hi) || hi < lo ||
      !std::isfinite(hi - lo) || (clip != 0 && clip != 1))
    return -1;
  const auto l = static_cast<std::size_t>(colors + 3) * 4;
  if (!budget(device, 40 * n + 8 * l)) return -1;
  Device<double> da, dl, doo;
  if (!da.allocate(n) || !dl.allocate(l) || !doo.allocate(n * 4) ||
      !da.upload(a, n) || !dl.upload(lut, l))
    return -1;
  rgba<<<static_cast<unsigned>((n + 255) / 256), 256>>>(da.p, n, lo, hi, clip,
                                                        dl.p, colors, doo.p);
  if (cudaGetLastError() != cudaSuccess ||
      cudaDeviceSynchronize() != cudaSuccess || !doo.download(out, n * 4))
    return -1;
  return 0;
}
