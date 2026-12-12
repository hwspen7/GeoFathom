#include "geometry.h"
#include <cmath>
#include <limits>
#include <cstdint>
#include <algorithm>
int main(int argc, char**) {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double a[] = {1, 2, nan, 4, 8, 16};
  const int shifts[] = {0, 1, -1, 0, 0, 9};
  double sums[3];
  std::uint64_t counts[3];
  if (gf_figure_abi() != 1 ||
      gf_figure_pairs(a, 3, 2, shifts, 3, sums, counts) != 0)
    return 1;
  if (counts[0] != 3 || sums[0] != 81 || counts[1] != 2 || sums[1] != 45 ||
      counts[2] != 0)
    return 2;
  double stats[10];
  if (gf_figure_districts(a, 3, 2, 2, stats) != 0 || stats[0] != 4 ||
      stats[1] != 3.75 || stats[3] != 3 || stats[4] != 3.25 || stats[5] != 1 ||
      stats[6] != 16)
    return 3;
  double lut[20];
  for (int i = 0; i < 20; ++i) lut[i] = i;
  double pixels[] = {-1, 0, .499, .5, 1, 2, nan};
  double out[28];
  int expected[] = {2, 0, 0, 1, 1, 3, 4};
  if (gf_figure_rgba(pixels, 7, 0, 1, 0, lut, 2, out) != 0) return 4;
  for (int i = 0; i < 7; ++i)
    for (int j = 0; j < 4; ++j)
      if (out[4 * i + j] != lut[expected[i] * 4 + j]) return 5;
  if (gf_figure_rgba(pixels, 7, 1, 0, 0, lut, 2, out) != -1) return 6;
#ifdef GEOFATHOM_NATIVE_CUDA
  if (argc > 1) {
    int info[4];
    if (gf_figure_cuda_info(0, info) != 0) return 7;
    double other[3], colors[28];
    std::uint64_t ns[3];
    if (gf_figure_cuda_pairs(0, a, 3, 2, shifts, 3, other, ns) != 0 ||
        gf_figure_cuda_rgba(0, pixels, 7, 0, 1, 0, lut, 2, colors) != 0)
      return 8;
    for (int i = 0; i < 3; ++i)
      if (ns[i] != counts[i] || std::abs(other[i] - sums[i]) > 1e-12) return 9;
    if (!std::equal(out, out + 28, colors)) return 10;
  }
#else
  if (argc > 1) return 11;
#endif
  return 0;
}
