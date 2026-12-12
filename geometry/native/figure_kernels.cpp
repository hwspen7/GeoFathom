#include "geometry.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace {
constexpr std::size_t cap = 4000000;
bool grid_ok(int w, int h) noexcept {
  return w > 0 && h > 0 && static_cast<std::size_t>(w) * h <= cap;
}
double quantile(const std::vector<double>& v, double p) {
  const double t = p * (v.size() - 1);
  const auto i = static_cast<std::size_t>(t);
  return v[i] + (v[std::min(i + 1, v.size() - 1)] - v[i]) * (t - i);
}
}
extern "C" GEOFATHOM_API int gf_figure_abi() noexcept { return 1; }
extern "C" GEOFATHOM_API int gf_figure_pairs(const double* a, int w, int h,
                                             const int* offsets, int k,
                                             double* sums,
                                             std::uint64_t* counts) noexcept {
  if (!a || !offsets || !sums || !counts || !grid_ok(w, h) || k < 1 || k > 128)
    return -1;
  for (int j = 0; j < k; ++j) {
    const int dr = offsets[2 * j], dc = offsets[2 * j + 1];
    if (dr < -4000000 || dr > 4000000 || dc < -4000000 || dc > 4000000)
      return -1;
    double sum = 0., correction = 0.;
    std::uint64_t n = 0;
    for (int r = std::max(0, -dr); r < std::min(h, h - dr); ++r)
      for (int col = std::max(0, -dc); col < std::min(w, w - dc); ++col) {
        const double x = a[static_cast<std::size_t>(r) * w + col];
        const double y = a[static_cast<std::size_t>(r + dr) * w + col + dc];
        if (!std::isfinite(x) || !std::isfinite(y)) continue;
        const double d = x - y, t = d * d - correction, next = sum + t;
        correction = (next - sum) - t;
        sum = next;
        ++n;
      }
    if (!std::isfinite(sum)) return -1;
    sums[j] = sum;
    counts[j] = n;
  }
  return 0;
}
// Output per district: count, mean, population variance, median, IQR.
// All finite cells belong to exactly one disjoint native district.
extern "C" GEOFATHOM_API int gf_figure_districts(const double* a, int w, int h,
                                                 int side,
                                                 double* stats) noexcept {
  if (!a || !stats || !grid_ok(w, h) || side < 1 || side > 4096) return -1;
  try {
    std::vector<double> v;
    v.reserve(std::min(cap, static_cast<std::size_t>(side) * side));
    const int nx = (w + side - 1) / side;
    for (int y = 0; y < h; y += side)
      for (int x = 0; x < w; x += side) {
        v.clear();
        double m = 0., m2 = 0.;
        for (int r = y; r < std::min(h, y + side); ++r)
          for (int col = x; col < std::min(w, x + side); ++col) {
            const double z = a[static_cast<std::size_t>(r) * w + col];
            if (!std::isfinite(z)) continue;
            v.push_back(z);
            const double delta = z - m;
            m += delta / v.size();
            m2 += delta * (z - m);
          }
        auto* out =
            stats + 5 * (static_cast<std::size_t>(y / side) * nx + x / side);
        if (v.empty()) {
          out[0] = 0;
          std::fill(out + 1, out + 5, std::numeric_limits<double>::quiet_NaN());
          continue;
        }
        std::sort(v.begin(), v.end());
        out[0] = static_cast<double>(v.size());
        out[1] = m;
        out[2] = std::max(0., m2 / v.size());
        out[3] = quantile(v, .5);
        out[4] = quantile(v, .75) - quantile(v, .25);
        for (int i = 1; i < 5; ++i)
          if (!std::isfinite(out[i])) return -1;
      }
    return 0;
  } catch (...) {
    return -1;
  }
}
// Matplotlib-compatible linear normalization and explicit RGBA lookup.
// LUT contains N ordinary colors, then under, over and masked colors.
extern "C" GEOFATHOM_API int gf_figure_rgba(const double* a, std::size_t n,
                                            double lo, double hi, int clip,
                                            const double* lut, int colors,
                                            double* out) noexcept {
  if (!a || !lut || !out || !n || n > cap || colors < 1 || colors > 65536 ||
      !std::isfinite(lo) || !std::isfinite(hi) || hi < lo ||
      !std::isfinite(hi - lo) || (clip != 0 && clip != 1))
    return -1;
  for (std::size_t i = 0; i < n; ++i) {
    const double x = a[i];
    int k = colors + 2;
    if (std::isfinite(x)) {
      const double u = hi == lo ? 0. : (x - lo) / (hi - lo);
      if (u < 0.)
        k = clip ? 0 : colors;
      else if (u > 1.)
        k = clip ? colors - 1 : colors + 1;
      else
        k = std::min(colors - 1, static_cast<int>(u * colors));
    }
    std::copy_n(lut + 4 * k, 4, out + 4 * i);
  }
  return 0;
}
