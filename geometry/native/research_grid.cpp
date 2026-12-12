#include "geometry.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

// One disjoint core per ordinal. The read window includes all finite support
// except at the actual outer study boundary. No resolution changes.
extern "C" GEOFATHOM_API int gf_research_tile_side(int halo,
                                                   std::size_t max_read_cells,
                                                   int preferred) noexcept {
  if (halo < 0 || halo > 64 || preferred < 1 || preferred > 4096 ||
      max_read_cells == 0 || max_read_cells > 100000000)
    return -1;
  auto side = static_cast<int>(std::sqrt(static_cast<double>(max_read_cells)));
  while (static_cast<std::size_t>(side) * side > max_read_cells) --side;
  return side > 2 * halo ? std::min(preferred, side - 2 * halo) : -1;
}

extern "C" GEOFATHOM_API int gf_research_tile_at(int width, int height,
                                                 int side, int halo,
                                                 std::size_t ordinal,
                                                 int* out) noexcept {
  if (!out || width < 1 || height < 1 || width > 20000 || height > 20000 ||
      side < 1 || side > 4096 || halo < 0 || halo > 64)
    return -1;
  const auto nx = (width + side - 1) / side, ny = (height + side - 1) / side;
  if (ordinal >= static_cast<std::size_t>(nx) * ny) return -1;
  const int x = static_cast<int>(ordinal % nx) * side;
  const int y = static_cast<int>(ordinal / nx) * side;
  const int w = std::min(side, width - x), h = std::min(side, height - y);
  const int left = std::max(0, x - halo), top = std::max(0, y - halo);
  const int right = std::min(width, x + w + halo),
            bottom = std::min(height, y + h + halo);
  out[0] = x;
  out[1] = y;
  out[2] = w;
  out[3] = h;
  out[4] = left;
  out[5] = top;
  out[6] = right - left;
  out[7] = bottom - top;
  return 1;
}

// Common support across every requested radius, with online population moments.
// The caller owns input/output buffers; no unbounded allocation in the ABI.
extern "C" GEOFATHOM_API int gf_research_multiscale_reduce(
    const double* z, const unsigned char* valid, int w, int h, int x, int y,
    int cw, int ch, const int* radii, int nr, std::size_t* count,
    double* stats) noexcept {
  if (!z || !valid || !radii || !count || !stats || w < 1 || h < 1 ||
      w > 4224 || h > 4224 || cw < 1 || ch < 1 || x < 0 || y < 0 ||
      x > w - cw || y > h - ch || nr < 2 || nr > 4)
    return -1;
  for (int k = 0; k < nr; ++k)
    if (radii[k] < 1 || radii[k] > 4 || (k && radii[k] <= radii[k - 1]))
      return -1;
  const int rmax = radii[nr - 1];
  *count = 0;
  std::fill(stats, stats + 3 * nr, 0.);
  for (int row = std::max(y, rmax); row < std::min(y + ch, h - rmax); ++row) {
    for (int col = std::max(x, rmax); col < std::min(x + cw, w - rmax); ++col) {
      bool good = true;
      for (int dy = -rmax; dy <= rmax && good; ++dy)
        for (int dx = -rmax; dx <= rmax; ++dx) {
          const auto i = static_cast<std::size_t>(row + dy) * w + col + dx;
          if (!valid[i] || !std::isfinite(z[i])) {
            good = false;
            break;
          }
        }
      if (!good) continue;
      const auto center = z[static_cast<std::size_t>(row) * w + col];
      ++*count;
      for (int k = 0; k < nr; ++k) {
        const int r = radii[k];
        double sum = 0., square = 0.;
        for (int dy = -r; dy <= r; ++dy)
          for (int dx = -r; dx <= r; ++dx) {
            const double d =
                z[static_cast<std::size_t>(row + dy) * w + col + dx] - center;
            sum += d;
            square += d * d;
          }
        const double tri = std::sqrt(square);
        const double tpi = -sum / ((2 * r + 1) * (2 * r + 1) - 1);
        auto* s = stats + 3 * k;
        const double n = static_cast<double>(*count);
        s[0] += (tri - s[0]) / n;
        const double delta = tpi - s[1];
        s[1] += delta / n;
        s[2] += delta * (tpi - s[1]);
        if (!std::isfinite(s[0]) || !std::isfinite(s[1]) ||
            !std::isfinite(s[2]))
          return -1;
      }
    }
  }
  return 1;
}

#include <limits>

// Compute only the output core. Read a one-cell halo for every neighborhood.
// Output is five contiguous core-sized fields: slope, aspect, TRI, TPI, Laplacian.
extern "C" GEOFATHOM_API int gf_research_morphology_tile(
    const double* z, const unsigned char* valid, int w, int h, int x, int y,
    int cw, int ch, double dx, double dy, int method, double* output) noexcept {
  if (!z || !valid || !output || w < 1 || h < 1 || w > 4224 || h > 4224 ||
      cw < 1 || ch < 1 || x < 0 || y < 0 || x > w - cw || y > h - ch ||
      !std::isfinite(dx) || !std::isfinite(dy) || dx <= 0 || dy <= 0 ||
      (method != 0 && method != 1))
    return -1;
  const auto n = static_cast<std::size_t>(cw) * ch;
  std::fill(output, output + 5 * n, std::numeric_limits<double>::quiet_NaN());
  constexpr double degrees = 180.0 / 3.1415926535897932384626433832795;
  int count = 0;
  for (int row = std::max(y, 1); row < std::min(y + ch, h - 1); ++row) {
    for (int col = std::max(x, 1); col < std::min(x + cw, w - 1); ++col) {
      double a[9];
      bool good = true;
      for (int r = -1; r <= 1; ++r)
        for (int c = -1; c <= 1; ++c) {
          auto k = static_cast<std::size_t>(row + r) * w + col + c;
          a[(r + 1) * 3 + c + 1] = z[k];
          if (!valid[k] || !std::isfinite(z[k])) good = false;
        }
      if (!good) continue;
      const auto i = static_cast<std::size_t>(row - y) * cw + col - x;
      const double east =
          method == 0
              ? ((a[2] - a[0]) + 2 * (a[5] - a[3]) + (a[8] - a[6])) / (8 * dx)
              : (a[5] - a[3]) / (2 * dx);
      const double south =
          method == 0
              ? ((a[6] - a[0]) + 2 * (a[7] - a[1]) + (a[8] - a[2])) / (8 * dy)
              : (a[7] - a[1]) / (2 * dy);
      const double gradient = std::hypot(east, south);
      double sum = 0, squares = 0;
      for (double v : a) {
        const double d = v - a[4];
        sum += d;
        squares += d * d;
      }
      const double lap = ((a[3] - a[4]) + (a[5] - a[4])) / (dx * dx) +
                         ((a[1] - a[4]) + (a[7] - a[4])) / (dy * dy);
      output[i] = std::atan(gradient) * degrees;
      if (gradient > 1e-12) {
        double bearing = std::atan2(-east, south) * degrees;
        if (bearing < 0) bearing += 360.;
        if (bearing >= 360.) bearing = 0.;
        output[n + i] = bearing;
      }
      output[2 * n + i] = std::sqrt(squares);
      output[3 * n + i] = -sum / 8;
      output[4 * n + i] = lap;
      if (!std::isfinite(output[i]) || !std::isfinite(output[2 * n + i]) ||
          !std::isfinite(output[3 * n + i]) || !std::isfinite(lap))
        return -1;
      ++count;
    }
  }
  return count;
}
