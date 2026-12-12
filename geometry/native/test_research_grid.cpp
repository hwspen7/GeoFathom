#include "geometry.h"
#include <cmath>
#include <vector>
#include <cstddef>

int main() {
  const int width = 67, height = 49, radii[] = {1, 2, 4};
  const int side = gf_research_tile_side(4, 256, 512);
  if (side != 8 || gf_research_tile_side(4, 64, 512) != -1) return 1;
  std::vector<double> z(width * height);
  std::vector<unsigned char> valid(z.size(), 1), seen(z.size(), 0);
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) z[y * width + x] = 2 * x + 3 * y;
  valid[12 * width + 18] = 0;
  std::size_t whole = 0;
  double ref[9];
  if (gf_research_multiscale_reduce(z.data(), valid.data(), width, height, 0, 0,
                                    width, height, radii, 3, &whole, ref) != 1)
    return 2;
  std::size_t total = 0;
  double sum[3] = {};
  const int nx = (width + side - 1) / side, ny = (height + side - 1) / side;
  for (int i = 0; i < nx * ny; ++i) {
    int t[8];
    if (gf_research_tile_at(width, height, side, 4, i, t) != 1 ||
        t[6] * t[7] > 256)
      return 3;
    std::vector<double> a(t[6] * t[7]);
    std::vector<unsigned char> mask(a.size());
    for (int y = 0; y < t[7]; ++y)
      for (int x = 0; x < t[6]; ++x) {
        int j = (t[5] + y) * width + t[4] + x;
        a[y * t[6] + x] = z[j];
        mask[y * t[6] + x] = valid[j];
      }
    for (int y = t[1]; y < t[1] + t[3]; ++y)
      for (int x = t[0]; x < t[0] + t[2]; ++x)
        if (++seen[y * width + x] != 1) return 4;
    std::size_t n = 0;
    double stats[9];
    if (gf_research_multiscale_reduce(a.data(), mask.data(), t[6], t[7],
                                      t[0] - t[4], t[1] - t[5], t[2], t[3],
                                      radii, 3, &n, stats) != 1)
      return 5;
    total += n;
    for (int k = 0; k < 3; ++k) {
      sum[k] += stats[3 * k] * n;
      if (std::abs(stats[3 * k + 1]) > 1e-12 ||
          std::abs(stats[3 * k + 2]) > 1e-12)
        return 6;
    }
  }
  for (auto n : seen)
    if (n != 1) return 7;
  if (total != whole ||
      whole != static_cast<std::size_t>((width - 8) * (height - 8) - 81))
    return 8;
  for (int k = 0; k < 3; ++k)
    if (std::abs(sum[k] / total - ref[3 * k]) > 1e-10) return 9;
  return 0;
}
