#include "geometry.h"
#include <cstdint>
#include <cstddef>
#include <algorithm>

// Global topological accumulation. Tile boundaries never become outlets.
// All arrays have n elements and are caller-owned. A valid graph is acyclic,
// one receiver per cell, and at most eight incoming raster neighbors.
extern "C" GEOFATHOM_API int gf_research_d8_accumulate(
    const std::int64_t* receivers, const unsigned char* valid, std::size_t n,
    std::int64_t* accumulation, unsigned char* indegree,
    std::uint32_t* queue) noexcept {
  if (!receivers || !valid || !accumulation || !indegree || !queue || n == 0 ||
      n > 8000000)
    return -1;
  std::fill(indegree, indegree + n, 0);
  std::size_t cells = 0;
  for (std::size_t i = 0; i < n; ++i) {
    accumulation[i] = valid[i] ? 1 : 0;
    if (!valid[i]) {
      if (receivers[i] != -1) return -1;
      continue;
    }
    ++cells;
    const auto j = receivers[i];
    if (j == -1) continue;
    if (j < 0 || static_cast<std::uint64_t>(j) >= n || !valid[j] ||
        static_cast<std::size_t>(j) == i || indegree[j] >= 8)
      return -1;
    ++indegree[j];
  }
  if (!cells) return -1;
  std::size_t first = 0, last = 0;
  for (std::size_t i = 0; i < n; ++i)
    if (valid[i] && !indegree[i]) queue[last++] = static_cast<std::uint32_t>(i);
  std::int64_t terminals = 0;
  while (first < last) {
    const auto i = queue[first++];
    const auto j = receivers[i];
    if (j == -1)
      terminals += accumulation[i];
    else {
      accumulation[j] += accumulation[i];
      if (--indegree[j] == 0) queue[last++] = static_cast<std::uint32_t>(j);
    }
  }
  return first == cells && terminals == static_cast<std::int64_t>(cells) ? 1
                                                                         : -1;
}
