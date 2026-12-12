#include "geometry.h"
#include <cstdint>
#include <vector>
int main() {
  // A long receiver chain crossing every hypothetical tile boundary.
  const std::size_t n = 600001;
  std::vector<std::int64_t> receiver(n), acc(n);
  std::vector<unsigned char> valid(n, 1), indegree(n);
  std::vector<std::uint32_t> queue(n);
  for (std::size_t i = 0; i < n; ++i)
    receiver[i] = i + 1 < n ? static_cast<std::int64_t>(i + 1) : -1;
  if (gf_research_d8_accumulate(receiver.data(), valid.data(), n, acc.data(),
                                indegree.data(), queue.data()) != 1)
    return 1;
  for (std::size_t i = 0; i < n; ++i)
    if (acc[i] != static_cast<std::int64_t>(i + 1)) return 2;
  receiver[n - 1] = 0;
  if (gf_research_d8_accumulate(receiver.data(), valid.data(), n, acc.data(),
                                indegree.data(), queue.data()) != -1)
    return 3;
  receiver[n - 1] = -1;
  valid[200000] = 0;
  receiver[200000] = -1;
  receiver[199999] = -1;
  if (gf_research_d8_accumulate(receiver.data(), valid.data(), n, acc.data(),
                                indegree.data(), queue.data()) != 1)
    return 4;
  if (acc[199999] != 200000 || acc[n - 1] != 400000 || acc[200000] != 0)
    return 5;
  return 0;
}
