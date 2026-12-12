#pragma once

#include <cstddef>

#if defined(_WIN32)
#define GEOFATHOM_API __declspec(dllexport)
#else
#define GEOFATHOM_API __attribute__((visibility("default")))
#endif

// The input ring is [longitude, latitude, ...] in WGS84 degrees.
// The kernel is for local planar topology, NOT geodesic area computation.
// Boundary points are excluded from containment.
extern "C" {
GEOFATHOM_API int gf_contains_ring(const double* interleaved_xy,
                                   std::size_t point_count, double longitude,
                                   double latitude) noexcept;

// Intersects [west, south, east, north] bounding boxes in ordinary longitude space.
GEOFATHOM_API int gf_bbox_overlaps(const double* first,
                                   const double* second) noexcept;
}

// Segments a 4-connected region around the seed using a fixed RGB tolerance.
// Pixels are interleaved RGB888, and the destination is width * height bytes.
// Returns the number of selected pixels, or -1 on invalid inputs/failure.
// This deterministic color algorithm is not a semantic AI segmentation model.
extern "C" GEOFATHOM_API int gf_seeded_rgb_region(
    const unsigned char* rgb, int width, int height, int seed_x, int seed_y,
    int tolerance, unsigned char* out_mask) noexcept;

// Native geometry editing kernels use a local projected XY metric coordinate
// system, not longitude/latitude degrees. These functions never allocate memory
// owned by the caller. A result of -1 means invalid input.
extern "C" {
GEOFATHOM_API int gf_snap_point(const double* xy, std::size_t point_count,
                                int closed, double x, double y,
                                double tolerance_m, double* out_xyz) noexcept;
GEOFATHOM_API int gf_ring_self_intersects(const double* xy,
                                          std::size_t point_count) noexcept;
GEOFATHOM_API int gf_simplify_line(const double* xy, std::size_t point_count,
                                   double tolerance_m,
                                   std::size_t* out_indices) noexcept;
}

// Immutable BVH spatial index of metric XY segments for high-volume queries.
// The owner must call gf_spatial_index_destroy exactly once after queries.
extern "C" {
GEOFATHOM_API void* gf_spatial_index_build(const double* segment_xyxy,
                                           std::size_t count) noexcept;
GEOFATHOM_API int gf_spatial_index_query(
    const void* handle, double x, double y, double tolerance_m,
    double* out_xydistance_segmentindex) noexcept;
// Batch point queries amortize Python/C++ ABI overhead for dense snapping.
// query_xy contains count interleaved metric XY pairs. outputs are count*4
// [x,y,distance,segment] records; hit_flags are count bytes (0 or 1).
// Returns number of hits, or -1 on invalid requests. No internal ownership
// escapes this function; the parent index remains immutable.
GEOFATHOM_API int gf_spatial_index_query_batch(
    const void* handle, const double* query_xy, std::size_t count,
    double tolerance_m, double* out_xydistance_segmentindex,
    unsigned char* hit_flags) noexcept;
GEOFATHOM_API void gf_spatial_index_destroy(void* handle) noexcept;
}

// Horn 3x3 terrain slope/aspect from meter-based raster cells.
// Values outside mask or containing nonfinite elevation are discarded.
// The result is [mean slope degrees, mean downhill aspect degrees or -1,
// valid interior pixels, maximum slope degrees].
extern "C" GEOFATHOM_API int gf_dem_gradient(
    const float* elevation, const unsigned char* valid, int width, int height,
    double pixel_width_m, double pixel_height_m, double* out4) noexcept;

// Contiguous float32 spectral arrays and uint8 masks. Input values must already
// be radiometrically comparable and the raster grids must be aligned by GDAL.
// Normalized difference returns valid pixel count; change returns changed count.
// Invalid pixels are set to zero and excluded from counts. A negative return
// signals invalid pointers, sizes or thresholds. Outputs need count elements.
// These kernels do not infer sensor band names or geographic coordinates.
extern "C" {
GEOFATHOM_API int gf_spectral_normalized_difference(
    const float* first, const float* second, const unsigned char* valid,
    std::size_t count, float* out_index, unsigned char* out_valid) noexcept;
GEOFATHOM_API int gf_spectral_change(const float* before_index,
                                     const unsigned char* before_valid,
                                     const float* after_index,
                                     const unsigned char* after_valid,
                                     std::size_t count, float threshold,
                                     unsigned char* out_class) noexcept;
}

// Bounded reusable CPU workers; the caller must destroy the handle only
// after all calls finish. Each run has disjoint output pixel ranges.
extern "C" {
GEOFATHOM_API void* gf_cpu_runtime_create(unsigned threads) noexcept;
GEOFATHOM_API void gf_cpu_runtime_destroy(void* runtime) noexcept;
GEOFATHOM_API int gf_cpu_runtime_index(void* runtime, const float* a,
                                       const float* b,
                                       const unsigned char* valid,
                                       std::size_t n, float* output,
                                       unsigned char* mask) noexcept;
GEOFATHOM_API int gf_cpu_runtime_change(void* runtime, const float* a,
                                        const unsigned char* av, const float* b,
                                        const unsigned char* bv, std::size_t n,
                                        float threshold,
                                        unsigned char* output) noexcept;
}

// Optional CUDA runtime: only exported by the CUDA-enabled library.
#ifdef GEOFATHOM_NATIVE_CUDA
extern "C" {
GEOFATHOM_API int gf_cuda_terrain_memory(int device, std::size_t* out) noexcept;
GEOFATHOM_API int gf_cuda_terrain_gradient(int device, const float* z,
                                           const unsigned char* valid, int w,
                                           int h, double dx, double dy,
                                           int method, std::size_t budget,
                                           float* east, float* south,
                                           unsigned char* out) noexcept;
GEOFATHOM_API void* gf_cuda_runtime_create(std::size_t n, int device) noexcept;
GEOFATHOM_API void gf_cuda_runtime_destroy(void* g) noexcept;
GEOFATHOM_API int gf_cuda_device_semantic(int device, const void* input,
                                          std::size_t batch, std::size_t pixels,
                                          unsigned classes, unsigned type,
                                          unsigned char* labels,
                                          float* conf) noexcept;
GEOFATHOM_API int gf_cuda_runtime_stats(void* handle,
                                        std::size_t* out) noexcept;
GEOFATHOM_API int gf_cuda_runtime_trim(void* handle) noexcept;
GEOFATHOM_API int gf_cuda_device_index(int device, const float* a,
                                       const float* b,
                                       const unsigned char* valid,
                                       std::size_t n, float* out,
                                       unsigned char* mask) noexcept;
GEOFATHOM_API int gf_cuda_device_change(int device, const float* a,
                                        const unsigned char* av, const float* b,
                                        const unsigned char* bv, std::size_t n,
                                        float threshold,
                                        unsigned char* mask) noexcept;
GEOFATHOM_API int gf_cuda_runtime_index(void* g, const float* a, const float* b,
                                        const unsigned char* v, std::size_t n,
                                        float* out,
                                        unsigned char* mask) noexcept;
GEOFATHOM_API int gf_cuda_runtime_change(void* g, const float* a,
                                         const unsigned char* av,
                                         const float* b,
                                         const unsigned char* bv, std::size_t n,
                                         float t, unsigned char* mask) noexcept;
GEOFATHOM_API int gf_cuda_runtime_paired_change(
    void* handle, const float* old_a, const float* old_b,
    const unsigned char* old_v, const float* new_a, const float* new_b,
    const unsigned char* new_v, std::size_t n, float threshold,
    unsigned char* labels, unsigned char* valid) noexcept;
}
#endif

// Exact horizontal and vertical label-edge count; bounded uint8 input.
extern "C" GEOFATHOM_API int gf_mask_transitions(const unsigned char* data,
                                                 std::size_t width,
                                                 std::size_t height) noexcept;

// Explicit aligned scratch-buffer leases. Never destroy during concurrent calls.
#include <cstdint>
extern "C" {
GEOFATHOM_API void* gf_buffer_pool_create(std::size_t budget) noexcept;
GEOFATHOM_API int gf_buffer_pool_acquire(void* p, std::size_t bytes,
                                         std::uint64_t* lease,
                                         void** data) noexcept;
GEOFATHOM_API int gf_buffer_pool_release(void* p, std::uint64_t lease) noexcept;
GEOFATHOM_API int gf_buffer_pool_stats(void* p, std::size_t* out) noexcept;
GEOFATHOM_API int gf_buffer_pool_destroy(void* p) noexcept;
}

// Scalar/SSE2/AVX2/NEON capability bits; backend 0 selects automatically.
extern "C" {
GEOFATHOM_API unsigned gf_mask_transition_backends() noexcept;
GEOFATHOM_API int gf_mask_transitions_backend(const unsigned char* data,
                                              std::size_t width,
                                              std::size_t height,
                                              unsigned backend) noexcept;
}

// Bounded native scientific tile layout and common-support online moments.
// out8: core x,y,w,h; expanded read x,y,w,h.
extern "C" {
GEOFATHOM_API int gf_research_tile_side(int halo, std::size_t max_read_cells,
                                        int preferred) noexcept;
GEOFATHOM_API int gf_research_tile_at(int width, int height, int side, int halo,
                                      std::size_t ordinal, int* out8) noexcept;
// stats: per radius [mean TRI, mean TPI, population TPI M2].
GEOFATHOM_API int gf_research_multiscale_reduce(
    const double* z, const unsigned char* valid, int w, int h, int x, int y,
    int cw, int ch, const int* radii, int nr, std::size_t* count,
    double* stats) noexcept;
}

#include <cstdint>
extern "C" GEOFATHOM_API int gf_research_d8_accumulate(
    const std::int64_t*, const unsigned char*, std::size_t, std::int64_t*,
    unsigned char*, std::uint32_t*) noexcept;

extern "C" GEOFATHOM_API int gf_research_morphology_tile(
    const double*, const unsigned char*, int, int, int, int, int, int, double,
    double, int, double*) noexcept;

#include <cstdint>
extern "C" {
GEOFATHOM_API int gf_figure_abi() noexcept;
GEOFATHOM_API int gf_figure_pairs(const double*, int, int, const int*, int,
                                  double*, std::uint64_t*) noexcept;
GEOFATHOM_API int gf_figure_districts(const double*, int, int, int,
                                      double*) noexcept;
GEOFATHOM_API int gf_figure_rgba(const double*, std::size_t, double, double,
                                 int, const double*, int, double*) noexcept;
#ifdef GEOFATHOM_NATIVE_CUDA
GEOFATHOM_API int gf_figure_cuda_info(int, int*) noexcept;
GEOFATHOM_API int gf_figure_cuda_pairs(int, const double*, int, int, const int*,
                                       int, double*, std::uint64_t*) noexcept;
GEOFATHOM_API int gf_figure_cuda_rgba(int, const double*, std::size_t, double,
                                      double, int, const double*, int,
                                      double*) noexcept;
#endif
}
