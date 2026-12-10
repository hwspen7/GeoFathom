# Native cartography backend

The registry contains 968 recipes: 82 legacy, 774 atlas and 112 native
recipes. The 32 removed entries are overlapping district variability and
coordinate envelope views of secondary quantities. All 56 tools and all
11 publication grammars remain registered.

The existing CMake shared library now exports an independent versioned
figure ABI for exact directional pair reduction, disjoint district
statistics and linear RGBA color lookup. C++ uses double precision.
CUDA implements directional pair reduction and raster color lookup with
bounded device buffers; district quantiles remain C++ CPU operations.
No fast-math or scientific downsampling is enabled. Explicit native
backends fail if the required binary or CUDA device is unavailable.
The actual binary digest is included in cache identities.

Use cpp or cpp-cuda as the atlas numerical backend. Final SVG vector
paths, typography, layout and PNG compression remain CPU operations.
Native raster color mapping is a separate stage, not a replacement for
the complete Matplotlib rendering pipeline.


The production scalar-image renderer now invokes native RGBA mapping
for supported FP64 fields and linear normalization. It retains the
original Matplotlib scalar mappable and colorbar; non-linear or
categorical normalization, non-FP64 values and existing RGB images
may use the reference color stage. Per-figure receipts record actual
native color calls and pixels, and explicitly identify the CPU final
artifact renderer. CUDA accelerates eligible color and semivariance
work; district quantiles use C++ CPU. GPU hardware acceptance:

```powershell
python -m scripts.qualify_atlas_cuda --backend cpp-cuda --side 1024 --output build/native-cuda-qualification.json
```


The same backend is available for professional map export through
`--numeric-backend cpp-cuda`; full study export shares
`--atlas-numeric-backend` with professional map export. Legacy native
regular-grid preview maps can use the accelerated image path while
irregular aggregated previews retain their exact edge geometry.
The hardware benchmark also verifies every RGBA output pixel against
the reference colormap and measures the reference, C++ and CUDA stages.
