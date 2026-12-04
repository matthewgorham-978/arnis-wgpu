# Experimental Vulkan terrain acceleration

This branch implements an optional GPU path for **built-up terrain Gaussian
smoothing**. It targets the computationally expensive urban land-cover repair
pass in `src/elevation/postprocess.rs`. It does not move all world generation
onto the GPU. Downloads, terrain decoding, OSM buildings, block placement,
compression and world saving keep their existing implementations.

An RX 9070 XT can use the Vulkan backend through its AMD graphics driver. No
CUDA, ROCm or Vulkan SDK is required to run the result. Actual speedup on that
card has not been measured here; the included benchmark is the acceptance test
for whether this change helps your machine and map sizes.

## Windows quick start

Install a current AMD graphics driver, Git, Rust (the MSVC toolchain installed
by rustup), and Visual Studio Build Tools with **Desktop development with C++**
and a Windows SDK. Reopen PowerShell after installing tools. The GUI also needs
Microsoft Edge WebView2, as upstream Arnis does.

```powershell
git clone --branch feature/vulkan-terrain-smoothing https://github.com/matthewgorham-978/arnis-wgpu.git
cd arnis-wgpu
cargo build --locked --release --features gpu
$env:ARNIS_GPU_ADAPTER = "9070"
$env:ARNIS_GPU = "auto"
.\target\release\arnis.exe
```

Or, from the repository folder, use the helper (it checks the CPU-only build
and the shader tests too):

```powershell
.\scripts\Build-ArnisGpu.ps1 -Benchmark -Adapter "9070"
.\scripts\Run-ArnisGpu.ps1 -Mode auto -Adapter "9070"
```

Add `-CliOnly` to the build helper for a build without the GUI. For that binary,
run it directly with the normal Arnis arguments instead of the GUI launcher.
Keep the normal Microsoft script-signing policy for your computer; the manual
Cargo commands above work without running a PowerShell script.

The **Experimental Vulkan GPU build** GitHub Actions workflow also builds an
unsigned Windows GUI executable as an artifact. It has no access to a Radeon,
so a successful Actions build is not a hardware performance result.

## Runtime controls

These environment variables work for both the GUI and CLI; restart the process
after changing them. Builds without `--features gpu` always use the CPU.

| Variable | Value | Behavior |
| --- | --- | --- |
| `ARNIS_GPU` | `auto` (default) | Try Vulkan for smoothing grids of at least 1,048,576 cells. |
| `ARNIS_GPU` | `on` | Try Vulkan even on small grids; failures still fall back to CPU. |
| `ARNIS_GPU` | `off` | Always run the original CPU smoothing. |
| `ARNIS_GPU_ADAPTER` | e.g. `9070` | Case-insensitive adapter-name filter. If it cannot be found, use CPU. |

Automatic selection prefers a discrete GPU over an integrated one. Software
Vulkan adapters are rejected during real generation. GPU mode has no effect
when there are no built-up cells, smoothing is already skipped for coarse data,
or the chosen generation mode does not use this repair pass. `auto` is a size
heuristic, not an automatic speed comparison; use `off` if measured runs are
slower on your hardware. Selection and fallback reasons are written to stderr.
The GUI currently has no separate GPU checkbox or adapter picker.

## Measure performance on the RX 9070 XT

```powershell
$env:ARNIS_GPU_ADAPTER = "9070"
cargo test --locked --bin arnis --release --no-default-features --features gpu gpu_terrain_matches_cpu -- --ignored --nocapture
$env:ARNIS_GPU_BENCH_SIZE = "2048"
cargo test --locked --bin arnis --release --no-default-features --features gpu gpu_terrain_benchmark -- --ignored --nocapture
```

Try sizes 1024, 2048 and 4096. The benchmark uses a fixed synthetic terrain
fixture, sigma 30, water exclusions and a mixed urban mask. It compares the
**existing parallel CPU production implementation**, not a deliberately slow
scalar reference. It reports:

- Adapter name, grid size and Rayon thread count.
- Cold device/pipeline initialization plus smoothing time.
- First CPU smoothing time and median warm CPU/GPU times, alternating order.
- Maximum height difference and the count of elevations rounding differently
  at one block per meter (before Arnis's later scaling).

GPU timing includes packing, transfers, convolution, readback and blending.
CPU input cloning is outside its timing because production modifies in place.
The benchmark does not require a network connection or write a Minecraft world.
It fails explicitly if no eligible adapter is present. A speedup below 1.0x
means the GPU was slower for this workload.

For end-to-end results, use the same area, scale, generation settings, CPU
thread count and warmed source-data cache, with separate output world folders:

```powershell
$env:ARNIS_GPU = "off"
.\target\release\arnis.exe --bbox="YOUR_MIN_LAT,YOUR_MIN_LON,YOUR_MAX_LAT,YOUR_MAX_LON" --output-dir="E:\ArnisBench\CPU" --benchmark
$env:ARNIS_GPU = "on"
.\target\release\arnis.exe --bbox="YOUR_MIN_LAT,YOUR_MIN_LON,YOUR_MAX_LAT,YOUR_MAX_LON" --output-dir="E:\ArnisBench\GPU" --benchmark
```

Replace the bbox placeholders. Pre-download/cache the data with an untimed run,
then alternate CPU and GPU at least three times. Inspect total elapsed time and
`elev_landcover_repair_ms`, which also includes non-GPU water repair work.
Do not extrapolate the smoothing speedup to total generation time.

## Algorithm, precision and fallback

The Rust compute crate is an optional dependency, keeping `wgpu`, `pollster`
and `bytemuck` out of normal CPU builds. The WGSL shader evaluates horizontal
and vertical Gaussian convolutions for both height and the urban mask. It uses
8-by-8 workgroups, explicit validity flags and edge renormalization. Excluded
water samples do not contribute to the height convolution; the leveled water
surface itself is never changed.

GPU math is f32. The CPU path uses f64. Local f64 height origins and compensated
GPU sums reduce rounding drift, and final blending is f64, but this is **not
bit-identical terrain generation**. Tests require less than or equal to 0.005 m
error on the included fixtures; that is a tested tolerance, not a bound on all
possible inputs. Values near block-rounding thresholds can produce a different
block height. Use CPU mode where exact reproducibility is required, especially
when extending worlds generated previously using the CPU path.

Each batch has the complete Gaussian halo. GPU buffers are capped at 64 MiB
each and checked against device limits; no full-world storage buffer is
required. The default dispatch covers at most 256 output rows. A separate f64
result grid, capped at 512 MiB, is kept in system RAM until all batches succeed.
This increases host memory use compared with the CPU's streaming blur.

Unsupported dimensions, sigma outside 1.5..128, excessive elevation range,
no adapter, memory/validation errors, device loss and recoverable backend
panics cause a CPU retry from unchanged input. Readback waits are bounded.
A failed device is disabled for the rest of the process. As with ordinary
native graphics applications, a driver/process crash or an OS out-of-memory
kill cannot be recovered inside the application.

## Development checks

Validated in the development environment: CPU-only and GPU-enabled Linux build
checks, 3 compute-module tests, 56 terrain regression tests (including forced
missing-adapter fallback), and the explicit shader/CPU comparison executed
using Mesa Lavapipe 25.0.7 with LLVM 19.1.7. The latter observed a maximum
0.0020769 m difference and three differences after rounding in the included
fixtures. Rustfmt and the compute crate's Clippy checks passed. The full test
harness was built without debug symbols to fit the environment's RAM budget.
These results do not establish Windows driver compatibility or RX 9070 XT
performance; run the hardware tests above on the target machine.

```text
cargo fmt --all -- --check
cargo test --locked -p arnis-gpu
cargo check --locked --no-default-features
cargo check --locked --no-default-features --features gpu
cargo test --locked --bin arnis --no-default-features --features gpu elevation::postprocess
```

The explicit `gpu_terrain_matches_cpu` test covers narrow/odd grids, edges,
multi-band halos, NaN/Infinity inputs, excluded water rows, constant fields,
wide kernels, monotone progress and a failure after earlier successful batches.
To validate the actual shader on a CI machine with only Mesa Lavapipe, set
`ARNIS_GPU_TEST_ALLOW_SOFTWARE=1` for that test. This switch is read only by the
test harness; generation never enables software adapters. Software Vulkan
results cannot establish Radeon performance.

Initial upstream base: `febb3ed1b6aab92aa2cb34767b9dc9fde7e7a2ec` (Arnis 3.5.0).
This is an experimental fork, not an official Arnis release.
