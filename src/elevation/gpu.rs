//! Integration policy and all-or-nothing commit for the optional compute crate.

use arnis_gpu::{AdapterOptions, GpuSmoother};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

type CachedDevice = Mutex<Option<Result<GpuSmoother, String>>>;
static GPU: OnceLock<CachedDevice> = OnceLock::new();
// Startup and PCIe costs can dominate small grids. This is a conservative
// heuristic, not a measured RX 9070 XT crossover; use the benchmark to tune it.
const MIN_AUTO_CELLS: usize = 1_048_576;

pub(super) fn try_blend(
    heights: &mut [Vec<f64>],
    lc: &[Vec<u8>],
    water: &[Vec<bool>],
    sigma: f64,
    report: &dyn Fn(f64),
) -> Option<usize> {
    let mode = std::env::var("ARNIS_GPU")
        .unwrap_or_else(|_| "auto".into())
        .to_ascii_lowercase();
    match mode.as_str() {
        "off" | "0" | "false" | "cpu" => return None,
        "on" | "1" | "true" | "auto" => {}
        _ => {
            eprintln!("[GPU] Invalid ARNIS_GPU={mode:?}; using CPU (expected auto/on/off)");
            return None;
        }
    }
    let cells = heights
        .len()
        .saturating_mul(heights.first().map_or(0, Vec::len));
    if mode == "auto" && cells < MIN_AUTO_CELLS {
        return None;
    }
    let start = Instant::now();
    let mut cache = GPU.get_or_init(|| Mutex::new(None)).lock().ok()?;
    if matches!(cache.as_ref(), Some(Err(_))) {
        return None;
    }
    // Wgpu normally reports scoped errors. Also contain a recoverable backend
    // panic without holding a mutated height grid or poisoning the cache lock.
    let result = catch_unwind(AssertUnwindSafe(|| {
        let state = cache.get_or_insert_with(|| {
            let gpu = GpuSmoother::new(AdapterOptions {
                name: std::env::var("ARNIS_GPU_ADAPTER")
                    .ok()
                    .filter(|s| !s.is_empty()),
                allow_software: false,
            })?;
            eprintln!("[GPU] {}", gpu.adapter_description());
            Ok(gpu)
        });
        state.as_ref().map_err(Clone::clone)?.smooth(
            heights,
            lc,
            water,
            crate::land_cover::LC_BUILT_UP,
            sigma,
            256,
            report,
        )
    }))
    .unwrap_or_else(|_| Err("Vulkan backend panicked".into()));
    match result {
        Ok(output) => {
            let influenced = output.influenced;
            for (dst, src) in heights.iter_mut().zip(output.heights) {
                *dst = src;
            }
            eprintln!(
                "[GPU] built_up_smoothing_ms={} cells={cells}",
                start.elapsed().as_millis()
            );
            Some(influenced)
        }
        Err(error) => {
            eprintln!("[GPU] {error}; retrying unchanged terrain on CPU");
            // Discard a lost or invalid device and avoid retrying it for every area.
            *cache = Some(Err(error));
            None
        }
    }
}
