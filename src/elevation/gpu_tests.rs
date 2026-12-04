//! Hardware tests are explicit/ignored so CPU-only CI never pretends to test a GPU.
use super::*;
use crate::land_cover::LC_GRASSLAND;
use arnis_gpu::{AdapterOptions, GpuSmoother};
use std::time::{Duration, Instant};

fn device() -> GpuSmoother {
    GpuSmoother::new(AdapterOptions {
        name: std::env::var("ARNIS_GPU_ADAPTER")
            .ok()
            .filter(|s| !s.is_empty()),
        allow_software: std::env::var("ARNIS_GPU_TEST_ALLOW_SOFTWARE").as_deref() == Ok("1"),
    })
    .expect("Vulkan adapter required for this explicitly requested hardware test")
}

type Fixture = (Vec<Vec<f64>>, Vec<Vec<u8>>, Vec<Vec<bool>>);

#[test]
fn gpu_missing_adapter_falls_back() {
    // Isolate environment and the process-wide device cache from parallel tests.
    if std::env::var("ARNIS_GPU_FALLBACK_TEST_CHILD").as_deref() != Ok("1") {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "elevation::postprocess::gpu_tests::gpu_missing_adapter_falls_back",
                "--nocapture",
            ])
            .env("ARNIS_GPU_FALLBACK_TEST_CHILD", "1")
            .env("ARNIS_GPU", "on")
            .env(
                "ARNIS_GPU_ADAPTER",
                "__arnis_intentionally_missing_adapter_7a2ec__",
            )
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("retrying unchanged terrain on CPU")
        );
        return;
    }
    let (original, lc, water) = fixture(53, 61);
    let mut expected = original.clone();
    blend_built_up_blur(&mut expected, &lc, &water, 4.5, SMOOTH_BAND_ROWS, &|_| {});
    for _ in 0..2 {
        let mut actual = original.clone();
        smooth_built_up_gaussian(&mut actual, &lc, &water, 4.5, &|_| {});
        assert_eq!(
            actual
                .iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            expected
                .iter()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }
}

fn fixture(w: usize, h: usize) -> Fixture {
    let heights = (0..h)
        .map(|y| {
            (0..w)
                .map(|x| {
                    // Mountain elevation, small slope, high-frequency DSM artifacts, a cliff,
                    // and negatives. Deterministic; no network, no file cache or RNG effects.
                    4200.0
                        + (x as f64 * 0.071).sin() * 137.0
                        + y as f64 * 0.03
                        + ((x * 13 + y * 19) % 23) as f64 * 0.17
                        - if x > w / 2 { 4400.0 } else { 0.0 }
                })
                .collect()
        })
        .collect();
    let lc = (0..h)
        .map(|y| {
            (0..w)
                .map(|x| {
                    if (x / 13 + y / 17) % 3 != 0 {
                        LC_BUILT_UP
                    } else {
                        LC_GRASSLAND
                    }
                })
                .collect()
        })
        .collect();
    let water = (0..h)
        .map(|y| {
            (0..w)
                .map(|x| x == w / 3 || (y > h / 2 && x < w / 7))
                .collect()
        })
        .collect();
    (heights, lc, water)
}

fn compare(
    original: &[Vec<f64>],
    cpu: &[Vec<f64>],
    gpu: &[Vec<f64>],
    water: &[Vec<bool>],
) -> (f64, usize) {
    let mut max_error = 0.0_f64;
    let mut rounded_differences = 0;
    assert_eq!(cpu.len(), gpu.len());
    for y in 0..cpu.len() {
        assert_eq!(cpu[y].len(), gpu[y].len());
        for x in 0..cpu[y].len() {
            let (a, b) = (cpu[y][x], gpu[y][x]);
            if water[y][x] || !original[y][x].is_finite() {
                assert_eq!(
                    gpu[y][x].to_bits(),
                    original[y][x].to_bits(),
                    "protected cell {x},{y}"
                );
            }
            if a.is_finite() {
                assert!(b.is_finite(), "new non-finite value at {x},{y}");
                let error = (a - b).abs();
                max_error = max_error.max(error);
                assert!(
                    error <= 0.005,
                    "error {error} m at {x},{y}: CPU={a}, GPU={b}"
                );
                rounded_differences += usize::from(a.round() != b.round());
            } else {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
    (max_error, rounded_differences)
}

#[test]
#[ignore = "requires an actual Vulkan adapter (or explicit software adapter for CI)"]
fn gpu_terrain_matches_cpu() {
    let gpu = device();
    eprintln!("[GPU TEST] {}", gpu.adapter_description());
    for (w, h, sigma, band) in [
        (1, 1, 30.0, 1),
        (1, 29, 4.5, 7),
        (31, 1, 1.5, 1),
        (53, 61, 1.5, 1),
        (53, 61, 4.5, 7),
        (73, 9, 30.0, 256),
        (17, 300, 30.0, 256),
        (19, 23, 128.0, 7),
    ] {
        let (mut original, lc, mut water) = fixture(w, h);
        if w > 9 && h > 7 {
            original[7][9] = f64::NAN;
            original[h - 1][3] = f64::INFINITY;
            // An entire row is excluded; vertical pass must renormalize it out.
            water[h / 2].fill(true);
        }
        let mut cpu = original.clone();
        blend_built_up_blur(&mut cpu, &lc, &water, sigma, SMOOTH_BAND_ROWS, &|_| {});
        let progress = std::cell::RefCell::new(Vec::new());
        let got = gpu
            .smooth(&original, &lc, &water, LC_BUILT_UP, sigma, band, &|f| {
                progress.borrow_mut().push(f)
            })
            .unwrap();
        let (max_error, rounded) = compare(&original, &cpu, &got.heights, &water);
        assert_eq!(progress.borrow().last(), Some(&1.0));
        assert!(progress.borrow().windows(2).all(|w| w[0] <= w[1]));
        eprintln!("[GPU TEST] {w}x{h} sigma={sigma} band={band} max_error_m={max_error:.7} rounded_differences={rounded}");
    }

    for class in [LC_GRASSLAND, LC_BUILT_UP] {
        for all_water in [false, true] {
            let original = vec![vec![1234.125; 37]; 19];
            let lc = vec![vec![class; 37]; 19];
            let water = vec![vec![all_water; 37]; 19];
            let got = gpu
                .smooth(&original, &lc, &water, LC_BUILT_UP, 30.0, 7, &|_| {})
                .unwrap();
            for (a, b) in original.iter().flatten().zip(got.heights.iter().flatten()) {
                assert_eq!(a.to_bits(), b.to_bits(), "constant grids must be preserved");
            }
        }
    }

    // A failure discovered after successful earlier bands must not modify input.
    let (mut original, lc, water) = fixture(19, 100);
    original[99][18] = 1.0e20;
    let before: Vec<_> = original.iter().flatten().map(|v| v.to_bits()).collect();
    let progress = std::cell::Cell::new(0.0_f64);
    assert!(gpu
        .smooth(&original, &lc, &water, LC_BUILT_UP, 1.5, 7, &|f| progress
            .set(f))
        .is_err());
    assert!(
        progress.get() > 0.0 && progress.get() < 1.0,
        "must fail after at least one dispatched band"
    );
    assert_eq!(
        before,
        original
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
#[ignore = "run in release mode on the target GPU to measure real performance"]
// Keep debug builds valid, but reject misleading timings if this ignored
// benchmark is explicitly invoked without --release.
#[allow(clippy::assertions_on_constants)]
fn gpu_terrain_benchmark() {
    assert!(!cfg!(debug_assertions), "run this benchmark with --release");
    let size: usize = std::env::var("ARNIS_GPU_BENCH_SIZE")
        .unwrap_or_else(|_| "1024".into())
        .parse()
        .unwrap();
    assert!((32..=8192).contains(&size));
    let (original, lc, water) = fixture(size, size);
    let sigma = 30.0;
    let cold_start = Instant::now();
    let gpu = device();
    let cold = gpu
        .smooth(&original, &lc, &water, LC_BUILT_UP, sigma, 256, &|_| {})
        .unwrap();
    let cold_time = cold_start.elapsed();
    eprintln!(
        "[GPU BENCH] adapter={} size={size}x{size} sigma={sigma} rayon_threads={}",
        gpu.adapter_description(),
        rayon::current_num_threads()
    );
    eprintln!(
        "[GPU BENCH] cold_init_and_smoothing_ms={:.3}",
        cold_time.as_secs_f64() * 1000.0
    );
    let mut reference = original.clone();
    let cpu_start = Instant::now();
    blend_built_up_blur(
        &mut reference,
        &lc,
        &water,
        sigma,
        SMOOTH_BAND_ROWS,
        &|_| {},
    );
    let cpu_first = cpu_start.elapsed();
    let (max_error, rounded) = compare(&original, &reference, &cold.heights, &water);
    eprintln!(
        "[GPU BENCH] first_cpu_ms={:.3} max_error_m={max_error:.7} rounded_differences={rounded}",
        cpu_first.as_secs_f64() * 1000.0
    );
    drop(cold);
    let mut cpu_times = Vec::new();
    let mut gpu_times = Vec::new();
    // Alternate execution order to reduce warm-up / thermal order bias. Input
    // clone is outside CPU timing; GPU timing includes packing, upload, readback
    // and output allocation (all are required in actual generation).
    for round in 0..4 {
        for run_gpu in if round % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        } {
            if run_gpu {
                let start = Instant::now();
                let result = gpu
                    .smooth(&original, &lc, &water, LC_BUILT_UP, sigma, 256, &|_| {})
                    .unwrap();
                gpu_times.push(start.elapsed());
                compare(&original, &reference, &result.heights, &water);
            } else {
                let mut cpu = original.clone();
                let start = Instant::now();
                blend_built_up_blur(&mut cpu, &lc, &water, sigma, SMOOTH_BAND_ROWS, &|_| {});
                cpu_times.push(start.elapsed());
                std::hint::black_box(cpu);
            }
        }
    }
    let median = |times: &mut Vec<Duration>| {
        times.sort();
        (times[1].as_secs_f64() + times[2].as_secs_f64()) / 2.0
    };
    let cpu_s = median(&mut cpu_times);
    let gpu_s = median(&mut gpu_times);
    eprintln!(
        "[GPU BENCH] median_cpu_ms={:.3} median_gpu_ms={:.3} smoothing_speedup={:.3}x",
        cpu_s * 1000.0,
        gpu_s * 1000.0,
        cpu_s / gpu_s
    );
    eprintln!("[GPU BENCH] This measures only built-up smoothing; use --benchmark on cached real areas for total generation time.");
}
