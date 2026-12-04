//! Optional Vulkan implementation of Arnis's built-up terrain blur.
//!
//! Two separable convolutions (height and classification mask) are evaluated
//! together. The caller's f64 grid is never mutated; commit the returned grid
//! only on success, or run the original CPU implementation on failure.

use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use wgpu::util::DeviceExt;

const SHADER: &str = include_str!("smooth.wgsl");
const BUFFER_BUDGET: u64 = 64 * 1024 * 1024;
const MAX_OUTPUT_BYTES: usize = 512 * 1024 * 1024;
const MAX_SIGMA: f64 = 128.0;
const WAIT: Duration = Duration::from_secs(30);

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Sample {
    height: f32,
    valid: f32,
    built: f32,
    reserved: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    width: u32,
    rows: u32,
    radius: u32,
    output_start: u32,
    output_rows: u32,
    reserved: [u32; 3],
}

#[derive(Default)]
pub struct AdapterOptions {
    /// Case-insensitive substring, e.g. "9070". No silent switch to another GPU.
    pub name: Option<String>,
    /// For shader correctness tests on Lavapipe only; never enable in generation.
    pub allow_software: bool,
}

pub struct SmoothedTerrain {
    pub heights: Vec<Vec<f64>>,
    pub influenced: usize,
}

pub struct GpuSmoother {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    horizontal: wgpu::ComputePipeline,
    vertical: wgpu::ComputePipeline,
    fault: Arc<Mutex<Option<String>>>,
    description: String,
}

impl GpuSmoother {
    pub fn new(options: AdapterOptions) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..Default::default()
        });
        let mut adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
        adapters.retain(|a| {
            let info = a.get_info();
            (options.allow_software || info.device_type != wgpu::DeviceType::Cpu)
                && options
                    .name
                    .as_ref()
                    .is_none_or(|name| info.name.to_lowercase().contains(&name.to_lowercase()))
        });
        adapters.sort_by_key(|a| match a.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        });
        let adapter = adapters
            .into_iter()
            .next()
            .ok_or_else(|| format!("no eligible Vulkan adapter (requested {:?})", options.name))?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Arnis terrain compute"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            ..Default::default()
        }))
        .map_err(|e| format!("Vulkan device request: {e}"))?;

        // Device loss and out-of-scope errors invalidate the entire transaction.
        let fault = Arc::new(Mutex::new(None));
        let errors = Arc::clone(&fault);
        device.on_uncaptured_error(Arc::new(move |e| {
            if let Ok(mut error) = errors.lock() {
                *error = Some(format!("{e}"));
            }
        }));
        let errors = Arc::clone(&fault);
        device.set_device_lost_callback(move |reason, message| {
            if let Ok(mut error) = errors.lock() {
                *error = Some(format!("device lost ({reason:?}): {message}"));
            }
        });

        let (layout, horizontal, vertical) = checked(&device, || {
            let storage = |binding, read_only| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("terrain buffers"),
                entries: &[
                    storage(0, true),
                    storage(1, false),
                    storage(2, true),
                    wgpu::BindGroupLayoutEntry {
                        binding: 3,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("terrain pipeline layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("terrain separable Gaussian"),
                source: wgpu::ShaderSource::Wgsl(SHADER.into()),
            });
            let pipeline = |entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let horizontal = pipeline("horizontal");
            let vertical = pipeline("vertical");
            Ok((layout, horizontal, vertical))
        })?;
        Ok(Self {
            device,
            queue,
            layout,
            horizontal,
            vertical,
            fault,
            description: format!(
                "{} ({:?}, Vulkan, {})",
                info.name, info.device_type, info.driver_info
            ),
        })
    }

    pub fn adapter_description(&self) -> &str {
        &self.description
    }

    /// Approximate f32 convolution, with centered elevations and compensated sums.
    /// Water and cells outside the blurred mask retain their original f64 bits.
    /// `band_rows` caps each dispatch; complete halos are loaded around each band.
    /// All buffers and output limits are checked before dispatch.
    // Keep the height/classification/water inputs explicit at this boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn smooth(
        &self,
        heights: &[Vec<f64>],
        land_cover: &[Vec<u8>],
        water: &[Vec<bool>],
        built_up_class: u8,
        sigma: f64,
        band_rows: usize,
        report: &dyn Fn(f64),
    ) -> Result<SmoothedTerrain, String> {
        let (width, height) = validate(heights, land_cover, water, sigma)?;
        self.check_fault()?;
        let weights = kernel(sigma);
        let radius = weights.len() / 2;
        let limits = self.device.limits();
        let max_bytes = BUFFER_BUDGET
            .min(u64::from(limits.max_storage_buffer_binding_size))
            .min(limits.max_buffer_size);
        let row_bytes = width
            .checked_mul(size_of::<Sample>())
            .ok_or("row size overflow")?;
        let max_rows = (max_bytes / row_bytes as u64) as usize;
        let band_rows = choose_band_rows(height, radius, max_rows, band_rows)?;
        if width.div_ceil(8) > limits.max_compute_workgroups_per_dimension as usize
            || max_rows.min(height).div_ceil(8)
                > limits.max_compute_workgroups_per_dimension as usize
        {
            return Err("grid exceeds compute dispatch limits".into());
        }
        let mut output = Vec::new();
        output
            .try_reserve_exact(height)
            .map_err(|e| format!("output allocation: {e}"))?;
        let mut influenced = 0;
        let weight_buffer = checked(&self.device, || {
            Ok(self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Gaussian weights"),
                    contents: bytemuck::cast_slice(&weights),
                    usage: wgpu::BufferUsages::STORAGE,
                }))
        })?;
        for y0 in (0..height).step_by(band_rows) {
            let y1 = (y0 + band_rows).min(height);
            let lo = y0.saturating_sub(radius);
            let hi = (y1 + radius).min(height);
            // Subtract a local f64 origin before downcasting. High absolute
            // elevations need not throw away precision in small height changes.
            let origin = heights[lo..hi]
                .iter()
                .flatten()
                .copied()
                .find(|h| h.is_finite())
                .unwrap_or(0.0);
            let mut input = Vec::new();
            input
                .try_reserve_exact((hi - lo) * width)
                .map_err(|e| format!("input allocation: {e}"))?;
            for y in lo..hi {
                for x in 0..width {
                    let v = heights[y][x];
                    let valid = v.is_finite() && !water[y][x];
                    let relative = if valid { (v - origin) as f32 } else { 0.0 };
                    if !relative.is_finite() || relative.abs() > 100_000.0 {
                        return Err("elevation range exceeds the f32 precision budget".into());
                    }
                    input.push(Sample {
                        height: relative,
                        valid: f32::from(valid),
                        built: f32::from(land_cover[y][x] == built_up_class),
                        reserved: 0.0,
                    });
                }
            }
            let params = Params {
                width: width as u32,
                rows: (hi - lo) as u32,
                radius: radius as u32,
                output_start: (y0 - lo) as u32,
                output_rows: (y1 - y0) as u32,
                reserved: [0; 3],
            };
            let blurred = checked(&self.device, || {
                self.dispatch(&input, &weight_buffer, params)
            })?;
            self.check_fault()?;
            for y in y0..y1 {
                let mut row = Vec::new();
                row.try_reserve_exact(width)
                    .map_err(|e| format!("output row allocation: {e}"))?;
                for (x, original) in heights[y].iter().copied().enumerate() {
                    let s = blurred[(y - y0) * width + x];
                    if !s.height.is_finite()
                        || !s.built.is_finite()
                        || !matches!(s.valid, 0.0 | 1.0)
                        || !(0.0..=1.0).contains(&s.built)
                    {
                        return Err("non-finite or invalid GPU output".into());
                    }
                    let mask = f64::from(s.built);
                    let value =
                        if !water[y][x] && original.is_finite() && s.valid > 0.0 && mask > 1.0e-4 {
                            influenced += 1;
                            (1.0 - mask) * original + mask * (origin + f64::from(s.height))
                        } else {
                            original
                        };
                    row.push(value);
                }
                output.push(row);
            }
            report(y1 as f64 / height as f64);
        }
        self.check_fault()?;
        Ok(SmoothedTerrain {
            heights: output,
            influenced,
        })
    }

    fn check_fault(&self) -> Result<(), String> {
        match &*self.fault.lock().map_err(|_| "GPU error state poisoned")? {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    fn dispatch(
        &self,
        input: &[Sample],
        weights: &wgpu::Buffer,
        params: Params,
    ) -> Result<Vec<Sample>, String> {
        let init = |label, bytes, usage| {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytes,
                    usage,
                })
        };
        let source = init(
            "terrain source",
            bytemuck::cast_slice(input),
            wgpu::BufferUsages::STORAGE,
        );
        let uniform = init(
            "terrain parameters",
            bytemuck::bytes_of(&params),
            wgpu::BufferUsages::UNIFORM,
        );
        let buffer = |label, size, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let bytes =
            u64::from(params.width) * u64::from(params.output_rows) * size_of::<Sample>() as u64;
        let horizontal = buffer(
            "terrain horizontal",
            size_of_val(input) as u64,
            wgpu::BufferUsages::STORAGE,
        );
        let vertical = buffer(
            "terrain vertical",
            bytes,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let readback = buffer(
            "terrain readback",
            bytes,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        let bind = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("terrain band"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: src.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: dst.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: weights.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniform.as_entire_binding(),
                    },
                ],
            })
        };
        let first = bind(&source, &horizontal);
        let second = bind(&horizontal, &vertical);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("terrain band"),
            });
        // Separate passes give wgpu an explicit storage write -> read barrier.
        for (pipeline, group, rows) in [
            (&self.horizontal, &first, params.rows),
            (&self.vertical, &second, params.output_rows),
        ] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("terrain blur"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, group, &[]);
            pass.dispatch_workgroups(params.width.div_ceil(8), rows.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&vertical, 0, &readback, 0, bytes);
        let submission = self.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(WAIT),
            })
            .map_err(|e| format!("GPU wait: {e}"))?;
        rx.recv_timeout(WAIT)
            .map_err(|e| format!("GPU readback callback: {e}"))?
            .map_err(|e| format!("GPU map: {e}"))?;
        let mapped = readback.slice(..).get_mapped_range();
        let mut result = Vec::new();
        result
            .try_reserve_exact(bytes as usize / size_of::<Sample>())
            .map_err(|e| format!("readback allocation: {e}"))?;
        // read_unaligned avoids depending on the mapped pointer's alignment.
        result.extend(
            mapped
                .as_chunks::<{ size_of::<Sample>() }>()
                .0
                .iter()
                .map(|bytes| bytemuck::pod_read_unaligned::<Sample>(bytes)),
        );
        drop(mapped);
        readback.unmap();
        Ok(result)
    }
}

fn checked<T>(
    device: &wgpu::Device,
    operation: impl FnOnce() -> Result<T, String>,
) -> Result<T, String> {
    for filter in [
        wgpu::ErrorFilter::OutOfMemory,
        wgpu::ErrorFilter::Internal,
        wgpu::ErrorFilter::Validation,
    ] {
        device.push_error_scope(filter);
    }
    let result = operation();
    let mut error = None;
    for _ in 0..3 {
        if let Some(e) = pollster::block_on(device.pop_error_scope()) {
            error = Some(e.to_string());
        }
    }
    match error {
        Some(e) => Err(e),
        None => result,
    }
}

fn validate(
    heights: &[Vec<f64>],
    lc: &[Vec<u8>],
    water: &[Vec<bool>],
    sigma: f64,
) -> Result<(usize, usize), String> {
    if !sigma.is_finite() || !(1.5..=MAX_SIGMA).contains(&sigma) {
        return Err(format!("GPU sigma must be in 1.5..={MAX_SIGMA}"));
    }
    let h = heights.len();
    let w = heights.first().map_or(0, Vec::len);
    if w == 0
        || h == 0
        || w > i32::MAX as usize
        || h > i32::MAX as usize
        || lc.len() != h
        || water.len() != h
        || heights.iter().any(|r| r.len() != w)
        || lc.iter().any(|r| r.len() != w)
        || water.iter().any(|r| r.len() != w)
    {
        return Err("empty, ragged or mismatched terrain grids".into());
    }
    if w.checked_mul(h)
        .and_then(|n| n.checked_mul(size_of::<f64>()))
        .is_none_or(|bytes| bytes > MAX_OUTPUT_BYTES)
    {
        return Err("GPU transactional output would exceed 512 MiB; use CPU".into());
    }
    Ok((w, h))
}

fn choose_band_rows(
    height: usize,
    radius: usize,
    max_rows: usize,
    requested: usize,
) -> Result<usize, String> {
    if requested == 0 {
        return Err("band size must be positive".into());
    }
    // A short grid needs only its own rows, even if the kernel reaches beyond it.
    let available = if height <= max_rows {
        height
    } else {
        max_rows.saturating_sub(2 * radius)
    };
    if available == 0 {
        return Err("kernel halo exceeds the GPU buffer budget".into());
    }
    Ok(requested.min(available))
}

fn kernel(sigma: f64) -> Vec<f32> {
    let radius = (sigma * 3.0).ceil() as i32;
    let values: Vec<f64> = (-radius..=radius)
        .map(|x| (-(x as f64).powi(2) / (2.0 * sigma * sigma)).exp())
        .collect();
    let sum: f64 = values.iter().sum();
    values.into_iter().map(|v| (v / sum) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(SHADER).expect("WGSL parse");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .expect("WGSL validation");
        assert_eq!(size_of::<Sample>(), 16);
        assert_eq!(size_of::<Params>(), 32);
    }

    #[test]
    fn invalid_shapes_and_parameters_are_rejected() {
        let heights = vec![vec![1.0; 4]; 3];
        let lc = vec![vec![50; 4]; 3];
        let water = vec![vec![false; 4]; 3];
        assert_eq!(validate(&heights, &lc, &water, 30.0).unwrap(), (4, 3));
        for sigma in [f64::NAN, f64::INFINITY, -1.0, 0.0, 129.0] {
            assert!(validate(&heights, &lc, &water, sigma).is_err());
        }
        assert!(validate(&heights, &lc[..2], &water, 2.0).is_err());
        assert!(validate(&[vec![0.0], vec![]], &lc, &water, 2.0).is_err());
        assert!(validate(&[], &[], &[], 2.0).is_err());
    }

    #[test]
    fn bands_leave_room_for_both_halos() {
        assert_eq!(choose_band_rows(16_384, 90, 256, 256).unwrap(), 76);
        assert_eq!(choose_band_rows(9, 90, 10, 256).unwrap(), 9);
        assert!(choose_band_rows(1000, 90, 180, 256).is_err());
        assert!(choose_band_rows(1000, 90, 512, 0).is_err());
        for radius in [5, 90, 384] {
            let band = choose_band_rows(16_384, radius, 1024, 256).unwrap();
            assert!(band + 2 * radius <= 1024);
        }
    }
}
