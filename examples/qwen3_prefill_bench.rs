//! Qwen3 prefill benchmark: measures prefill tok/s across prompt lengths,
//! loading the model once and reusing a single KV cache.
//!
//! Usage:
//!   cargo run --release --features rocm --example qwen3_prefill_bench -- \
//!     --model-path /mnt/public/models/Qwen3-0.6B \
//!     --lengths 5,32,64,128,256,512,1024

use std::sync::Arc;

fn main() {
    let mut model_path = String::new();
    let mut lengths: Vec<usize> = vec![5, 32, 64, 128, 256, 512, 1024];
    let mut max_seq_len = 2048usize;
    let mut repeats = 10usize;
    let mut profile = false;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-path" => {
                i += 1;
                model_path = args[i].clone();
            }
            "--lengths" => {
                i += 1;
                lengths = args[i]
                    .split(',')
                    .map(|s| s.trim().parse().unwrap())
                    .collect();
            }
            "--max-seq-len" => {
                i += 1;
                max_seq_len = args[i].parse().unwrap();
            }
            "--repeats" => {
                i += 1;
                repeats = args[i].parse().unwrap();
            }
            "--profile" => {
                profile = true;
            }
            _ => {
                eprintln!("Unknown arg: {}", args[i]);
                std::process::exit(1);
            }
        }
        i += 1;
    }
    if model_path.is_empty() {
        eprintln!(
            "Usage: qwen3_prefill_bench --model-path <dir> [--lengths 5,64,512] [--repeats 10] [--profile]"
        );
        std::process::exit(1);
    }

    assert!(repeats > 0 && lengths.iter().all(|&m| m > 0 && m <= max_seq_len));
    let runtime = Arc::new(
        t0_gpu::ignis::gpu_context::GpuRuntime::new().expect("Failed to create GPU runtime"),
    );
    let vram = Vram::start(runtime.device.gpu_id);
    let load_start = std::time::Instant::now();
    let mut model = t0_gpu::ignis::safetensors::load_qwen3_inference(&runtime, &model_path)
        .expect("Failed to load model");
    println!(
        "load_ms={:.1} device_used_MiB={:?}",
        load_start.elapsed().as_secs_f64() * 1000.,
        vram.current()
    );
    let tokenizer = t0_gpu::ignis::tokenizer::HfTokenizer::from_dir(&model_path)
        .expect("Failed to load tokenizer");

    // Build a long token stream from repeated text, then slice to requested lengths.
    let base = "The capital of France is Paris. The quick brown fox jumps over the lazy dog. \
                Large language models process tokens in parallel during prefill. ";
    let mut corpus: Vec<u32> = Vec::new();
    while corpus.len() < lengths.iter().copied().max().unwrap_or(1) + 8 {
        corpus.extend(tokenizer.encode(&format!("{} {}", base, corpus.len())));
    }

    let kv_config = t0_gpu::ignis::kv_cache::KvCacheConfig {
        num_layers: model.config().num_layers,
        num_kv_heads: model.config().num_key_value_heads,
        head_dim: model.config().head_dim,
        max_seq_len,
    };
    let mut kv_cache = t0_gpu::ignis::kv_cache::KvCache::new(&runtime, kv_config)
        .expect("Failed to allocate KV cache");

    let c = model.config();
    let linear = 2.
        * c.num_layers as f64
        * c.hidden_size as f64
        * (2 * c.q_dim() + 2 * c.kv_dim() + 3 * c.intermediate_size) as f64;
    let attention = 2. * c.num_layers as f64 * c.q_dim() as f64;
    let head = 2. * c.hidden_size as f64 * c.vocab_size as f64;
    println!("M first_ms min_ms median_ms p90_ms std_ms tok/s TFLOPS MFU@123T_pct hash top10");
    for &len in &lengths {
        vram.reset();
        let ids = &corpus[..len];
        let mut samples = Vec::new();
        let mut first = 0.;
        let mut reference = None;
        for rep in 0..repeats + 3 {
            kv_cache.reset();
            let t = std::time::Instant::now();
            let logits = model.forward_prefill(ids, &mut kv_cache).unwrap();
            runtime.wait_idle().unwrap();
            let ms = t.elapsed().as_secs_f64() * 1000.;
            if rep == 0 {
                first = ms;
            }
            if rep >= 3 {
                samples.push(ms);
            }
            // Keep host readback off the steady-state path between samples.
            if rep != 0 && rep != repeats + 2 {
                continue;
            }
            let data = logits.to_f32_vec();
            assert!(data.iter().all(|x| x.is_finite()));
            let expected = reference.get_or_insert_with(|| data.clone());
            if *expected != data {
                let diff = expected
                    .iter()
                    .zip(&data)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                panic!("unstable logits at M={len} rep={rep} max_abs_diff={diff}");
            }
        }
        let data = reference.unwrap();
        if std::env::var_os("T0_CHECK_REPEATS").is_some() {
            for rep in 0..repeats {
                kv_cache.reset();
                let logits = model.forward_prefill(ids, &mut kv_cache).unwrap();
                runtime.wait_idle().unwrap();
                let check = logits.to_f32_vec();
                assert!(
                    data == check,
                    "unstable logits at M={len} validation rep={rep}"
                );
            }
        }
        let hash = data.iter().fold(0xcbf29ce484222325u64, |h, x| {
            (h ^ x.to_bits() as u64).wrapping_mul(1099511628211)
        });
        let mut top: Vec<_> = (0..data.len()).collect();
        top.sort_by(|&a, &b| data[b].total_cmp(&data[a]));
        let p50 = median(&mut samples);
        let mean = samples.iter().sum::<f64>() / repeats as f64;
        let std = (samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / repeats as f64).sqrt();
        let m = len as f64;
        let tf = (linear * m + attention * m * (m + 1.) + head) / 1e9 / p50;
        let p90 = samples[(repeats * 9).div_ceil(10) - 1];
        println!(
            "{len} {first:.3} {:.3} {p50:.3} {p90:.3} {std:.3} {:.1} {tf:.3} {:.2} {hash:016x} {:?}",
            samples[0], 1000. * m / p50, tf / 1.23, &top[..10]
        );
        println!("device_peak_MiB M={len} {:?}", vram.peak());
        if profile && len > 1 {
            let start = std::time::Instant::now();
            let waits = 1000;
            for _ in 0..waits {
                runtime.wait_idle().unwrap();
            }
            let empty_ms = start.elapsed().as_secs_f64() * 1000. / waits as f64;
            let overhead = empty_ms * model.config().num_layers as f64;
            let mut stages = std::collections::BTreeMap::new();
            for _ in 0..repeats {
                kv_cache.reset();
                let timings = t0_gpu::ignis::nn::transformer::isolated_prefill_times(|| {
                    model.forward_prefill(ids, &mut kv_cache)?;
                    runtime.wait_idle()
                })
                .unwrap();
                for (name, d) in timings {
                    stages
                        .entry(name)
                        .or_insert_with(Vec::new)
                        .push((d.as_secs_f64() * 1000. - overhead).max(0.));
                }
            }
            print!("isolated_ms M={len} empty_wait_us={:.3}", empty_ms * 1000.);
            for (name, mut v) in stages {
                print!(" {name}={:.3}", median(&mut v));
            }
            println!();
        }
    }
}
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2] + v[(v.len() - 1) / 2]) / 2.
}

// Device-wide VRAM, sampled at 2 ms. Match the actual KFD node on multi-GPU hosts.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
struct Vram {
    path: Option<std::path::PathBuf>,
    high: Arc<AtomicU64>,
}
impl Vram {
    fn start(id: u32) -> Self {
        let path = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes")
            .ok()
            .and_then(|nodes| {
                nodes.flatten().find_map(|node| {
                    let dir = node.path();
                    if std::fs::read_to_string(dir.join("gpu_id"))
                        .ok()?
                        .trim()
                        .parse::<u32>()
                        .ok()?
                        != id
                    {
                        return None;
                    }
                    let props = std::fs::read_to_string(dir.join("properties")).ok()?;
                    let minor = props
                        .lines()
                        .find_map(|line| line.strip_prefix("drm_render_minor "))?;
                    let p = std::path::PathBuf::from(format!(
                        "/sys/class/drm/renderD{}/device/mem_info_vram_used",
                        minor.trim()
                    ));
                    p.exists().then_some(p)
                })
            });
        let high = Arc::new(AtomicU64::new(0));
        if let Some(p) = path.clone() {
            let weak = Arc::downgrade(&high);
            std::thread::spawn(move || loop {
                let Some(h) = weak.upgrade() else { break };
                if let Some(mib) = Self::read(&p) {
                    h.fetch_max(mib, Relaxed);
                }
                drop(h);
                std::thread::sleep(std::time::Duration::from_millis(2));
            });
        }
        Self { path, high }
    }
    fn read(p: &std::path::Path) -> Option<u64> {
        Some(
            std::fs::read_to_string(p)
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()?
                >> 20,
        )
    }
    fn current(&self) -> Option<u64> {
        Self::read(self.path.as_ref()?)
    }
    fn reset(&self) {
        self.high.store(self.current().unwrap_or(0), Relaxed);
    }
    fn peak(&self) -> Option<u64> {
        self.current().map(|v| v.max(self.high.load(Relaxed)))
    }
}

#[test]
fn median_sorts_and_averages_even_samples() {
    assert_eq!(median(&mut [7., 2., 3., 1.]), 2.5);
    assert_eq!(median(&mut [7., 1., 3.]), 3.);
    assert_eq!(median(&mut [7.]), 7.);
}
