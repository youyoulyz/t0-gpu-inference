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
    let mut repeats = 3usize;
    let mut profile = false;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-path" => { i += 1; model_path = args[i].clone(); }
            "--lengths" => {
                i += 1;
                lengths = args[i].split(',').map(|s| s.trim().parse().unwrap()).collect();
            }
            "--max-seq-len" => { i += 1; max_seq_len = args[i].parse().unwrap(); }
            "--repeats" => { i += 1; repeats = args[i].parse().unwrap(); }
            "--profile" => { profile = true; }
            _ => { eprintln!("Unknown arg: {}", args[i]); std::process::exit(1); }
        }
        i += 1;
    }
    if model_path.is_empty() {
        eprintln!("Usage: qwen3_prefill_bench --model-path <dir> [--lengths 5,64,512] [--repeats 3]");
        std::process::exit(1);
    }

    let runtime = Arc::new(t0_gpu::ignis::gpu_context::GpuRuntime::new()
        .expect("Failed to create GPU runtime"));
    let mut model = t0_gpu::ignis::safetensors::load_qwen3_model_from_dir(&runtime, &model_path)
        .expect("Failed to load model");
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
        num_layers: model.config.num_layers,
        num_kv_heads: model.config.num_key_value_heads,
        head_dim: model.config.head_dim,
        max_seq_len,
    };
    let mut kv_cache = t0_gpu::ignis::kv_cache::KvCache::new(&runtime, kv_config)
        .expect("Failed to allocate KV cache");

    // Warmup: compile kernels / populate caches.
    {
        let ids = &corpus[..1.min(corpus.len())];
        kv_cache.reset();
        let _ = model.forward_prefill(ids, &mut kv_cache).expect("warmup prefill");
        let _ = runtime.wait_idle();
    }

    println!("{:>8}  {:>12}  {:>12}", "len", "ms", "tok/s");
    println!("{:->8}  {:->12}  {:->12}", "", "", "");
    for &len in &lengths {
        assert!(len <= corpus.len(), "length {} exceeds corpus {}", len, corpus.len());
        let ids = &corpus[..len];
        let mut best_ms = f64::INFINITY;
        let mut first_tok = 0u32;
        for rep in 0..repeats {
            kv_cache.reset();
            t0_gpu::profiler::reset();
            let t = std::time::Instant::now();
            let logits = model.forward_prefill(ids, &mut kv_cache)
                .unwrap_or_else(|e| panic!("prefill len={} failed: {}", len, e));
            let _ = runtime.wait_idle();
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if ms < best_ms { best_ms = ms; }
            if rep == 0 {
                let data = logits.to_f32_vec();
                first_tok = data.iter().enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            }
        }
        let tps = len as f64 / (best_ms / 1000.0);
        println!("{:>8}  {:>12.2}  {:>12.1}   next_tok={} {:?}",
            len, best_ms, tps, first_tok, tokenizer.decode(&[first_tok]));
    }

    if profile {
        t0_gpu::profiler::report();
    }
}
