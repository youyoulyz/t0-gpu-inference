//! Repeated-prefill logits determinism check with mismatch diagnostics.
//!
//! Usage: cargo run --release --features rocm --example logits_determinism -- \
//!   <model-dir> [seq_len] [reps]
//!
//! Runs `reps` prefills of the same fixed prompt against a fresh KV cache
//! each time and compares every readback bit-exactly against the first one.
//! On the first mismatch it prints where and how the logits differ, then
//! keeps going to count how often the instability recurs.

use std::sync::Arc;

fn main() {
    let mut args = std::env::args().skip(1);
    let model_path = args
        .next()
        .expect("usage: logits_determinism <model-dir> [len] [reps]");
    let len: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(512);
    let reps: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(300);

    let runtime = Arc::new(
        t0_gpu::ignis::gpu_context::GpuRuntime::new().expect("Failed to create GPU runtime"),
    );
    let mut model = t0_gpu::ignis::safetensors::load_qwen3_inference(&runtime, &model_path)
        .expect("Failed to load model");
    let tokenizer =
        t0_gpu::ignis::tokenizer::HfTokenizer::from_dir(&model_path).expect("tokenizer");

    // Same corpus construction as qwen3_prefill_bench so hashes are comparable.
    let base = "The capital of France is Paris. The quick brown fox jumps over the lazy dog. \
                Large language models process tokens in parallel during prefill. ";
    let mut corpus: Vec<u32> = Vec::new();
    while corpus.len() < len + 8 {
        corpus.extend(tokenizer.encode(&format!("{} {}", base, corpus.len())));
    }
    let ids = &corpus[..len];

    let kv_config = t0_gpu::ignis::kv_cache::KvCacheConfig {
        num_layers: model.config().num_layers,
        num_kv_heads: model.config().num_key_value_heads,
        head_dim: model.config().head_dim(),
        max_seq_len: len.max(64),
    };
    let mut kv_cache =
        t0_gpu::ignis::kv_cache::KvCache::new(&runtime, kv_config).expect("KV cache");

    let mut reference: Option<Vec<f32>> = None;
    let mut mismatches = 0usize;
    for rep in 0..reps {
        kv_cache.reset();
        let logits = model.forward_prefill(ids, &mut kv_cache).expect("prefill");
        runtime.wait_idle().expect("wait");
        let data = logits.to_f32_vec();
        // Readback-path cross-checks: same VRAM, three independent reads.
        let n = data.len();
        let data_gtt = runtime.read_f32(logits.buffer_arc(), n);
        let data_bar2 = logits.to_f32_vec();
        if data != data_gtt {
            let d = data
                .iter()
                .zip(&data_gtt)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            println!("READBACK bar-vs-gtt rep={rep} max_abs={d:.6}");
        }
        if data != data_bar2 {
            let d = data
                .iter()
                .zip(&data_bar2)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            println!("READBACK bar-vs-bar2 rep={rep} max_abs={d:.6}");
        }
        match &reference {
            None => reference = Some(data),
            Some(expected) if expected != &data => {
                mismatches += 1;
                report_mismatch(rep, expected, &data);
            }
            _ => {}
        }
        if rep % 100 == 99 {
            println!("progress: rep={rep} mismatches={mismatches}");
        }
    }
    let reference = reference.unwrap();
    println!(
        "DONE reps={reps} mismatches={mismatches} hash={:016x}",
        reference
            .iter()
            .fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64)
                .wrapping_mul(1099511628211))
    );
    if mismatches > 0 {
        std::process::exit(2);
    }
}

fn report_mismatch(rep: usize, expected: &[f32], actual: &[f32]) {
    assert_eq!(expected.len(), actual.len());
    let mut diffs: Vec<(usize, f32, f32)> = Vec::new();
    let mut max_abs = 0f32;
    for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
        if a != b {
            let d = (a - b).abs();
            max_abs = max_abs.max(d);
            diffs.push((i, *a, *b));
        }
    }
    println!(
        "MISMATCH rep={rep} n={} len={} max_abs={max_abs:.6}",
        diffs.len(),
        expected.len()
    );
    // Magnitude histogram.
    let big = diffs.iter().filter(|(_, a, b)| (a - b).abs() > 0.5).count();
    let mid = diffs
        .iter()
        .filter(|(_, a, b)| ((a - b).abs() > 0.01) && ((a - b).abs() <= 0.5))
        .count();
    let small = diffs.len() - big - mid;
    println!("  magnitude: >0.5: {big}  0.01..0.5: {mid}  <=0.01: {small}");
    // Position structure: contiguous runs and vocab-id spread.
    if let Some((first, last)) = diffs.first().and_then(|f| diffs.last().map(|l| (f.0, l.0))) {
        println!(
            "  positions: first={first} last={last} span={}",
            last - first + 1
        );
    }
    let mut runs = 1usize;
    let mut run_lens = vec![1usize];
    for w in diffs.windows(2) {
        if w[1].0 == w[0].0 + 1 {
            *run_lens.last_mut().unwrap() += 1;
        } else {
            runs += 1;
            run_lens.push(1);
        }
    }
    run_lens.sort_unstable();
    println!("  contiguous runs: {runs}  longest={:?}", run_lens.last());
    // Largest deltas.
    let mut top = diffs.clone();
    top.sort_by(|a, b| (b.1 - b.2).abs().total_cmp(&(a.1 - a.2).abs()));
    for (i, a, b) in top.iter().take(8) {
        println!(
            "  vocab[{i}]: expected={a:.6} actual={b:.6} delta={:.6}",
            b - a
        );
    }
}
