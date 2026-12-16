//! Side-buffer fingerprint comparison across repeated prefills.
//!
//! Usage: cargo run --release --features rocm --example row_divergence -- \
//!   <model-dir> [seq_len] [reps]
//!
//! Per rep, fingerprints on the host (row sums, f64):
//!   - embedding output h0
//!   - every layer output h
//!   - RoPE tables (all cached entries)
//!   - KV cache (flat 1024-element chunks in buffer order)
//! Consecutive reps are compared; when anything diverges it prints which
//! buffer(s) and which rows/chunks, to localize the faulty op.

use std::sync::Arc;

type RowSums = Vec<f64>;

fn row_sums(
    runtime: &t0_gpu::ignis::gpu_context::GpuRuntime,
    buf: &t0_gpu::kfd::GpuBuffer,
    n: usize,
    chunk: usize,
) -> RowSums {
    let data = runtime.read_f32(buf, n);
    data.chunks(chunk)
        .map(|c| c.iter().map(|&x| x as f64).sum())
        .collect()
}

fn tensor_sums(
    runtime: &t0_gpu::ignis::gpu_context::GpuRuntime,
    t: &t0_gpu::ignis::tensor::Tensor,
    chunk: usize,
) -> RowSums {
    let rows = t.shape()[0];
    let cols = t.shape()[1];
    let data = runtime.read_f32(t.buffer_arc(), rows * cols);
    data.chunks(chunk.min(cols * rows))
        .map(|c| c.iter().map(|&x| x as f64).sum())
        .collect()
}

fn diff_rows(a: &RowSums, b: &RowSums) -> Vec<usize> {
    (0..a.len().min(b.len()))
        .filter(|&i| a[i] != b[i])
        .collect()
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model_path = args
        .next()
        .expect("usage: row_divergence <model-dir> [len] [reps]");
    let len: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(512);
    let reps: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(60);
    let chunk: usize = std::env::args()
        .nth(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);

    let runtime = Arc::new(
        t0_gpu::ignis::gpu_context::GpuRuntime::new().expect("Failed to create GPU runtime"),
    );
    let mut model = t0_gpu::ignis::safetensors::load_qwen3_model_from_dir(&runtime, &model_path)
        .expect("Failed to load model");
    let tokenizer =
        t0_gpu::ignis::tokenizer::HfTokenizer::from_dir(&model_path).expect("tokenizer");

    let base = "The capital of France is Paris. The quick brown fox jumps over the lazy dog. \
                Large language models process tokens in parallel during prefill. ";
    let mut corpus: Vec<u32> = Vec::new();
    while corpus.len() < len + 8 {
        corpus.extend(tokenizer.encode(&format!("{} {}", base, corpus.len())));
    }
    let ids = &corpus[..len];

    let kv_config = t0_gpu::ignis::kv_cache::KvCacheConfig {
        num_layers: model.config.num_layers,
        num_kv_heads: model.config.num_key_value_heads,
        head_dim: model.config.head_dim,
        max_seq_len: len.max(64),
    };
    let mut kv_cache =
        t0_gpu::ignis::kv_cache::KvCache::new(&runtime, kv_config).expect("KV cache");
    let kv_bytes = kv_cache.config().total_bytes();
    let kv_view =
        t0_gpu::kfd::GpuBuffer::new_view(kv_cache.gpu_addr(), kv_bytes, runtime.device.clone());

    // Snapshot side-buffer fingerprints of a full prefill.
    let snapshot = |model: &mut t0_gpu::ignis::nn::model::LanguageModel,
                    kv_cache: &mut t0_gpu::ignis::kv_cache::KvCache|
     -> Result<(RowSums, Vec<RowSums>, RowSums, RowSums), String> {
        let mut h = model.embedding.forward_gpu(ids)?;
        let h0 = tensor_sums(&runtime, &h, chunk);
        let mut layers = Vec::new();
        for (i, layer) in model.layers.iter().enumerate() {
            h = layer.forward_inference(&h, 0, i, kv_cache)?;
            layers.push(tensor_sums(&runtime, &h, chunk));
        }
        let rope = {
            let tables = runtime.rope_tables.lock().unwrap();
            let mut acc = Vec::new();
            for (_, (n, buf)) in tables.iter() {
                acc.extend(row_sums(&runtime, buf, *n, chunk));
            }
            acc
        };
        let kv = row_sums(&runtime, &kv_view, kv_bytes / 4, chunk);
        Ok((h0, layers, rope, kv))
    };

    let mut prev = snapshot(&mut model, &mut kv_cache)?;
    let mut div_count = 0usize;
    for rep in 1..reps {
        kv_cache.reset();
        let cur = snapshot(&mut model, &mut kv_cache)?;
        let (p_h0, p_layers, p_rope, p_kv) = &prev;
        let (c_h0, c_layers, c_rope, c_kv) = &cur;
        let mut flags = Vec::new();
        let d = diff_rows(p_h0, c_h0);
        if !d.is_empty() {
            flags.push(format!("h0[{}]", fmt_rows(&d)));
        }
        for (li, (pl, cl)) in p_layers.iter().zip(c_layers).enumerate() {
            let d = diff_rows(pl, cl);
            if !d.is_empty() {
                flags.push(format!("L{li}[{}]", fmt_rows(&d)));
                break; // first diverging layer only
            }
        }
        let d = diff_rows(p_rope, c_rope);
        if !d.is_empty() {
            flags.push(format!("rope[{}]", fmt_rows(&d)));
        }
        let d = diff_rows(p_kv, c_kv);
        if !d.is_empty() {
            flags.push(format!("kv[{}]", fmt_rows(&d)));
        }
        if !flags.is_empty() {
            div_count += 1;
            println!("DIVERGE rep={rep}: {}", flags.join(" "));
        }
        prev = cur;
        if rep % 10 == 0 {
            println!("progress: rep={rep} divergences={div_count}");
        }
    }
    println!("DONE reps={} divergences={}", reps - 1, div_count);
    if div_count > 0 {
        std::process::exit(2);
    }
    Ok(())
}

fn fmt_rows(d: &[usize]) -> String {
    if d.len() <= 8 {
        return d
            .iter()
            .map(|r| r.to_string())
            .collect::<Vec<_>>()
            .join(",");
    }
    format!("{}..{} n={}", d[0], d[d.len() - 1], d.len())
}
