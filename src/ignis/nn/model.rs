//! LanguageModel — Full model: Embedding → N×TransformerLayer → RMSNorm → LM Head.

#[cfg(feature = "rocm")]
use std::sync::Arc;
#[cfg(feature = "rocm")]
use super::Module;
#[cfg(feature = "rocm")]
use super::linear::Linear;
#[cfg(feature = "rocm")]
use super::embedding::Embedding;
#[cfg(feature = "rocm")]
use super::transformer::TransformerLayer;
#[cfg(feature = "rocm")]
use super::config::Qwen3Config;
#[cfg(feature = "rocm")]
use super::super::tensor::Tensor;
#[cfg(feature = "rocm")]
use super::super::gpu_context::GpuRuntime;
#[cfg(feature = "rocm")]
use super::super::ops;

/// Complete language model.
#[cfg(feature = "rocm")]
pub struct LanguageModel {
    pub embedding: Embedding,
    pub layers: Vec<TransformerLayer>,
    pub final_norm_gamma: Tensor,
    pub lm_head: Linear,
    pub config: Qwen3Config,
    runtime: Arc<GpuRuntime>,
}

#[cfg(feature = "rocm")]
impl LanguageModel {
    /// Create from Qwen3Config (preferred).
    pub fn from_config(
        runtime: &Arc<GpuRuntime>,
        config: &Qwen3Config,
    ) -> Result<Self, String> {
        Self::build(runtime, config, false)
    }

    pub(crate) fn build(
        runtime: &Arc<GpuRuntime>, config: &Qwen3Config, inference: bool,
    ) -> Result<Self, String> {
        config.validate()?;

        let mut embedding = if inference {
            Embedding::new(runtime, 1, 1, "emb")?
        } else {
            Embedding::new(runtime, config.vocab_size, config.hidden_size, "emb")?
        };
        embedding.vocab_size = config.vocab_size;
        embedding.dim = config.hidden_size;

        let mut layers = Vec::new();
        for i in 0..config.num_layers {
            layers.push(TransformerLayer::build(runtime, config, i, inference)?);
        }

        let mut final_norm_gamma = Tensor::from_f32(
            runtime, &vec![1.0f32; config.hidden_size], &[config.hidden_size], "final_norm",
        )?;
        final_norm_gamma.set_requires_grad(true);

        // LM head: always [hidden_size, vocab_size]
        // If tie_word_embeddings, lm_head.weight will be replaced by embedding.weight
        // during weight loading (they share the same tensor).
        let linear = if inference { Linear::inference_slot } else { Linear::new };
        let lm_head = linear(runtime, config.hidden_size, config.vocab_size, "lm_head")?;

        Ok(Self {
            embedding, layers, final_norm_gamma, lm_head,
            config: config.clone(),
            runtime: runtime.clone(),
        })
    }

    /// Legacy constructor (no GQA, no config).
    pub fn new(
        runtime: &Arc<GpuRuntime>,
        vocab_size: usize,
        dim: usize,
        n_layers: usize,
        n_heads: usize,
        ffn_mult: usize,
    ) -> Result<Self, String> {
        let config = Qwen3Config {
            hidden_size: dim,
            num_layers: n_layers,
            num_attention_heads: n_heads,
            num_key_value_heads: n_heads,
            head_dim: dim / n_heads,
            intermediate_size: dim * ffn_mult,
            vocab_size,
            max_position_embeddings: 40960,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            tie_word_embeddings: false,
        };
        Self::from_config(runtime, &config)
    }

    /// Forward pass: token_ids → logits
    pub fn forward_ids(&self, ids: &[u32]) -> Result<Tensor, String> {
        let device = &self.runtime.device;

        // Embedding
        let mut h = self.embedding.forward_cpu(ids)?;

        // Transformer layers
        for layer in &self.layers {
            h = layer.forward(&h)?;
        }

        // Final RMSNorm
        h = ops::rmsnorm::rmsnorm(&h, &self.final_norm_gamma, device)?;

        // LM head → logits
        self.lm_head.forward(&h)
    }

    /// Tie lm_head.weight to embedding.weight (weight sharing).
    ///
    /// Call after loading weights if config.tie_word_embeddings is true.
    pub fn tie_lm_head(&mut self) {
        self.lm_head.weight = self.embedding.weight.clone();
        self.lm_head.in_features = self.config.hidden_size;
        self.lm_head.out_features = self.config.vocab_size;
    }

    /// Get all parameters for optimizer.
    pub fn all_parameters(&self) -> Vec<&Tensor> {
        let mut params = vec![&self.embedding.weight];
        for layer in &self.layers {
            params.extend(layer.parameters());
        }
        params.push(&self.final_norm_gamma);
        // Only include lm_head if not tied (to avoid double-counting)
        if !self.config.tie_word_embeddings {
            params.push(&self.lm_head.weight);
        }
        params
    }

    /// Get all mutable parameters.
    pub fn all_parameters_mut(&mut self) -> Vec<&mut Tensor> {
        let mut params: Vec<&mut Tensor> = vec![&mut self.embedding.weight];
        for layer in &mut self.layers {
            params.extend(layer.parameters_mut());
        }
        params.push(&mut self.final_norm_gamma);
        if !self.config.tie_word_embeddings {
            params.push(&mut self.lm_head.weight);
        }
        params
    }

    /// Total number of parameters.
    pub fn param_count(&self) -> usize {
        self.all_parameters().iter().map(|t| t.numel()).sum()
    }

    /// Prefill: process all prompt tokens at once, filling the KV cache.
    ///
    /// Returns logits for the last token position: [vocab_size] f32.
    pub fn forward_prefill(
        &mut self,
        ids: &[u32],
        kv_cache: &mut super::super::kv_cache::KvCache,
    ) -> Result<Tensor, String> {
        let device = &self.runtime.device;
        let seq_len = ids.len();
        let dbg = crate::t0_debug();

        // Prefill: batched GPU embedding gather (avoids full-table D2H copy).
        let mut h = self.embedding.forward_gpu(ids)?;
        if dbg {
            let d = h.to_f32_vec();
            let n: f32 = d.iter().map(|x| x * x).sum::<f32>().sqrt();
            let last_s = (seq_len - 1) * self.config.hidden_size;
            let last_norm: f32 = d[last_s..last_s+self.config.hidden_size].iter().map(|x| x*x).sum::<f32>().sqrt();
            eprintln!("[Prefill] EMB: total={:.4} last={:.4} first8=[{:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4}]",
                n, last_norm,
                d[last_s], d[last_s+1], d[last_s+2], d[last_s+3],
                d[last_s+4], d[last_s+5], d[last_s+6], d[last_s+7]);
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            h = layer.forward_inference(&h, 0, layer_idx, kv_cache)?;
            if dbg {
                let d = h.to_f32_vec();
                let n: f32 = d.iter().map(|x| x * x).sum::<f32>().sqrt();
                let has_nan = d.iter().any(|x| x.is_nan());
                let last_s = (seq_len - 1) * self.config.hidden_size;
                let last_norm: f32 = d[last_s..last_s+self.config.hidden_size].iter().map(|x| x*x).sum::<f32>().sqrt();
                eprintln!("[Prefill] L{}: out={:.4} last={:.4} first8=[{:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4} {:.4}] nan={}",
                    layer_idx, n, last_norm,
                    d[last_s], d[last_s+1], d[last_s+2], d[last_s+3],
                    d[last_s+4], d[last_s+5], d[last_s+6], d[last_s+7],
                    has_nan);
            }
        }

        kv_cache.advance_by(seq_len);

        let hidden = self.config.hidden_size;
        let last_addr = h.gpu_addr() + ((seq_len - 1) * hidden * 4) as u64;
        let last_hidden = Tensor::from_gpu_addr(last_addr, &self.runtime, &[1, hidden], "last_hidden");

        let logits = if dbg {
            let h_norm = ops::rmsnorm::rmsnorm(&h, &self.final_norm_gamma, device)?;
            let full = h_norm.to_f32_vec();
            let n: f32 = full.iter().map(|x| x * x).sum::<f32>().sqrt();
            let last_s = (seq_len - 1) * self.config.hidden_size;
            let last_norm: f32 = full[last_s..last_s+self.config.hidden_size].iter().map(|x| x*x).sum::<f32>().sqrt();
            eprintln!("[Prefill] final_hidden: total={:.4} last_tok={:.4}", n, last_norm);
            let last_norm_addr = h_norm.gpu_addr() + ((seq_len - 1) * hidden * 4) as u64;
            let lh = Tensor::from_gpu_addr(last_norm_addr, &self.runtime, &[1, hidden], "last_hidden");
            if let Some(lm_wt) = self.lm_head.get_cached_wt_bf16() {
                let m_pad = ops::bf16_matmul::m_pad_for(1, hidden, self.config.vocab_size);
                let h_bf16 = ops::rmsnorm::rmsnorm_to_bf16(
                    &lh, &self.final_norm_gamma, 1, hidden, hidden, m_pad, &self.runtime,
                )?;
                ops::bf16_matmul::matmul_with_bf16_x(
                    &h_bf16, lm_wt, 1, hidden, self.config.vocab_size, &self.runtime,
                )?
            } else {
                self.lm_head.forward(&lh)?
            }
        } else if let Some(lm_wt) = self.lm_head.get_cached_wt_bf16() {
            // Fast path: norm only the last token, fuse RMSNorm→bf16, and use
            // the pre-converted bf16 lm_head weight (skips full-seq norm and
            // the f32→bf16 conversion dispatch).
            let m_pad = ops::bf16_matmul::m_pad_for(1, hidden, self.config.vocab_size);
            let h_bf16 = ops::rmsnorm::rmsnorm_to_bf16(
                &last_hidden, &self.final_norm_gamma, 1, hidden, hidden, m_pad, &self.runtime,
            )?;
            ops::bf16_matmul::matmul_with_bf16_x(
                &h_bf16, lm_wt, 1, hidden, self.config.vocab_size, &self.runtime,
            )?
        } else {
            let h_last = ops::rmsnorm::rmsnorm(&last_hidden, &self.final_norm_gamma, device)?;
            self.lm_head.forward(&h_last)?
        };

        if dbg {
            let logits_data = logits.to_f32_vec();
            let max_logit = logits_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let max_idx = logits_data.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
            eprintln!("[Prefill] logits: max={:.4} (id={})", max_logit, max_idx);
        }

        Ok(logits)
    }

    /// Decode: process a single new token with KV cache, return logits.
    ///
    /// Returns logits: [vocab_size] f32.
    pub fn forward_decode(
        &mut self,
        token_id: u32,
        pos: usize,
        kv_cache: &mut super::super::kv_cache::KvCache,
    ) -> Result<Tensor, String> {
        let device = &self.runtime.device;

        let mut h = self.embedding.forward_gpu(&[token_id])?;

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            h = layer.forward_inference(&h, pos, layer_idx, kv_cache)?;
        }

        kv_cache.advance();

        h = ops::rmsnorm::rmsnorm(&h, &self.final_norm_gamma, device)?;

        self.lm_head.forward(&h)
    }

    /// Generate text autoregressively.
    ///
    /// # Arguments
    /// - `prompt_ids`: tokenized prompt
    /// - `max_tokens`: maximum new tokens to generate
    /// - `temperature`: sampling temperature (<=0 for greedy)
    /// - `top_p`: nucleus sampling threshold
    /// - `eos_id`: end-of-sequence token ID
    /// - `kv_cache`: pre-allocated KV cache
    ///
    /// # Returns
    /// Generated token IDs (excluding prompt).
    pub fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
        eos_id: u32,
        kv_cache: &mut super::super::kv_cache::KvCache,
    ) -> Result<Vec<u32>, String> {
        let dbg = crate::t0_debug();
        kv_cache.reset();

        eprintln!("[Generate] Prefilling {} prompt tokens...", prompt_ids.len());
        let t_prefill = std::time::Instant::now();
        let logits = self.forward_prefill(prompt_ids, kv_cache)?;
        let prefill_ms = t_prefill.elapsed().as_millis();
        eprintln!("[Generate] Prefill done in {:.1}s ({} tok/s)", prefill_ms as f64 / 1000.0,
            prompt_ids.len() as f64 / (prefill_ms as f64 / 1000.0));
        let mut generated = Vec::new();

        let next_token = ops::argmax::sample_token(&logits, temperature, top_p, &self.runtime)?;
        generated.push(next_token);

        if next_token == eos_id {
            return Ok(generated);
        }

        let start_pos = prompt_ids.len();
        let mut current_token = next_token;
        let mut total_decode_ms: u64 = 0;
        let mut decode_count: u64 = 0;
        for step in 0..max_tokens - 1 {
            let t0 = std::time::Instant::now();
            let pos = start_pos + step;
            let logits = self.forward_decode(current_token, pos, kv_cache)?;
            let decode_ms = t0.elapsed().as_millis();
            total_decode_ms += decode_ms as u64;
            decode_count += 1;

            current_token = ops::argmax::sample_token(&logits, temperature, top_p, &self.runtime)?;
            generated.push(current_token);

            if current_token == eos_id {
                if dbg { eprintln!("[Generate] EOS at step {}", step + 1); }
                break;
            }

            if dbg {
                let logits_data = logits.to_f32_vec();
                let max_logit = logits_data.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let max_idx = logits_data.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
                eprint!("[tok {}] {}ms id={} max_id={} max={:.2}  ",
                    step + 1, decode_ms, current_token, max_idx, max_logit);
                if (step + 1) % 5 == 0 { eprintln!(); }
            }
        }
        if decode_count > 0 {
            let avg_ms = total_decode_ms as f64 / decode_count as f64;
            eprintln!("[Generate] Done. {} tokens generated. Avg decode: {:.1}ms/tok ({:.1} tok/s)",
                generated.len(), avg_ms, 1000.0 / avg_ms);
        }

        Ok(generated)
    }
}

/// Upload u32 slice to GPU buffer.
fn upload_u32(runtime: &Arc<GpuRuntime>, data: &[u32]) -> Result<crate::kfd::GpuBuffer, String> {
    let bytes = data.len() * 4;
    let buf = runtime.device.alloc_vram(bytes)?;
    let byte_slice = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, bytes)
    };
    buf.write_bytes(0, byte_slice);
    Ok(buf)
}
