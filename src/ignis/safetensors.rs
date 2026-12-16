//! Safetensors loader — parse `.safetensors` files and load weights into Ignis tensors.
//!
//! Format: [8-byte header_size][JSON header][tensor data]
//! - Header size: u64 little-endian
//! - JSON header: {"tensor_name": {"dtype": "BF16", "shape": [...], "data_offsets": [start, end]}, ...}
//! - Tensor data: raw bytes at offsets relative to end of header
//!
//! Supports multi-file models (model-00001-of-00003.safetensors, ...).

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Tensor metadata from safetensors header.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// Tensor name (e.g., "model.layers.0.self_attn.q_proj.weight")
    pub name: String,
    /// Data type: "BF16", "F32", "F16", "I32", etc.
    pub dtype: String,
    /// Shape dimensions
    pub shape: Vec<usize>,
    /// Byte offset range [start, end) within the file's data section
    pub data_offsets: (u64, u64),
}

/// Parsed safetensors file.
pub struct SafetensorsFile {
    /// Path to the original file
    pub path: PathBuf,
    /// Raw file contents (mmap-style: read into Vec)
    data: Vec<u8>,
    /// Tensor metadata indexed by name
    pub tensors: Vec<TensorInfo>,
}

impl SafetensorsFile {
    /// Load and parse a single `.safetensors` file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path).map_err(|e| format!("open {}: {}", path.display(), e))?;

        // Read 8-byte header size
        let mut size_buf = [0u8; 8];
        file.read_exact(&mut size_buf)
            .map_err(|e| format!("read header size from {}: {}", path.display(), e))?;
        let header_size = u64::from_le_bytes(size_buf) as usize;

        // Read JSON header
        let mut header_bytes = vec![0u8; header_size];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("read header from {}: {}", path.display(), e))?;
        let header_str = String::from_utf8(header_bytes)
            .map_err(|e| format!("parse UTF-8 header: {}", e))?;

        // Parse JSON manually (no external deps)
        let tensors = Self::parse_header(&header_str, &path)?;

        // Read remaining data (tensor bytes)
        let mut data = Vec::new();
        file.read_to_end(&mut data)
            .map_err(|e| format!("read tensor data from {}: {}", path.display(), e))?;

        eprintln!(
            "[Safetensors] {} → {} tensors, {} MB data",
            path.file_name().unwrap_or_default().to_string_lossy(),
            tensors.len(),
            data.len() / (1024 * 1024),
        );

        Ok(Self { path, data, tensors })
    }

    /// Get tensor data bytes for a given tensor info.
    pub fn get_tensor_bytes(&self, info: &TensorInfo) -> Result<&[u8], String> {
        let (start, end) = info.data_offsets;
        let start = start as usize;
        let end = end as usize;
        if end > self.data.len() {
            return Err(format!(
                "tensor {} offsets [{}, {}) exceed data size {}",
                info.name, start, end, self.data.len()
            ));
        }
        Ok(&self.data[start..end])
    }

    /// Find a tensor by name.
    pub fn find_tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// List all tensor names.
    pub fn names(&self) -> Vec<&str> {
        self.tensors.iter().map(|t| t.name.as_str()).collect()
    }

    /// Manual JSON parser (no serde dependency).
    fn parse_header(json: &str, path: &Path) -> Result<Vec<TensorInfo>, String> {
        let mut tensors = Vec::new();

        // Find the outer { ... } block
        let json = json.trim();
        if !json.starts_with('{') || !json.ends_with('}') {
            return Err(format!("invalid safetensors header in {}", path.display()));
        }

        // Simple state machine parser for the expected JSON structure:
        // { "name": {"dtype": "X", "shape": [...], "data_offsets": [N, M]}, ... }
        let chars: Vec<char> = json.chars().collect();
        let mut pos = 1; // skip opening {

        while pos < chars.len() {
            // Skip whitespace
            while pos < chars.len() && chars[pos].is_whitespace() { pos += 1; }
            if pos >= chars.len() || chars[pos] == '}' { break; }

            // Skip comma
            if chars[pos] == ',' { pos += 1; continue; }

            // Parse tensor name: "name"
            if chars[pos] != '"' {
                return Err(format!("expected '\"' at pos {} in {}", pos, path.display()));
            }
            pos += 1;
            let name_start = pos;
            while pos < chars.len() && chars[pos] != '"' { pos += 1; }
            let name: String = chars[name_start..pos].iter().collect();
            pos += 1; // skip closing "

            // Skip whitespace and colon
            while pos < chars.len() && (chars[pos].is_whitespace() || chars[pos] == ':') { pos += 1; }

            // Parse tensor info object: {dtype, shape, data_offsets}
            if chars[pos] != '{' {
                return Err(format!("expected '{{' for tensor {} at pos {}", name, pos));
            }
            pos += 1;

            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut offsets = (0u64, 0u64);

            while pos < chars.len() && chars[pos] != '}' {
                // Skip whitespace and commas
                while pos < chars.len() && (chars[pos].is_whitespace() || chars[pos] == ',') { pos += 1; }
                if chars[pos] == '}' { break; }

                // Parse key
                if chars[pos] != '"' {
                    return Err(format!("expected key '\"' at pos {} in tensor {}", pos, name));
                }
                pos += 1;
                let key_start = pos;
                while pos < chars.len() && chars[pos] != '"' { pos += 1; }
                let key: String = chars[key_start..pos].iter().collect();
                pos += 1; // skip "

                // Skip : and whitespace
                while pos < chars.len() && (chars[pos].is_whitespace() || chars[pos] == ':') { pos += 1; }

                match key.as_str() {
                    "dtype" => {
                        // Parse string value
                        if chars[pos] != '"' {
                            return Err(format!("expected '\"' for dtype at pos {}", pos));
                        }
                        pos += 1;
                        let val_start = pos;
                        while pos < chars.len() && chars[pos] != '"' { pos += 1; }
                        dtype = chars[val_start..pos].iter().collect();
                        pos += 1;
                    }
                    "shape" => {
                        // Parse array: [N, M, ...]
                        if chars[pos] != '[' {
                            return Err(format!("expected '[' for shape at pos {}", pos));
                        }
                        pos += 1;
                        while pos < chars.len() && chars[pos] != ']' {
                            while pos < chars.len() && (chars[pos].is_whitespace() || chars[pos] == ',') { pos += 1; }
                            if chars[pos] == ']' { break; }
                            let num_start = pos;
                            while pos < chars.len() && (chars[pos].is_ascii_digit() || chars[pos] == '-') { pos += 1; }
                            let num_str: String = chars[num_start..pos].iter().collect();
                            if let Ok(n) = num_str.parse::<usize>() {
                                shape.push(n);
                            }
                        }
                        if pos < chars.len() { pos += 1; } // skip ]
                    }
                    "data_offsets" => {
                        // Parse array: [start, end]
                        if chars[pos] != '[' {
                            return Err(format!("expected '[' for data_offsets at pos {}", pos));
                        }
                        pos += 1;
                        let mut vals = Vec::new();
                        while pos < chars.len() && chars[pos] != ']' {
                            while pos < chars.len() && (chars[pos].is_whitespace() || chars[pos] == ',') { pos += 1; }
                            if chars[pos] == ']' { break; }
                            let num_start = pos;
                            while pos < chars.len() && (chars[pos].is_ascii_digit() || chars[pos] == '-') { pos += 1; }
                            let num_str: String = chars[num_start..pos].iter().collect();
                            if let Ok(n) = num_str.parse::<u64>() {
                                vals.push(n);
                            }
                        }
                        if pos < chars.len() { pos += 1; } // skip ]
                        if vals.len() >= 2 {
                            offsets = (vals[0], vals[1]);
                        }
                    }
                    _ => {
                        // Skip unknown values (string, number, array, object)
                        Self::skip_value(&chars, &mut pos);
                    }
                }
            }
            if pos < chars.len() { pos += 1; } // skip }

            tensors.push(TensorInfo {
                name,
                dtype,
                shape,
                data_offsets: offsets,
            });
        }

        Ok(tensors)
    }

    /// Skip a JSON value (string, number, array, object, true, false, null).
    fn skip_value(chars: &[char], pos: &mut usize) {
        if *pos >= chars.len() { return; }
        match chars[*pos] {
            '"' => {
                *pos += 1;
                while *pos < chars.len() && chars[*pos] != '"' { *pos += 1; }
                if *pos < chars.len() { *pos += 1; }
            }
            '[' => {
                *pos += 1;
                let mut depth = 1;
                while *pos < chars.len() && depth > 0 {
                    if chars[*pos] == '[' { depth += 1; }
                    if chars[*pos] == ']' { depth -= 1; }
                    *pos += 1;
                }
            }
            '{' => {
                *pos += 1;
                let mut depth = 1;
                while *pos < chars.len() && depth > 0 {
                    if chars[*pos] == '{' { depth += 1; }
                    if chars[*pos] == '}' { depth -= 1; }
                    *pos += 1;
                }
            }
            _ => {
                // number, true, false, null
                while *pos < chars.len()
                    && !chars[*pos].is_whitespace()
                    && chars[*pos] != ','
                    && chars[*pos] != '}'
                    && chars[*pos] != ']'
                {
                    *pos += 1;
                }
            }
        }
    }
}

/// Load weights from safetensors file(s) into Ignis BF16 GPU tensors.
///
/// Returns a map of tensor name → (shape, Arc<GpuBuffer>) where the buffer contains
/// the raw bf16 data ready for GEMM and other operations.
///
/// Note: Only BF16 tensors are loaded. F32 tensors are skipped (use get_or_create_bf16
/// for f32→bf16 conversion if needed).
#[cfg(feature = "rocm")]
pub fn load_safetensors_bf16(
    runtime: &std::sync::Arc<crate::ignis::gpu_context::GpuRuntime>,
    path: impl AsRef<std::path::Path>,
) -> Result<std::collections::HashMap<String, (Vec<usize>, std::sync::Arc<crate::kfd::GpuBuffer>)>, String> {
    use std::sync::Arc;
    use crate::kfd::GpuBuffer;

    let st = SafetensorsFile::load(path)?;
    let mut result = std::collections::HashMap::new();

    for tensor in &st.tensors {
        let bytes = st.get_tensor_bytes(tensor)?;

        // Only load BF16 tensors directly
        if tensor.dtype != "BF16" {
            continue;
        }

        // Direct upload: bf16 data is already in the right format
        let buf = runtime.device.alloc_vram(bytes.len())?;
        buf.write_bytes(0, bytes);
        result.insert(tensor.name.clone(), (tensor.shape.clone(), Arc::new(buf)));
    }

    eprintln!("[Safetensors] Loaded {} BF16 tensors into VRAM", result.len());
    Ok(result)
}

/// Load safetensors weights directly into Ignis Tensor objects.
///
/// Returns a map of tensor name → Tensor where the Tensor wraps the GPU buffer
/// containing the raw bf16 data. This is the bridge between raw safetensors files
/// and the Ignis autodiff framework.
///
/// # Example
/// ```ignore
/// let tensors = load_safetensors_tensors(&runtime, "model-00001-of-00003.safetensors")?;
/// let embed_weight = tensors.get("model.embed_tokens.weight").unwrap();
/// ```
#[cfg(feature = "rocm")]
pub fn load_safetensors_tensors(
    runtime: &std::sync::Arc<crate::ignis::gpu_context::GpuRuntime>,
    path: impl AsRef<std::path::Path>,
) -> Result<std::collections::HashMap<String, crate::ignis::tensor::Tensor>, String> {
    use std::sync::Arc;
    use crate::ignis::tensor::{Tensor, DType};

    let raw_map = load_safetensors_bf16(runtime, path)?;
    let mut result = std::collections::HashMap::new();

    for (name, (shape, buf)) in raw_map {
        let tensor = crate::ignis::tensor::Tensor::from_buffer(buf, runtime, &shape, crate::ignis::tensor::DType::BF16, &name);
        result.insert(name, tensor);
    }

    Ok(result)
}

/// Load safetensors weights into a complete Ignis LanguageModel.
///
/// This function:
/// 1. Parses the safetensors file(s)
/// 2. Maps Qwen3 weight names to Ignis layer fields
/// 3. Creates Tensor objects from the raw GPU buffers
/// 4. Assigns them to the model's layers
///
/// # Arguments
/// * `runtime` - GPU runtime for VRAM allocation
/// * `paths` - List of safetensors file paths (for sharded models)
/// * `model` - Target LanguageModel to load weights into
///
/// # Note
/// The model must already be constructed with the correct architecture
/// (dim, n_layers, vocab_size, etc.) matching the safetensors file.
#[cfg(feature = "rocm")]
pub fn load_qwen3_into_model(
    runtime: &std::sync::Arc<crate::ignis::gpu_context::GpuRuntime>,
    paths: &[impl AsRef<std::path::Path>],
    model: &mut crate::ignis::nn::model::LanguageModel,
) -> Result<(), String> {
    load_weights(runtime, paths, model, false)
}

#[cfg(feature = "rocm")]
fn load_weights(
    runtime: &std::sync::Arc<crate::ignis::gpu_context::GpuRuntime>,
    paths: &[impl AsRef<std::path::Path>],
    model: &mut crate::ignis::nn::model::LanguageModel,
    inference: bool,
) -> Result<(), String> {
    use crate::ignis::tensor::Tensor;
    use std::sync::Arc;

    // Load all safetensors files into CPU memory ONCE. All weight
    // conversions/transposes happen on CPU bytes and upload in one fast
    // memcpy pass. (Reading GPU buffers from host is ~10 MB/s on this
    // machine due to uncached BAR mapping, which previously made model
    // load take ~3 minutes.)
    let _t_all = std::time::Instant::now();
    let mut files: Vec<SafetensorsFile> = Vec::new();
    for path in paths {
        files.push(SafetensorsFile::load(path)?);
    }
    let mut lookup: std::collections::HashMap<String, (usize, usize)> = std::collections::HashMap::new();
    for (fi, f) in files.iter().enumerate() {
        for (ti, t) in f.tensors.iter().enumerate() {
            lookup.insert(t.name.clone(), (fi, ti));
        }
    }
    let find = |name: &str| -> Option<(&[u8], &[usize])> {
        let &(fi, ti) = lookup.get(name)?;
        let f = &files[fi];
        let t = &f.tensors[ti];
        if t.dtype != "BF16" {
            return None;
        }
        let bytes = f.get_tensor_bytes(t).ok()?;
        Some((bytes, t.shape.as_slice()))
    };
    let find_required = |name: &str| -> Result<(&[u8], &[usize]), String> {
        find(name).ok_or_else(|| format!("missing or non-BF16 tensor {}", name))
    };

    // Refuse incomplete checkpoints before any fused dispatch can fall
    // back to an individual projection without a master weight.
    if inference {
        let c = &model.config;
        let check = |name: &str, expected: &[usize]| -> Result<(), String> {
            let (bytes, shape) = find_required(name)?;
            if shape != expected || bytes.len() != 2 * expected.iter().product::<usize>() {
                return Err(format!("invalid BF16 shape or size for {name}, expected {expected:?}"));
            }
            Ok(())
        };
        let h = c.hidden_size;
        check("model.embed_tokens.weight", &[c.vocab_size, h])?;
        if !c.tie_word_embeddings { check("lm_head.weight", &[c.vocab_size, h])?; }
        check("model.norm.weight", &[h])?;
        for i in 0..c.num_layers {
            for (name, n) in [("input_layernorm", h), ("post_attention_layernorm", h),
                              ("self_attn.q_norm", c.head_dim()), ("self_attn.k_norm", c.head_dim())] {
                check(&format!("model.layers.{i}.{name}.weight"), &[n])?;
            }
        }
    }

    // Helpers ---------------------------------------------------------------
    fn bf16_bytes_to_f32_vec(raw: &[u8]) -> Vec<f32> {
        let n = raw.len() / 2;
        let mut out = vec![0f32; n];
        for i in 0..n {
            let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
            out[i] = f32::from_bits((bits as u32) << 16);
        }
        out
    }

    // Transpose HF weight [M, N] bf16 bytes → f32 [N, M] and upload.
    fn transpose_bf16_cpu(
        raw: &[u8],
        m: usize,
        n: usize,
        runtime: &Arc<crate::ignis::gpu_context::GpuRuntime>,
    ) -> crate::ignis::tensor::Tensor {
        assert_eq!(raw.len(), m * n * 2, "transpose_bf16_cpu: size mismatch");
        let mut out = vec![0f32; m * n];
        for i in 0..m {
            let row = &raw[i * n * 2..(i + 1) * n * 2];
            for j in 0..n {
                let bits = u16::from_le_bytes([row[j * 2], row[j * 2 + 1]]);
                out[j * m + i] = f32::from_bits((bits as u32) << 16);
            }
        }
        let buf = runtime.upload_f32(&out).expect("transpose upload");
        Tensor::from_buffer(
            Arc::new(buf), runtime, &[n, m],
            crate::ignis::tensor::DType::F32, "transposed",
        )
    }

    fn upload_f32_vec(
        raw: &[u8],
        runtime: &Arc<crate::ignis::gpu_context::GpuRuntime>,
        shape: &[usize],
        label: &str,
    ) -> crate::ignis::tensor::Tensor {
        let data = bf16_bytes_to_f32_vec(raw);
        let buf = runtime.upload_f32(&data).expect("f32 upload");
        Tensor::from_buffer(
            Arc::new(buf), runtime, shape,
            crate::ignis::tensor::DType::F32, label,
        )
    }

    // Upload HF [N, K] bf16 bytes as padded bf16 GEMM weight [N_pad, K_pad].
    fn upload_padded_bf16(
        raw: &[u8],
        n: usize,
        k: usize,
        runtime: &Arc<crate::ignis::gpu_context::GpuRuntime>,
    ) -> Result<crate::kfd::GpuBuffer, String> {
        let tile_n = 64usize;
        let tile_k = 16usize;
        let n_pad = (n + tile_n - 1) / tile_n * tile_n;
        let k_pad = (k + tile_k - 1) / tile_k * tile_k;
        let dst_bytes = n_pad * k_pad * 2;
        let dst = runtime.device.alloc_vram(dst_bytes)?;
        if n_pad == n && k_pad == k {
            // Most dims (1024/2048/3072/4096/6144/151936) need no padding.
            dst.write_bytes(0, raw);
        } else {
            let mut padded = vec![0u8; dst_bytes];
            let row_bytes = k * 2;
            for row in 0..n {
                let src_off = row * row_bytes;
                let dst_off = row * k_pad * 2;
                padded[dst_off..dst_off + row_bytes]
                    .copy_from_slice(&raw[src_off..src_off + row_bytes]);
            }
            dst.write_bytes(0, &padded);
        }
        Ok(dst)
    }

    // Assign embedding weights (upload raw bf16 table only, no f32 copy)
    {
        let (embed_raw, embed_shape) = find_required("model.embed_tokens.weight")?;
        let shape = embed_shape.to_vec();
        let buf = runtime.device.alloc_vram(embed_raw.len())?;
        buf.write_bytes(0, embed_raw);
        model.embedding.weight = Tensor::from_buffer(
            Arc::new(buf), runtime, &shape,
            crate::ignis::tensor::DType::BF16, "model.embed_tokens.weight",
        );
        eprintln!("[Safetensors] Assigned model.embed_tokens.weight");
    }

    // Assign layer weights
    for (layer_idx, layer) in model.layers.iter_mut().enumerate() {
        let prefix = format!("model.layers.{}", layer_idx);

        fn assign_weight_fast(
            layer_linear: &mut crate::ignis::nn::linear::Linear,
            raw: &[u8],
            shape: &[usize],
            runtime: &Arc<crate::ignis::gpu_context::GpuRuntime>,
        ) {
            let n = shape[0]; // out_features
            let k = shape[1]; // in_features
            layer_linear.weight = transpose_bf16_cpu(raw, n, k, runtime);
        }

        for (suffix, linear) in [
            ("self_attn.q_proj.weight", &mut layer.wq),
            ("self_attn.k_proj.weight", &mut layer.wk),
            ("self_attn.v_proj.weight", &mut layer.wv),
            ("self_attn.o_proj.weight", &mut layer.wo),
            ("mlp.gate_proj.weight", &mut layer.w_gate),
            ("mlp.up_proj.weight", &mut layer.w_up),
            ("mlp.down_proj.weight", &mut layer.w_down),
        ] {
            let key = format!("{}.{}", prefix, suffix);
            if inference {
                let (raw, shape) = find_required(&key)?;
                let (n, k) = (linear.out_features, linear.in_features);
                if shape != [n, k] || raw.len() != n * k * 2 {
                    return Err(format!("invalid projection {key}"));
                }
                if matches!(suffix, "self_attn.o_proj.weight" | "mlp.down_proj.weight") {
                    linear.set_cached_wt_bf16(upload_padded_bf16(raw, n, k, runtime)?);
                }
            } else if let Some((raw, shape)) = find(&key) {
                assign_weight_fast(linear, raw, shape, runtime);
            }
        }

        // RMSNorm gammas — f32 at load time
        if let Some((raw, shape)) = find(&format!("{}.input_layernorm.weight", prefix)) {
            layer.attn_norm_gamma = upload_f32_vec(raw, runtime, shape, "attn_norm_gamma");
        }
        if let Some((raw, shape)) = find(&format!("{}.post_attention_layernorm.weight", prefix)) {
            layer.ffn_norm_gamma = upload_f32_vec(raw, runtime, shape, "ffn_norm_gamma");
        }
        if let Some((raw, shape)) = find(&format!("{}.self_attn.q_norm.weight", prefix)) {
            layer.q_norm_gamma = upload_f32_vec(raw, runtime, shape, "q_norm_gamma");
        }
        if let Some((raw, shape)) = find(&format!("{}.self_attn.k_norm.weight", prefix)) {
            layer.k_norm_gamma = upload_f32_vec(raw, runtime, shape, "k_norm_gamma");
        }

        // Fused QKV bf16 weight
        {
            let q = find(&format!("{}.self_attn.q_proj.weight", prefix));
            let k = find(&format!("{}.self_attn.k_proj.weight", prefix));
            let v = find(&format!("{}.self_attn.v_proj.weight", prefix));
            if let (Some((qr, qs)), Some((kr, ks)), Some((vr, _))) = (q, k, v) {
                let k_dim = qs[1];
                let n_fused = qs[0] + 2 * ks[0];
                let mut fused = Vec::with_capacity(n_fused * k_dim * 2);
                fused.extend_from_slice(qr);
                fused.extend_from_slice(kr);
                fused.extend_from_slice(vr);
                let wt = upload_padded_bf16(&fused, n_fused, k_dim, runtime)?;
                layer.set_wqkv_bf16(wt);
                eprintln!("[Safetensors] L{}: fused QKV bf16 [{}] → [{}]", layer_idx, n_fused, k_dim);
            }
        }

        // Fused Gate+Up bf16 weight
        {
            let g = find(&format!("{}.mlp.gate_proj.weight", prefix));
            let u = find(&format!("{}.mlp.up_proj.weight", prefix));
            if let (Some((gr, gs)), Some((ur, _))) = (g, u) {
                let k_dim = gs[1];
                let n_fused = 2 * gs[0];
                let mut fused = Vec::with_capacity(n_fused * k_dim * 2);
                fused.extend_from_slice(gr);
                fused.extend_from_slice(ur);
                let wt = upload_padded_bf16(&fused, n_fused, k_dim, runtime)?;
                layer.set_wgu_bf16(wt);
                eprintln!("[Safetensors] L{}: fused Gate+Up bf16 [{}] → [{}]", layer_idx, n_fused, k_dim);
            }
        }

        // Pre-build the remaining bf16 GEMM caches (wo, w_down) now so
        // inference never triggers a lazy transpose/upload inside an async
        // prefill epoch.
        let _ = layer.wo.get_cached_wt_bf16();
        let _ = layer.w_down.get_cached_wt_bf16();

        eprintln!("[Safetensors] Assigned layer {}", layer_idx);
    }

    // Final norm
    if let Some((raw, shape)) = find("model.norm.weight") {
        model.final_norm_gamma = upload_f32_vec(raw, runtime, shape, "final_norm_gamma");
        eprintln!("[Safetensors] Assigned model.norm.weight (f32)");
    }

    // LM head
    if model.config.tie_word_embeddings {
        model.tie_lm_head();
        let (embed_raw, embed_shape) = find_required("model.embed_tokens.weight")?;
        let n = embed_shape[0];
        let k = embed_shape[1];
        if inference && n % 64 == 0 && k % 16 == 0 {
            model.lm_head.share_bf16(model.embedding.weight.buffer_arc().clone());
        } else {
            model.lm_head.set_cached_wt_bf16(upload_padded_bf16(embed_raw, n, k, runtime)?);
        }
        eprintln!("[Safetensors] Tied lm_head.weight → embedding.weight (bf16 cached)");
    } else if let Some((raw, shape)) = find("lm_head.weight") {
        if inference {
            model.lm_head.set_cached_wt_bf16(upload_padded_bf16(raw, shape[0], shape[1], runtime)?);
        } else {
            model.lm_head.weight = transpose_bf16_cpu(raw, shape[0], shape[1], runtime);
        }
        eprintln!("[Safetensors] Assigned lm_head.weight (transposed)");
    }

    if std::env::var("T0_LOAD_TIMING").is_ok() {
        eprintln!("[load-timing] total load: {:.2}s", _t_all.elapsed().as_secs_f64());
    }
    eprintln!("[Safetensors] Model weight loading complete!");
    Ok(())
}

/// Discover safetensors files in a model directory.
///
/// Returns paths sorted by filename (handles sharded models like
/// `model-00001-of-00003.safetensors`).
pub fn discover_safetensors_files(dir: &str) -> Result<Vec<std::path::PathBuf>, String> {
    let dir_path = std::path::Path::new(dir);
    if !dir_path.is_dir() {
        return Err(format!("{} is not a directory", dir));
    }

    let mut files: Vec<std::path::PathBuf> = Vec::new();
    let entries = std::fs::read_dir(dir_path)
        .map_err(|e| format!("read_dir {}: {}", dir, e))?;

    for entry in entries {
        let entry = entry.map_err(|e| format!("read_dir entry: {}", e))?;
        let path = entry.path();
        if path.extension().map_or(false, |ext| ext == "safetensors") {
            files.push(path);
        }
    }

    files.sort();
    if files.is_empty() {
        return Err(format!("no .safetensors files found in {}", dir));
    }

    eprintln!("[Safetensors] Found {} safetensors file(s) in {}", files.len(), dir);
    Ok(files)
}

/// Load Qwen3 model from a directory path.
///
/// 1. Reads config.json from the directory
/// 2. Discovers all .safetensors files
/// 3. Constructs LanguageModel from config
/// 4. Loads weights into the model
pub fn load_qwen3_model_from_dir(
    runtime: &std::sync::Arc<crate::ignis::gpu_context::GpuRuntime>,
    dir: &str,
) -> Result<crate::ignis::nn::model::LanguageModel, String> {
    use crate::ignis::nn::config::Qwen3Config;

    let config = Qwen3Config::from_file(dir)?;
    eprintln!("[Safetensors] Model config: {} layers, {} hidden, {} heads ({} kv), vocab {}",
        config.num_layers, config.hidden_size, config.num_attention_heads,
        config.num_key_value_heads, config.vocab_size);

    let mut model = crate::ignis::nn::model::LanguageModel::from_config(runtime, &config)?;
    let paths = discover_safetensors_files(dir)?;
    load_qwen3_into_model(runtime, &paths, &mut model)?;

    // Note: tie_word_embeddings is handled inside load_qwen3_into_model
    // (lm_head.weight is loaded from file and transposed, or tied to embedding)

    Ok(model)
}

/// Inference-only handle. Never expose the underlying training interface.
#[cfg(feature = "rocm")]
pub struct Qwen3Inference(crate::ignis::nn::model::LanguageModel);

#[cfg(feature = "rocm")]
impl Qwen3Inference {
    pub fn config(&self) -> &crate::ignis::nn::config::Qwen3Config { &self.0.config }

    /// Logical checkpoint size, independent of fused storage and weight sharing.
    pub fn param_count(&self) -> usize {
        let c = self.config();
        let h = c.hidden_size;
        let projections = h * (2 * c.q_dim() + 2 * c.kv_dim() + 3 * c.intermediate_size);
        let norm = 2 * (h + c.head_dim());
        let tables = if c.tie_word_embeddings { 1 } else { 2 };
        c.num_layers * (projections + norm) + h + tables * h * c.vocab_size
    }

    pub fn generate(
        &mut self, ids: &[u32], max_tokens: usize, temperature: f32, top_p: f32,
        eos_id: u32, cache: &mut crate::ignis::kv_cache::KvCache,
    ) -> Result<Vec<u32>, String> {
        check_inference_mode()?;
        self.0.generate(ids, max_tokens, temperature, top_p, eos_id, cache)
    }

    pub fn forward_prefill(
        &mut self, ids: &[u32], cache: &mut crate::ignis::kv_cache::KvCache,
    ) -> Result<crate::ignis::tensor::Tensor, String> {
        check_inference_mode()?;
        self.0.forward_prefill(ids, cache)
    }

    pub fn forward_decode(
        &mut self, token: u32, pos: usize, cache: &mut crate::ignis::kv_cache::KvCache,
    ) -> Result<crate::ignis::tensor::Tensor, String> {
        check_inference_mode()?;
        self.0.forward_decode(token, pos, cache)
    }
}

#[cfg(feature = "rocm")]
fn check_inference_mode() -> Result<(), String> {
    if std::env::var("T0_PRECISE").as_deref() == Ok("1") {
        return Err("T0_PRECISE requires load_qwen3_model_from_dir".into());
    }
    Ok(())
}

/// Load BF16 projections directly. Preserve the original loader for training
/// and for explicit benchmark comparisons with T0_KEEP_F32_WEIGHTS=1.
#[cfg(feature = "rocm")]
pub fn load_qwen3_inference(
    runtime: &std::sync::Arc<crate::ignis::gpu_context::GpuRuntime>, dir: &str,
) -> Result<Qwen3Inference, String> {
    check_inference_mode()?;
    if std::env::var("T0_KEEP_F32_WEIGHTS").as_deref() == Ok("1") {
        return load_qwen3_model_from_dir(runtime, dir).map(Qwen3Inference);
    }
    let config = crate::ignis::nn::config::Qwen3Config::from_file(dir)?;
    let paths = discover_safetensors_files(dir)?;
    let mut model = crate::ignis::nn::model::LanguageModel::build(runtime, &config, true)?;
    load_weights(runtime, &paths, &mut model, true)?;
    Ok(Qwen3Inference(model))
}

/// Qwen3 weight name mapping: safetensors name → Ignis layer path.
///
/// Qwen3 naming convention:
/// - model.embed_tokens.weight → embedding.weight
/// - model.layers.{N}.input_layernorm.weight → layers.{N}.attn_norm.weight
/// - model.layers.{N}.self_attn.q_proj.weight → layers.{N}.attn.q_proj.weight
/// - model.layers.{N}.self_attn.k_proj.weight → layers.{N}.attn.k_proj.weight
/// - model.layers.{N}.self_attn.v_proj.weight → layers.{N}.attn.v_proj.weight
/// - model.layers.{N}.self_attn.o_proj.weight → layers.{N}.attn.o_proj.weight
/// - model.layers.{N}.post_attention_layernorm.weight → layers.{N}.ffn_norm.weight
/// - model.layers.{N}.mlp.gate_proj.weight → layers.{N}.ffn.gate_proj.weight
/// - model.layers.{N}.mlp.up_proj.weight → layers.{N}.ffn.up_proj.weight
/// - model.layers.{N}.mlp.down_proj.weight → layers.{N}.ffn.down_proj.weight
/// - model.norm.weight → final_norm.weight
/// - lm_head.weight → lm_head.weight
pub fn qwen3_weight_map(safetensors_name: &str) -> Option<String> {
    // Exact mappings
    if safetensors_name == "model.embed_tokens.weight" {
        return Some("embedding.weight".to_string());
    }
    if safetensors_name == "model.norm.weight" {
        return Some("final_norm.weight".to_string());
    }
    if safetensors_name == "lm_head.weight" {
        return Some("lm_head.weight".to_string());
    }

    // Layer-level patterns: model.layers.{N}.XXX
    let prefix = "model.layers.";
    if let Some(rest) = safetensors_name.strip_prefix(prefix) {
        // Parse layer index
        if let Some(dot_pos) = rest.find('.') {
            if let Ok(layer_idx) = rest[..dot_pos].parse::<usize>() {
                let sub = &rest[dot_pos + 1..];

                let mapped = match sub {
                    "input_layernorm.weight" => format!("layers.{}.attn_norm.weight", layer_idx),
                    "post_attention_layernorm.weight" => format!("layers.{}.ffn_norm.weight", layer_idx),
                    "self_attn.q_proj.weight" => format!("layers.{}.attn.q_proj.weight", layer_idx),
                    "self_attn.k_proj.weight" => format!("layers.{}.attn.k_proj.weight", layer_idx),
                    "self_attn.v_proj.weight" => format!("layers.{}.attn.v_proj.weight", layer_idx),
                    "self_attn.o_proj.weight" => format!("layers.{}.attn.o_proj.weight", layer_idx),
                    "self_attn.q_norm.weight" => format!("layers.{}.attn.q_norm.weight", layer_idx),
                    "self_attn.k_norm.weight" => format!("layers.{}.attn.k_norm.weight", layer_idx),
                    "mlp.gate_proj.weight" => format!("layers.{}.ffn.gate_proj.weight", layer_idx),
                    "mlp.up_proj.weight" => format!("layers.{}.ffn.up_proj.weight", layer_idx),
                    "mlp.down_proj.weight" => format!("layers.{}.ffn.down_proj.weight", layer_idx),
                    _ => return None,
                };
                return Some(mapped);
            }
        }
    }

    None
}

/// Validate that a safetensors file contains the expected Qwen3 structure.
pub fn validate_qwen3_structure(st: &SafetensorsFile) -> Result<(), String> {
    let names: std::collections::HashSet<&str> = st.tensors.iter().map(|t| t.name.as_str()).collect();

    // Check embedding
    if !names.contains("model.embed_tokens.weight") {
        return Err("missing model.embed_tokens.weight".to_string());
    }

    // Check at least one layer
    let has_layer = names.iter().any(|n| n.starts_with("model.layers.0."));
    if !has_layer {
        return Err("missing model.layers.0.* tensors".to_string());
    }

    // Check final norm
    if !names.contains("model.norm.weight") {
        return Err("missing model.norm.weight".to_string());
    }

    // Count layers
    let mut max_layer = 0;
    for name in &names {
        if let Some(rest) = name.strip_prefix("model.layers.") {
            if let Some(dot) = rest.find('.') {
                if let Ok(idx) = rest[..dot].parse::<usize>() {
                    if idx > max_layer {
                        max_layer = idx;
                    }
                }
            }
        }
    }

    eprintln!("[Safetensors] Validated Qwen3 structure: {} layers found", max_layer + 1);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_simple_header() {
        let json = r#"{"tensor1": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]}, "tensor2": {"dtype": "F32", "shape": [4], "data_offsets": [12, 28]}}"#;
        let tensors = SafetensorsFile::parse_header(json, Path::new("test.safetensors")).unwrap();
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors[0].name, "tensor1");
        assert_eq!(tensors[0].dtype, "BF16");
        assert_eq!(tensors[0].shape, vec![2, 3]);
        assert_eq!(tensors[0].data_offsets, (0, 12));
        assert_eq!(tensors[1].name, "tensor2");
        assert_eq!(tensors[1].dtype, "F32");
        assert_eq!(tensors[1].shape, vec![4]);
    }

    #[test]
    fn test_qwen3_weight_map() {
        assert_eq!(
            qwen3_weight_map("model.embed_tokens.weight"),
            Some("embedding.weight".to_string())
        );
        assert_eq!(
            qwen3_weight_map("model.layers.0.self_attn.q_proj.weight"),
            Some("layers.0.attn.q_proj.weight".to_string())
        );
        assert_eq!(
            qwen3_weight_map("model.layers.5.mlp.gate_proj.weight"),
            Some("layers.5.ffn.gate_proj.weight".to_string())
        );
        assert_eq!(
            qwen3_weight_map("model.norm.weight"),
            Some("final_norm.weight".to_string())
        );
        assert_eq!(qwen3_weight_map("unknown.tensor"), None);
    }

    /// Creates a synthetic safetensors file for testing.
    fn create_test_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        use std::io::Write;

        // Build JSON header and collect tensor data
        let mut json_parts = Vec::new();
        let mut data = Vec::new();
        let mut offset = 0u64;

        for (name, dtype, shape, tensor_data) in tensors {
            let shape_str = shape.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(", ");
            let end_offset = offset + tensor_data.len() as u64;
            json_parts.push(format!(
                r#""{}": {{"dtype": "{}", "shape": [{}], "data_offsets": [{}, {}]}}"#,
                name, dtype, shape_str, offset, end_offset
            ));
            data.extend_from_slice(tensor_data);
            offset = end_offset;
        }

        let json = format!("{{{}}}", json_parts.join(", "));
        let header_bytes = json.as_bytes();
        let header_size = header_bytes.len() as u64;

        // Write file: [8-byte header_size][JSON header][tensor data]
        let mut file = File::create(path).expect("create test safetensors file");
        file.write_all(&header_size.to_le_bytes()).expect("write header size");
        file.write_all(header_bytes).expect("write header");
        file.write_all(&data).expect("write tensor data");
        file.flush().expect("flush test file");
    }

    #[test]
    fn test_load_synthetic_safetensors() {
        use std::fs;

        let tmp_dir = std::env::temp_dir();
        let path = tmp_dir.join("test_model.safetensors");

        // Create a mini Qwen3-like safetensors file with BF16 data
        // BF16 is 2 bytes per element
        let embed_data: Vec<u8> = (0..16).map(|i| i as u8).collect(); // 8 elements × 2 bytes
        let q_proj_data: Vec<u8> = (0..32).map(|i| i as u8).collect(); // 16 elements × 2 bytes
        let k_proj_data: Vec<u8> = (0..32).map(|i| i as u8).collect();
        let v_proj_data: Vec<u8> = (0..32).map(|i| i as u8).collect();
        let norm_data: Vec<u8> = (0..4).map(|i| i as u8).collect(); // 2 elements × 2 bytes

        create_test_safetensors(&path, &[
            ("model.embed_tokens.weight", "BF16", &[2, 4], &embed_data),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", &[4, 4], &q_proj_data),
            ("model.layers.0.self_attn.k_proj.weight", "BF16", &[4, 4], &k_proj_data),
            ("model.layers.0.self_attn.v_proj.weight", "BF16", &[4, 4], &v_proj_data),
            ("model.norm.weight", "BF16", &[2], &norm_data),
        ]);

        // Load and verify
        let st = SafetensorsFile::load(&path).expect("load test safetensors");
        assert_eq!(st.tensors.len(), 5);

        // Verify embed_tokens
        let embed = st.find_tensor("model.embed_tokens.weight").expect("find embed");
        assert_eq!(embed.dtype, "BF16");
        assert_eq!(embed.shape, vec![2, 4]);
        let embed_bytes = st.get_tensor_bytes(embed).expect("get embed bytes");
        assert_eq!(embed_bytes, &embed_data);

        // Verify q_proj
        let q_proj = st.find_tensor("model.layers.0.self_attn.q_proj.weight").expect("find q_proj");
        assert_eq!(q_proj.shape, vec![4, 4]);
        let q_bytes = st.get_tensor_bytes(q_proj).expect("get q_proj bytes");
        assert_eq!(q_bytes, &q_proj_data);

        // Verify weight mapping
        assert_eq!(
            qwen3_weight_map("model.embed_tokens.weight"),
            Some("embedding.weight".to_string())
        );
        assert_eq!(
            qwen3_weight_map("model.layers.0.self_attn.q_proj.weight"),
            Some("layers.0.attn.q_proj.weight".to_string())
        );
        assert_eq!(
            qwen3_weight_map("model.norm.weight"),
            Some("final_norm.weight".to_string())
        );

        // Validate Qwen3 structure
        validate_qwen3_structure(&st).expect("valid Qwen3 structure");

        // Cleanup
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn test_validate_qwen3_missing_embed() {
        let tmp_dir = std::env::temp_dir();
        let path = tmp_dir.join("test_incomplete.safetensors");

        // Missing embed_tokens.weight
        let weight_data: Vec<u8> = (0..16).map(|i| i as u8).collect();
        create_test_safetensors(&path, &[
            ("model.layers.0.self_attn.q_proj.weight", "BF16", &[4, 4], &weight_data),
            ("model.norm.weight", "BF16", &[2], &weight_data[..4]),
        ]);

        let st = SafetensorsFile::load(&path).expect("load test file");
        let result = validate_qwen3_structure(&st);
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("embed_tokens"));

        // Cleanup
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_qwen3_weight_map_all_keys() {
        // Verify all expected Qwen3 weight names map correctly
        let expected = vec![
            ("model.embed_tokens.weight", "embedding.weight"),
            ("model.layers.0.input_layernorm.weight", "layers.0.attn_norm.weight"),
            ("model.layers.0.post_attention_layernorm.weight", "layers.0.ffn_norm.weight"),
            ("model.layers.0.self_attn.q_proj.weight", "layers.0.attn.q_proj.weight"),
            ("model.layers.0.self_attn.k_proj.weight", "layers.0.attn.k_proj.weight"),
            ("model.layers.0.self_attn.v_proj.weight", "layers.0.attn.v_proj.weight"),
            ("model.layers.0.self_attn.o_proj.weight", "layers.0.attn.o_proj.weight"),
            ("model.layers.0.mlp.gate_proj.weight", "layers.0.ffn.gate_proj.weight"),
            ("model.layers.0.mlp.up_proj.weight", "layers.0.ffn.up_proj.weight"),
            ("model.layers.0.mlp.down_proj.weight", "layers.0.ffn.down_proj.weight"),
            ("model.norm.weight", "final_norm.weight"),
            ("lm_head.weight", "lm_head.weight"),
        ];
        for (st_name, expected_path) in expected {
            assert_eq!(
                qwen3_weight_map(st_name),
                Some(expected_path.to_string()),
                "mapping failed for {}",
                st_name
            );
        }
    }
}
