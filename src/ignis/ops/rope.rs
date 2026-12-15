//! RoPE (Rotary Position Embedding) op — inference only, no tape recording.
//!
//! Wraps the T0 BlockDSL RoPE kernel for use in Ignis.
//!
//! Input: [n_tokens, dim] f32
//! Output: [n_tokens, dim] f32 (rotated)

#[cfg(feature = "rocm")]
use std::sync::Arc;
#[cfg(feature = "rocm")]
use super::super::tensor::Tensor;
#[cfg(feature = "rocm")]
use super::super::gpu_context::GpuRuntime;

/// Apply RoPE to a tensor.
///
/// # Arguments
/// - `x`: [n_rows, dim] f32 tensor (may be multi-head: n_rows = seq_len * n_heads)
/// - `pos_offset`: starting position index (0 for prefill, current_pos for decode)
/// - `rope_theta`: base frequency (Qwen3 uses 1_000_000.0)
/// - `n_heads`: number of heads (1 if single-head, >1 if multi-head reshaped)
/// - `runtime`: GPU runtime
///
/// # Returns
/// - output: [n_rows, dim] f32 tensor with RoPE applied
#[cfg(feature = "rocm")]
pub fn rope_forward(
    x: &Tensor,
    pos_offset: usize,
    rope_theta: f32,
    n_heads: usize,
    runtime: &Arc<GpuRuntime>,
) -> Result<Tensor, String> {
    crate::profile_scope!("rope");
    crate::profiler::set_shapes(
        vec![crate::profiler::ShapeInfo::new(x.shape())],
        vec![crate::profiler::ShapeInfo::new(x.shape())],
    );
    let shape = x.shape();
    assert!(shape.len() == 2, "rope: expected 2D [n_rows, dim], got {:?}", shape);
    let n_rows = shape[0];
    let dim = shape[1];
    assert!(dim % 2 == 0, "rope: dim must be even, got {}", dim);
    assert!(dim <= 256, "rope: dim {} exceeds kernel limit 256", dim);

    let out_buf = runtime.alloc_f32(n_rows * dim)?;

    let n_heads_shift = n_heads.trailing_zeros();
    let kernel_name = format!("rope_fwd_s{}_theta{}", n_heads_shift, rope_theta as u32);
    let kernel = runtime.ensure_kernel_blockdsl(&kernel_name, || {
        crate::t0::rope_kernels::build_rope_forward(n_heads_shift)
    })?;

    let ka = crate::kernargs![
        x.gpu_addr() => u64,
        out_buf.gpu_addr() => u64,
        dim as u32 => u32,
        0u32 => u32,  // reserved (was n_tokens)
        pos_offset as u32 => u32,
        rope_theta => f32
    ];
    let (grid_x, _) = crate::t0::rope_kernels::rope_grid(n_rows as u32);
    runtime.dispatch(&kernel, [grid_x, 1, 1], &ka)?;

    let out_arc = Arc::new(out_buf);
    Ok(Tensor::from_buffer(out_arc, runtime, &[n_rows, dim],
        super::super::tensor::DType::F32, "rope_out"))
}

/// CPU reference implementation of RoPE forward (rotate_half style, for testing).
pub fn cpu_rope_forward(x: &[f32], n_tokens: usize, dim: usize, base: f32, pos_offset: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tokens * dim];
    let half_d = dim / 2;
    for t in 0..n_tokens {
        let pos = (pos_offset + t) as f32;
        for i in 0..half_d {
            let freq = 1.0 / base.powf(2.0 * i as f32 / dim as f32);
            let theta = pos * freq;
            let cos_t = theta.cos();
            let sin_t = theta.sin();
            let first = t * dim + i;
            let second = first + half_d;
            out[first]  = x[first] * cos_t - x[second] * sin_t;
            out[second] = x[first] * sin_t + x[second] * cos_t;
        }
    }
    out
}

/// CPU reference: inverse RoPE (transpose rotation, rotate_half style).
pub fn cpu_rope_inverse(x: &[f32], n_tokens: usize, dim: usize, base: f32, pos_offset: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tokens * dim];
    let half_d = dim / 2;
    for t in 0..n_tokens {
        let pos = (pos_offset + t) as f32;
        for i in 0..half_d {
            let freq = 1.0 / base.powf(2.0 * i as f32 / dim as f32);
            let theta = pos * freq;
            let cos_t = theta.cos();
            let sin_t = theta.sin();
            let first = t * dim + i;
            let second = first + half_d;
            out[first]  =  x[first] * cos_t + x[second] * sin_t;
            out[second] = -x[first] * sin_t + x[second] * cos_t;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rope_pos_zero_is_identity() {
        // At position 0, theta=0, cos=1, sin=0 → identity
        let x: Vec<f32> = (0..16).map(|i| (i as f32) * 0.1).collect();
        let out = cpu_rope_forward(&x, 1, 16, 10000.0, 0);
        for i in 0..16 {
            assert!((out[i] - x[i]).abs() < 1e-6,
                "pos=0 should be identity: out[{}]={} != x[{}]={}", i, out[i], i, x[i]);
        }
    }

    #[test]
    fn test_rope_pos_offset_matches_shifted() {
        // RoPE with pos_offset=N on 1 token should equal RoPE with pos_offset=0 on token N
        // (using the same input data for both)
        let dim = 32;
        let x_multi: Vec<f32> = (0..6 * dim).map(|i| (i as f32) * 0.13).collect();

        // Single token at position 5: use the same data as token 5 in the multi-token case
        let x_single = &x_multi[5 * dim..6 * dim];
        let out_offset = cpu_rope_forward(x_single, 1, dim, 10000.0, 5);

        // Multi-token prefill, take token 5
        let out_multi = cpu_rope_forward(&x_multi, 6, dim, 10000.0, 0);

        for i in 0..dim {
            assert!((out_offset[i] - out_multi[5 * dim + i]).abs() < 1e-5,
                "pos_offset mismatch at [{}]: offset={} multi={}",
                i, out_offset[i], out_multi[5 * dim + i]);
        }
    }

    #[test]
    fn test_rope_inverse_roundtrip() {
        // Forward then inverse should recover original
        let dim = 64;
        let n_tokens = 4;
        let x: Vec<f32> = (0..n_tokens * dim).map(|i| ((i as f32 * 0.17).sin() * 2.0)).collect();

        let rotated = cpu_rope_forward(&x, n_tokens, dim, 10000.0, 0);
        let recovered = cpu_rope_inverse(&rotated, n_tokens, dim, 10000.0, 0);

        for i in 0..n_tokens * dim {
            assert!((recovered[i] - x[i]).abs() < 1e-4,
                "roundtrip[{}]: recovered={} expected={} err={}",
                i, recovered[i], x[i], (recovered[i] - x[i]).abs());
        }
    }

    #[test]
    fn test_rope_preserves_norm() {
        // RoPE is a rotation, so it preserves vector norm per pair
        let dim = 32;
        let x: Vec<f32> = (0..dim).map(|i| ((i as f32 * 0.31).cos() * 1.5)).collect();
        let out = cpu_rope_forward(&x, 1, dim, 10000.0, 7);

        // Check each rotate_half pair preserves x[i]^2 + x[i+d/2]^2
        let half_d = dim / 2;
        for i in 0..half_d {
            let in_norm = x[i].powi(2) + x[i + half_d].powi(2);
            let out_norm = out[i].powi(2) + out[i + half_d].powi(2);
            assert!((in_norm - out_norm).abs() < 1e-5,
                "pair {} norm: in={} out={}", i, in_norm, out_norm);
        }
    }

    #[test]
    fn test_rope_different_positions_different_output() {
        let dim = 16;
        let x: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.1).collect();
        let out0 = cpu_rope_forward(&x, 1, dim, 10000.0, 0);
        let out1 = cpu_rope_forward(&x, 1, dim, 10000.0, 1);
        // At least one element should differ
        let differs = out0.iter().zip(out1.iter()).any(|(a, b)| (a - b).abs() > 1e-6);
        assert!(differs, "different positions should produce different output");
    }

    #[test]
    fn test_rope_multi_token_independent() {
        // Each token in a multi-token input should be rotated independently
        let dim = 16;
        let n = 3;
        let x: Vec<f32> = (0..n * dim).map(|i| (i as f32) * 0.1).collect();
        let out_all = cpu_rope_forward(&x, n, dim, 10000.0, 0);

        for t in 0..n {
            let single_in = &x[t * dim..(t + 1) * dim];
            let single_out = cpu_rope_forward(single_in, 1, dim, 10000.0, t);
            for i in 0..dim {
                assert!((out_all[t * dim + i] - single_out[i]).abs() < 1e-6,
                    "token {} [{}]: batch={} single={}", t, i, out_all[t * dim + i], single_out[i]);
            }
        }
    }

    #[test]
    fn test_rope_compile_fwd() {
        let kb = crate::t0::rope_kernels::build_rope_forward(0);
        let ck = kb.compile_via_ssa(crate::t0::ir::Target::GFX1100).expect("RoPE fwd compile");
        assert!(!ck.elf.is_empty());
    }

    #[test]
    fn test_rope_compile_bwd() {
        let kb = crate::t0::rope_kernels::build_rope_backward();
        let ck = kb.compile_via_ssa(crate::t0::ir::Target::GFX1100).expect("RoPE bwd compile");
        assert!(!ck.elf.is_empty());
    }
}

// ═══════════════════════════════════════════════════════════════
// Fused QK-norm + RoPE (head_dim = 128) with cached cos/sin table
// ═══════════════════════════════════════════════════════════════

/// Max sequence positions cached in the RoPE cos/sin table.
pub const ROPE_TABLE_MAX_POS: usize = 4096;

/// Build fused per-head RMSNorm + RoPE kernel for head_dim = 128.
///
/// One wave (32 threads) per head row; lane `tid` owns indices
/// [tid, tid+32, tid+64, tid+96]. Rotate-half pairs (i, i+64) are therefore
/// within the same lane: (x0,x2) and (x1,x3).
///
/// Kernarg layout: [x:u64, gamma:u64, table:u64, out:u64, pos_base:u32]
/// Grid: (n_rows * 32, 1, 1) where n_rows = seq_len * n_heads
pub fn build_qk_norm_rope_forward(n_heads_shift: u32) -> crate::t0::block_dsl::BlockKernel {
    use crate::t0::block_dsl::BlockKernel;
    let mut kb = BlockKernel::new(&format!("qk_norm_rope_128_s{}", n_heads_shift), 32);

    let x_ptr = kb.arg_ptr("x");
    let gamma_ptr = kb.arg_ptr("gamma");
    let table_ptr = kb.arg_ptr("table");
    let out_ptr = kb.arg_ptr("out");
    let pos_base = kb.arg_u32("pos_base");

    let tid = kb.arange(0, 32);
    let row = kb.program_id(0);
    let wg_u = kb.const_u32(32);
    let all = tid.lt(&mut kb, wg_u);

    let c32 = kb.const_u32(32);
    let c64 = kb.const_u32(64);
    let c96 = kb.const_u32(96);

    // Index bands (vector per lane)
    let i0 = tid;
    let i1 = tid.add(&mut kb, c32);
    let i2 = tid.add(&mut kb, c64);
    let i3 = tid.add(&mut kb, c96);

    let c128 = kb.const_u32(128);
    let row_base = row.mul(&mut kb, c128);

    let o0 = row_base.add(&mut kb, tid);
    let o1 = row_base.add(&mut kb, c32).add(&mut kb, tid);
    let o2 = row_base.add(&mut kb, c64).add(&mut kb, tid);
    let o3 = row_base.add(&mut kb, c96).add(&mut kb, tid);

    let x0 = kb.load(x_ptr, o0, all);
    let x1 = kb.load(x_ptr, o1, all);
    let x2 = kb.load(x_ptr, o2, all);
    let x3 = kb.load(x_ptr, o3, all);

    // RMSNorm over head_dim = 128
    let s0 = x0.mul(&mut kb, x0);
    let s1 = x1.mul(&mut kb, x1);
    let s2 = x2.mul(&mut kb, x2);
    let s3 = x3.mul(&mut kb, x3);
    let s01 = s0.add(&mut kb, s1);
    let s23 = s2.add(&mut kb, s3);
    let sum_sq = s01.add(&mut kb, s23);
    let total = kb.wave_reduce_sum_val(sum_sq);
    let inv128 = kb.const_f32(1.0 / 128.0);
    let mean_sq = total.mul(&mut kb, inv128);
    let eps = kb.const_f32(1e-6);
    let rstd = mean_sq.add(&mut kb, eps).rsqrt(&mut kb);

    let g0 = kb.load(gamma_ptr, i0, all);
    let g1 = kb.load(gamma_ptr, i1, all);
    let g2 = kb.load(gamma_ptr, i2, all);
    let g3 = kb.load(gamma_ptr, i3, all);

    let y0 = x0.mul(&mut kb, rstd).mul(&mut kb, g0);
    let y1 = x1.mul(&mut kb, rstd).mul(&mut kb, g1);
    let y2 = x2.mul(&mut kb, rstd).mul(&mut kb, g2);
    let y3 = x3.mul(&mut kb, rstd).mul(&mut kb, g3);

    // RoPE: token index from row, position = pos_base + token
    let token_idx = if n_heads_shift > 0 {
        row.shr(&mut kb, n_heads_shift as u8)
    } else {
        row
    };
    let pos = pos_base.add(&mut kb, token_idx);
    let c128b = kb.const_u32(128);
    let table_row = pos.mul(&mut kb, c128b);

    let c0_off = table_row.add(&mut kb, tid);
    let c1_off = table_row.add(&mut kb, c32).add(&mut kb, tid);
    let s0_off = table_row.add(&mut kb, c64).add(&mut kb, tid);
    let s1_off = table_row.add(&mut kb, c96).add(&mut kb, tid);

    let cos0 = kb.load(table_ptr, c0_off, all);
    let cos1 = kb.load(table_ptr, c1_off, all);
    let sin0 = kb.load(table_ptr, s0_off, all);
    let sin1 = kb.load(table_ptr, s1_off, all);

    let y0c0 = y0.mul(&mut kb, cos0);
    let y2s0 = y2.mul(&mut kb, sin0);
    let out0 = y0c0.sub(&mut kb, y2s0);
    let y0s0 = y0.mul(&mut kb, sin0);
    let y2c0 = y2.mul(&mut kb, cos0);
    let out2 = y0s0.add(&mut kb, y2c0);
    let y1c1 = y1.mul(&mut kb, cos1);
    let y3s1 = y3.mul(&mut kb, sin1);
    let out1 = y1c1.sub(&mut kb, y3s1);
    let y1s1 = y1.mul(&mut kb, sin1);
    let y3c1 = y3.mul(&mut kb, cos1);
    let out3 = y1s1.add(&mut kb, y3c1);

    kb.store(out_ptr, o0, out0, all);
    kb.store(out_ptr, o1, out1, all);
    kb.store(out_ptr, o2, out2, all);
    kb.store(out_ptr, o3, out3, all);

    kb
}

/// Get or build the cached cos/sin table for a given theta/head_dim.
fn get_rope_table(
    runtime: &Arc<GpuRuntime>,
    rope_theta: f32,
    head_dim: usize,
) -> Result<Arc<crate::kfd::GpuBuffer>, String> {
    let key = ((rope_theta.to_bits() as u64) << 32) | (head_dim as u64);
    {
        let map = runtime.rope_tables.lock().unwrap();
        if let Some((_, buf)) = map.get(&key) {
            return Ok(buf.clone());
        }
    }
    let half = head_dim / 2;
    let ln_theta = rope_theta.ln();
    let mut data = vec![0f32; ROPE_TABLE_MAX_POS * head_dim];
    for pos in 0..ROPE_TABLE_MAX_POS {
        let base = pos * head_dim;
        for i in 0..half {
            let ratio = 2.0 * i as f32 / head_dim as f32;
            let freq = (-ln_theta * ratio).exp();
            let theta = pos as f32 * freq;
            data[base + i] = theta.cos();
            data[base + half + i] = theta.sin();
        }
    }
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
    };
    let buf = runtime.device.alloc_vram(data.len() * 4)?;
    buf.write(bytes);
    let arc = Arc::new(buf);
    let mut map = runtime.rope_tables.lock().unwrap();
    map.insert(key, (ROPE_TABLE_MAX_POS, arc.clone()));
    Ok(arc)
}

/// Fused per-head RMSNorm (QK-norm) + RoPE forward for head_dim = 128.
///
/// x: [seq_len, n_heads * 128] f32. Returns same shape.
/// Applies per-head RMSNorm with `gamma` [128], then RoPE at positions
/// `pos_offset .. pos_offset + seq_len`.
#[cfg(feature = "rocm")]
pub fn qk_norm_rope_forward(
    x: &Tensor,
    gamma: &Tensor,
    n_heads: usize,
    head_dim: usize,
    pos_offset: usize,
    rope_theta: f32,
    runtime: &Arc<GpuRuntime>,
) -> Result<Tensor, String> {
    crate::profile_scope!("qk_norm_rope");
    assert_eq!(head_dim, 128, "qk_norm_rope_forward specialized for head_dim=128");
    let shape = x.shape();
    assert_eq!(shape.len(), 2, "qk_norm_rope_forward: expected 2D");
    assert_eq!(shape[1], n_heads * head_dim);
    let seq_len = shape[0];
    assert!(pos_offset + seq_len <= ROPE_TABLE_MAX_POS,
        "qk_norm_rope_forward: position {} exceeds rope table {}", pos_offset + seq_len, ROPE_TABLE_MAX_POS);

    let table = get_rope_table(runtime, rope_theta, head_dim)?;
    let n_heads_shift = n_heads.trailing_zeros();
    let kernel_name = format!("qk_norm_rope_128_s{}", n_heads_shift);
    let kernel = runtime.ensure_kernel_blockdsl(&kernel_name, || build_qk_norm_rope_forward(n_heads_shift))?;

    let out_buf = runtime.alloc_f32_uninit(seq_len * n_heads * head_dim)?;
    let ka = crate::kernargs![
        x.gpu_addr() => u64,
        gamma.buffer_arc().gpu_addr() => u64,
        table.gpu_addr() => u64,
        out_buf.gpu_addr() => u64,
        pos_offset as u32 => u32
    ];
    let n_rows = (seq_len * n_heads) as u32;
    runtime.dispatch(&kernel, [n_rows * 32, 1, 1], &ka)?;
    Ok(Tensor::from_buffer(Arc::new(out_buf), runtime, shape,
        super::super::tensor::DType::F32, "qk_norm_rope_out"))
}

#[cfg(test)]
mod fused_rope_tests {
    #[test]
    fn test_qk_norm_rope_compiles() {
        let kb = super::build_qk_norm_rope_forward(4);
        let ck = kb.compile_via_ssa(crate::t0::ir::Target::GFX1100)
            .expect("qk_norm_rope_128_s4 compile");
        assert!(!ck.elf.is_empty());
        eprintln!("qk_norm_rope: {} bytes, wg={:?}, lds={}",
            ck.elf.len(), ck.workgroup_size, ck.lds_size);
    }
}
