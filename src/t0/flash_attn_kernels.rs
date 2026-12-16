use super::block_dsl::*;

pub fn build_flash_attn_decode(head_dim: u32, gqa_ratio_log2: u8) -> BlockKernel {
    let wg_size = head_dim;
    let mut kb = BlockKernel::new("flash_attn_decode", wg_size);

    let q_ptr = kb.arg_ptr("Q");
    let k_ptr = kb.arg_ptr("K");
    let v_ptr = kb.arg_ptr("V");
    let out_ptr = kb.arg_ptr("out");
    let scale = kb.arg_f32("scale");
    let head_dim_arg = kb.arg_u32("head_dim");
    let kv_len = kb.arg_u32("kv_len");
    let kv_stride = kb.arg_u32("kv_stride");
    let n_heads = kb.arg_u32("n_heads");

    let tid = kb.arange(0, wg_size);
    let pid = kb.program_id(0);

    let kv_h = pid.shr(&mut kb, gqa_ratio_log2);
    let kv_h_offset = kv_h.mul(&mut kb, head_dim_arg);
    let h_offset = pid.mul(&mut kb, head_dim_arg);

    let zero_u = kb.const_u32(0);

    let d_mask = tid.lt(&mut kb, head_dim_arg);
    // Force pid into VGPR via (pid + tid - tid) to avoid T0 scalar-cmp bug.
    // pid (program_id) is SGPR. Adding VGPR tid forces the result to VGPR.
    let pid_v = pid.add(&mut kb, tid).sub(&mut kb, tid);
    let wg_mask = pid_v.lt(&mut kb, n_heads);
    let mask = d_mask.and_bool(&mut kb, wg_mask);

    let q_offset = h_offset.add(&mut kb, tid);
    let q_val = kb.load(q_ptr, q_offset, mask);

    let lds_base = kb.lds_alloc((wg_size + 2) * 4);

    let offset_max = kb.const_u32(wg_size);
    let offset_sum = kb.const_u32(wg_size + 1);
    let zero_f = kb.const_f32(0.0);
    let neg_inf = kb.const_f32(f32::NEG_INFINITY);

    kb.lds_store(lds_base, tid, zero_f);
    kb.lds_store(lds_base, offset_max, neg_inf);
    kb.lds_store(lds_base, offset_sum, zero_f);
    kb.barrier();

    let iter = kb.for_range(zero_u, kv_len, 1);
    {
        let old_max = kb.lds_load(lds_base, offset_max);
        let old_sum = kb.lds_load(lds_base, offset_sum);
        let old_acc = kb.lds_load(lds_base, tid);

        let kv_row_base = iter.mul(&mut kb, kv_stride).add(&mut kb, kv_h_offset);
        let k_offset = kv_row_base.add(&mut kb, tid);
        let k_val = kb.load(k_ptr, k_offset, mask);

        let qk = q_val.mul(&mut kb, k_val);
        let dot = kb.wg_reduce_sum(qk);
        let score = dot.mul(&mut kb, scale);

        let v_offset = kv_row_base.add(&mut kb, tid);
        let v_val = kb.load(v_ptr, v_offset, mask);

        let new_max = old_max.max(&mut kb, score);
        let diff_old = old_max.sub(&mut kb, new_max);
        let correction = diff_old.exp(&mut kb);
        let diff_score = score.sub(&mut kb, new_max);
        let exp_score = diff_score.exp(&mut kb);

        let old_sum_scaled = old_sum.mul(&mut kb, correction);
        let new_sum = old_sum_scaled.add(&mut kb, exp_score);
        let weighted_v = exp_score.mul(&mut kb, v_val);
        let old_acc_scaled = old_acc.mul(&mut kb, correction);
        let new_acc = old_acc_scaled.add(&mut kb, weighted_v);

        kb.lds_store(lds_base, tid, new_acc);
        kb.lds_store(lds_base, offset_max, new_max);
        kb.lds_store(lds_base, offset_sum, new_sum);
        kb.barrier();
    }
    kb.end_for(iter);

    let final_sum = kb.lds_load(lds_base, offset_sum);
    let final_acc = kb.lds_load(lds_base, tid);
    let inv_sum = final_sum.rcp(&mut kb);
    let result = final_acc.mul(&mut kb, inv_sum);

    let out_offset = h_offset.add(&mut kb, tid);
    kb.store(out_ptr, out_offset, result, mask);

    kb
}

pub fn build_flash_attn_decode_bf16(head_dim: u32, gqa_ratio_log2: u8) -> BlockKernel {
    let wg_size = head_dim;
    let mut kb = BlockKernel::new("flash_attn_decode_bf16", wg_size);

    let q_ptr = kb.arg_ptr("Q");
    let k_ptr = kb.arg_ptr("K");
    let v_ptr = kb.arg_ptr("V");
    let out_ptr = kb.arg_ptr("out");
    let scale = kb.arg_f32("scale");
    let head_dim_arg = kb.arg_u32("head_dim");
    let kv_len = kb.arg_u32("kv_len");
    let kv_stride = kb.arg_u32("kv_stride");
    let n_heads = kb.arg_u32("n_heads");
    let out_stride = kb.arg_u32("out_stride");

    let tid = kb.arange(0, wg_size);
    let pid = kb.program_id(0);

    let kv_h = pid.shr(&mut kb, gqa_ratio_log2);
    let kv_h_offset = kv_h.mul(&mut kb, head_dim_arg);
    let h_offset = pid.mul(&mut kb, head_dim_arg);

    let zero_u = kb.const_u32(0);

    let d_mask = tid.lt(&mut kb, head_dim_arg);
    let pid_v = pid.add(&mut kb, tid).sub(&mut kb, tid);
    let wg_mask = pid_v.lt(&mut kb, n_heads);
    let mask = d_mask.and_bool(&mut kb, wg_mask);

    let q_offset = h_offset.add(&mut kb, tid);
    let q_val = kb.load(q_ptr, q_offset, mask);

    let lds_base = kb.lds_alloc((wg_size + 2) * 4);

    let offset_max = kb.const_u32(wg_size);
    let offset_sum = kb.const_u32(wg_size + 1);
    let zero_f = kb.const_f32(0.0);
    let neg_inf = kb.const_f32(f32::NEG_INFINITY);

    kb.lds_store(lds_base, tid, zero_f);
    kb.lds_store(lds_base, offset_max, neg_inf);
    kb.lds_store(lds_base, offset_sum, zero_f);
    kb.barrier();

    let iter = kb.for_range(zero_u, kv_len, 1);
    {
        let old_max = kb.lds_load(lds_base, offset_max);
        let old_sum = kb.lds_load(lds_base, offset_sum);
        let old_acc = kb.lds_load(lds_base, tid);

        let kv_row_base = iter.mul(&mut kb, kv_stride).add(&mut kb, kv_h_offset);
        let k_offset = kv_row_base.add(&mut kb, tid);
        let k_val = kb.load(k_ptr, k_offset, mask);

        let qk = q_val.mul(&mut kb, k_val);
        let dot = kb.wg_reduce_sum(qk);
        let score = dot.mul(&mut kb, scale);

        let v_offset = kv_row_base.add(&mut kb, tid);
        let v_val = kb.load(v_ptr, v_offset, mask);

        let new_max = old_max.max(&mut kb, score);
        let diff_old = old_max.sub(&mut kb, new_max);
        let correction = diff_old.exp(&mut kb);
        let diff_score = score.sub(&mut kb, new_max);
        let exp_score = diff_score.exp(&mut kb);

        let old_sum_scaled = old_sum.mul(&mut kb, correction);
        let new_sum = old_sum_scaled.add(&mut kb, exp_score);
        let weighted_v = exp_score.mul(&mut kb, v_val);
        let old_acc_scaled = old_acc.mul(&mut kb, correction);
        let new_acc = old_acc_scaled.add(&mut kb, weighted_v);

        kb.lds_store(lds_base, tid, new_acc);
        kb.lds_store(lds_base, offset_max, new_max);
        kb.lds_store(lds_base, offset_sum, new_sum);
        kb.barrier();
    }
    kb.end_for(iter);

    let final_sum = kb.lds_load(lds_base, offset_sum);
    let final_acc = kb.lds_load(lds_base, tid);
    let inv_sum = final_sum.rcp(&mut kb);
    let result = final_acc.mul(&mut kb, inv_sum);

    // bf16 output at row 0, column h*head_dim + tid, padded to out_stride
    let out_offset = h_offset.add(&mut kb, tid);
    kb.store_bf16(out_ptr, out_offset, result, mask);

    kb
}

pub fn flash_attn_decode_grid(n_heads: u32, head_dim: u32) -> (u32, u32) {
    (n_heads * head_dim, 1)
}

pub fn build_flash_attn_prefill(head_dim: u32, gqa_ratio_log2: u8) -> BlockKernel {
    let wg_size = head_dim;
    let mut kb = BlockKernel::new("flash_attn_prefill", wg_size);

    let q_ptr = kb.arg_ptr("Q");
    let k_ptr = kb.arg_ptr("K");
    let v_ptr = kb.arg_ptr("V");
    let out_ptr = kb.arg_ptr("out");
    let scale = kb.arg_f32("scale");
    let head_dim_arg = kb.arg_u32("head_dim");
    let kv_len = kb.arg_u32("kv_len");
    let kv_stride = kb.arg_u32("kv_stride");
    let n_heads = kb.arg_u32("n_heads");
    let q_stride = kb.arg_u32("q_stride");
    let pos = kb.arg_u32("pos");

    let tid = kb.arange(0, wg_size);
    let head = kb.program_id(0);
    let row = kb.program_id(1);

    let kv_h = head.shr(&mut kb, gqa_ratio_log2);
    let kv_h_offset = kv_h.mul(&mut kb, head_dim_arg);
    let h_offset = head.mul(&mut kb, head_dim_arg);

    let zero_u = kb.const_u32(0);
    let one_u = kb.const_u32(1);

    let d_mask = tid.lt(&mut kb, head_dim_arg);

    let q_row_offset = row.mul(&mut kb, q_stride);
    let q_offset = q_row_offset.add(&mut kb, h_offset).add(&mut kb, tid);
    let q_val = kb.load(q_ptr, q_offset, d_mask);

    let lds_base = kb.lds_alloc((wg_size + 2) * 4);

    let offset_max = kb.const_u32(wg_size);
    let offset_sum = kb.const_u32(wg_size + 1);
    let zero_f = kb.const_f32(0.0);
    let neg_inf = kb.const_f32(f32::NEG_INFINITY);

    kb.lds_store(lds_base, tid, zero_f);
    kb.lds_store(lds_base, offset_max, neg_inf);
    kb.lds_store(lds_base, offset_sum, zero_f);
    kb.barrier();

    // Causal mask: query row r attends to KV positions 0..(pos+r)
    let causal_end = pos.add(&mut kb, row).add(&mut kb, one_u);
    let iter = kb.for_range(zero_u, causal_end, 1);
    {
        let old_max = kb.lds_load(lds_base, offset_max);
        let old_sum = kb.lds_load(lds_base, offset_sum);
        let old_acc = kb.lds_load(lds_base, tid);

        let kv_row_base = iter.mul(&mut kb, kv_stride).add(&mut kb, kv_h_offset);
        let k_offset = kv_row_base.add(&mut kb, tid);
        let k_val = kb.load(k_ptr, k_offset, d_mask);

        let qk = q_val.mul(&mut kb, k_val);
        let dot = kb.wg_reduce_sum(qk);
        let score = dot.mul(&mut kb, scale);

        let v_offset = kv_row_base.add(&mut kb, tid);
        let v_val = kb.load(v_ptr, v_offset, d_mask);

        let new_max = old_max.max(&mut kb, score);
        let diff_old = old_max.sub(&mut kb, new_max);
        let correction = diff_old.exp(&mut kb);
        let diff_score = score.sub(&mut kb, new_max);
        let exp_score = diff_score.exp(&mut kb);

        let old_sum_scaled = old_sum.mul(&mut kb, correction);
        let new_sum = old_sum_scaled.add(&mut kb, exp_score);
        let weighted_v = exp_score.mul(&mut kb, v_val);
        let old_acc_scaled = old_acc.mul(&mut kb, correction);
        let new_acc = old_acc_scaled.add(&mut kb, weighted_v);

        kb.lds_store(lds_base, tid, new_acc);
        kb.lds_store(lds_base, offset_max, new_max);
        kb.lds_store(lds_base, offset_sum, new_sum);
        kb.barrier();
    }
    kb.end_for(iter);

    let final_sum = kb.lds_load(lds_base, offset_sum);
    let final_acc = kb.lds_load(lds_base, tid);
    let inv_sum = final_sum.rcp(&mut kb);
    let result = final_acc.mul(&mut kb, inv_sum);

    let out_row_offset = row.mul(&mut kb, q_stride);
    let out_offset = out_row_offset.add(&mut kb, h_offset).add(&mut kb, tid);
    kb.store(out_ptr, out_offset, result, d_mask);

    kb
}


/// Flash attention prefill writing bf16 output directly (padded GEMM layout).
///
/// Same algorithm as `build_flash_attn_prefill`, but stores bf16 into a
/// `[m_pad, q_stride]` bf16 buffer so the downstream output projection can use
/// `matmul_with_bf16_x` without a separate f32→bf16 conversion dispatch.
pub fn build_flash_attn_prefill_bf16(head_dim: u32, gqa_ratio_log2: u8) -> BlockKernel {
    let wg_size = head_dim;
    let mut kb = BlockKernel::new("flash_attn_prefill_bf16", wg_size);

    let q_ptr = kb.arg_ptr("Q");
    let k_ptr = kb.arg_ptr("K");
    let v_ptr = kb.arg_ptr("V");
    let out_ptr = kb.arg_ptr("out");
    let scale = kb.arg_f32("scale");
    let head_dim_arg = kb.arg_u32("head_dim");
    let kv_len = kb.arg_u32("kv_len");
    let kv_stride = kb.arg_u32("kv_stride");
    let n_heads = kb.arg_u32("n_heads");
    let q_stride = kb.arg_u32("q_stride");
    let pos = kb.arg_u32("pos");

    let tid = kb.arange(0, wg_size);
    let head = kb.program_id(0);
    let row = kb.program_id(1);

    let kv_h = head.shr(&mut kb, gqa_ratio_log2);
    let kv_h_offset = kv_h.mul(&mut kb, head_dim_arg);
    let h_offset = head.mul(&mut kb, head_dim_arg);

    let zero_u = kb.const_u32(0);
    let one_u = kb.const_u32(1);

    let d_mask = tid.lt(&mut kb, head_dim_arg);

    let q_row_offset = row.mul(&mut kb, q_stride);
    let q_offset = q_row_offset.add(&mut kb, h_offset).add(&mut kb, tid);
    let q_val = kb.load(q_ptr, q_offset, d_mask);

    let lds_base = kb.lds_alloc((wg_size + 2) * 4);

    let offset_max = kb.const_u32(wg_size);
    let offset_sum = kb.const_u32(wg_size + 1);
    let zero_f = kb.const_f32(0.0);
    let neg_inf = kb.const_f32(f32::NEG_INFINITY);

    kb.lds_store(lds_base, tid, zero_f);
    kb.lds_store(lds_base, offset_max, neg_inf);
    kb.lds_store(lds_base, offset_sum, zero_f);
    kb.barrier();

    let causal_end = pos.add(&mut kb, row).add(&mut kb, one_u);
    let iter = kb.for_range(zero_u, causal_end, 1);
    {
        let old_max = kb.lds_load(lds_base, offset_max);
        let old_sum = kb.lds_load(lds_base, offset_sum);
        let old_acc = kb.lds_load(lds_base, tid);

        let kv_row_base = iter.mul(&mut kb, kv_stride).add(&mut kb, kv_h_offset);
        let k_offset = kv_row_base.add(&mut kb, tid);
        let k_val = kb.load(k_ptr, k_offset, d_mask);

        let qk = q_val.mul(&mut kb, k_val);
        let dot = kb.wg_reduce_sum(qk);
        let score = dot.mul(&mut kb, scale);

        let v_offset = kv_row_base.add(&mut kb, tid);
        let v_val = kb.load(v_ptr, v_offset, d_mask);

        let new_max = old_max.max(&mut kb, score);
        let diff_old = old_max.sub(&mut kb, new_max);
        let correction = diff_old.exp(&mut kb);
        let diff_score = score.sub(&mut kb, new_max);
        let exp_score = diff_score.exp(&mut kb);

        let old_sum_scaled = old_sum.mul(&mut kb, correction);
        let new_sum = old_sum_scaled.add(&mut kb, exp_score);
        let weighted_v = exp_score.mul(&mut kb, v_val);
        let old_acc_scaled = old_acc.mul(&mut kb, correction);
        let new_acc = old_acc_scaled.add(&mut kb, weighted_v);

        kb.lds_store(lds_base, tid, new_acc);
        kb.lds_store(lds_base, offset_max, new_max);
        kb.lds_store(lds_base, offset_sum, new_sum);
        kb.barrier();
    }
    kb.end_for(iter);

    let final_sum = kb.lds_load(lds_base, offset_sum);
    let final_acc = kb.lds_load(lds_base, tid);
    let inv_sum = final_sum.rcp(&mut kb);
    let result = final_acc.mul(&mut kb, inv_sum);

    let out_row_offset = row.mul(&mut kb, q_stride);
    let out_offset = out_row_offset.add(&mut kb, h_offset).add(&mut kb, tid);
    kb.store_bf16(out_ptr, out_offset, result, d_mask);

    kb
}

pub fn flash_attn_prefill_grid(n_heads: u32, head_dim: u32, seq_len: u32) -> (u32, u32) {
    (n_heads * head_dim, seq_len)
}

pub fn cpu_flash_attn_prefill(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
    seq_len: usize,
    pos: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let gqa_ratio = n_heads / n_kv_heads;
    let q_stride = n_heads * head_dim;
    let kv_stride = n_kv_heads * head_dim;
    let mut out = vec![0.0f32; seq_len * n_heads * head_dim];

    for h in 0..n_heads {
        let kv_h = h / gqa_ratio;
        for r in 0..seq_len {
            let q_base = r * q_stride + h * head_dim;
            let kv_base = kv_h * head_dim;
            let causal_end = (pos + r + 1).min(kv_len);

            let mut max_val = f32::NEG_INFINITY;
            let mut sum_exp = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];

            for kv in 0..causal_end {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[q_base + d] * k[kv * kv_stride + kv_base + d];
                }
                let score = dot * scale;

                let new_max = max_val.max(score);
                let correction = (max_val - new_max).exp();
                let exp_score = (score - new_max).exp();

                sum_exp = sum_exp * correction + exp_score;
                for d in 0..head_dim {
                    acc[d] = acc[d] * correction + exp_score * v[kv * kv_stride + kv_base + d];
                }
                max_val = new_max;
            }

            let out_base = r * q_stride + h * head_dim;
            for d in 0..head_dim {
                out[out_base + d] = acc[d] / sum_exp;
            }
        }
    }
    out
}

pub fn cpu_flash_attn_decode(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_len: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let gqa_ratio = n_heads / n_kv_heads;
    let mut out = vec![0.0f32; n_heads * head_dim];

    for h in 0..n_heads {
        let kv_h = h / gqa_ratio;
        let q_base = h * head_dim;
        let kv_base = kv_h * head_dim;
        let kv_stride = n_kv_heads * head_dim;

        let mut max_val = f32::NEG_INFINITY;
        let mut sum_exp = 0.0f32;
        let mut acc = vec![0.0f32; head_dim];

        for kv in 0..kv_len {
            let mut dot = 0.0f32;
            for d in 0..head_dim {
                dot += q[q_base + d] * k[kv * kv_stride + kv_base + d];
            }
            let score = dot * scale;

            let new_max = max_val.max(score);
            let correction = (max_val - new_max).exp();
            let exp_score = (score - new_max).exp();

            sum_exp = sum_exp * correction + exp_score;
            for d in 0..head_dim {
                acc[d] = acc[d] * correction + exp_score * v[kv * kv_stride + kv_base + d];
            }
            max_val = new_max;
        }

        for d in 0..head_dim {
            out[h * head_dim + d] = acc[d] / sum_exp;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::ir::Target;

    #[test]
    fn test_flash_attn_decode_compiles() {
        let kb = build_flash_attn_decode(128, 1);
        let ck = kb.compile_via_ssa(Target::GFX1100).expect("flash_attn_decode compile");
        assert!(!ck.elf.is_empty());
        eprintln!("flash_attn_decode: {} bytes ELF, wg={:?}, lds={}",
            ck.elf.len(), ck.workgroup_size, ck.lds_size);
    }

    #[test]
    fn test_cpu_flash_attn_matches_standard() {
        let head_dim = 8;
        let n_heads = 4;
        let n_kv_heads = 2;
        let kv_len = 5;

        let mut rng_state = 42u64;
        let mut rand = || -> f32 {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng_state >> 33) as f32 / (1u64 << 31) as f32 - 1.0) * 0.5
        };

        let q: Vec<f32> = (0..n_heads * head_dim).map(|_| rand()).collect();
        let k: Vec<f32> = (0..kv_len * n_kv_heads * head_dim).map(|_| rand()).collect();
        let v: Vec<f32> = (0..kv_len * n_kv_heads * head_dim).map(|_| rand()).collect();

        let flash_out = cpu_flash_attn_decode(&q, &k, &v, n_heads, n_kv_heads, head_dim, kv_len);

        let scale = 1.0 / (head_dim as f32).sqrt();
        let gqa_ratio = n_heads / n_kv_heads;
        let mut std_out = vec![0.0f32; n_heads * head_dim];
        for h in 0..n_heads {
            let kv_h = h / gqa_ratio;
            let mut scores = vec![0.0f32; kv_len];
            for kv in 0..kv_len {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[h * head_dim + d] * k[kv * n_kv_heads * head_dim + kv_h * head_dim + d];
                }
                scores[kv] = dot * scale;
            }
            let max_val = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut weights = vec![0.0f32; kv_len];
            let mut sum = 0.0f32;
            for kv in 0..kv_len {
                weights[kv] = (scores[kv] - max_val).exp();
                sum += weights[kv];
            }
            for kv in 0..kv_len {
                weights[kv] /= sum;
            }
            for d in 0..head_dim {
                let mut val = 0.0f32;
                for kv in 0..kv_len {
                    val += weights[kv] * v[kv * n_kv_heads * head_dim + kv_h * head_dim + d];
                }
                std_out[h * head_dim + d] = val;
            }
        }

        let mut max_err = 0.0f32;
        for i in 0..n_heads * head_dim {
            let err = (flash_out[i] - std_out[i]).abs();
            max_err = max_err.max(err);
        }
        assert!(max_err < 1e-5, "CPU flash vs standard: max_err={}", max_err);
    }

    #[test]
    fn test_flash_attn_prefill_compiles() {
        let kb = build_flash_attn_prefill(128, 1);
        let ck = kb.compile_via_ssa(Target::GFX1100).expect("flash_attn_prefill compile");
        assert!(!ck.elf.is_empty());
        eprintln!("flash_attn_prefill: {} bytes ELF, wg={:?}, lds={}",
            ck.elf.len(), ck.workgroup_size, ck.lds_size);
    }

    #[test]
    fn test_cpu_flash_prefill_matches_standard() {
        let head_dim = 8;
        let n_heads = 4;
        let n_kv_heads = 2;
        let seq_len = 3;
        let kv_len = 3;
        let pos = 0;

        let mut rng_state = 42u64;
        let mut rand = || -> f32 {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng_state >> 33) as f32 / (1u64 << 31) as f32 - 1.0) * 0.5
        };

        let q: Vec<f32> = (0..seq_len * n_heads * head_dim).map(|_| rand()).collect();
        let k: Vec<f32> = (0..kv_len * n_kv_heads * head_dim).map(|_| rand()).collect();
        let v: Vec<f32> = (0..kv_len * n_kv_heads * head_dim).map(|_| rand()).collect();

        let flash_out = cpu_flash_attn_prefill(
            &q, &k, &v, n_heads, n_kv_heads, head_dim, kv_len, seq_len, pos,
        );

        let gqa_ratio = n_heads / n_kv_heads;
        let q_stride = n_heads * head_dim;
        let kv_stride = n_kv_heads * head_dim;
        let mut std_out = vec![0.0f32; seq_len * n_heads * head_dim];

        for h in 0..n_heads {
            let kv_h = h / gqa_ratio;
            for r in 0..seq_len {
                let causal_end = (pos + r + 1).min(kv_len);
                // scores = Q[row, h, :] @ K[0..causal_end, kv_h, :]^T
                let mut scores = vec![0.0f32; causal_end];
                for kv in 0..causal_end {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q[r * q_stride + h * head_dim + d]
                             * k[kv * kv_stride + kv_h * head_dim + d];
                    }
                    scores[kv] = dot;
                }
                // softmax with scale
                let scale = 1.0 / (head_dim as f32).sqrt();
                let max_val = scores.iter().map(|s| s * scale).fold(f32::NEG_INFINITY, f32::max);
                let mut weights = vec![0.0f32; causal_end];
                let mut sum = 0.0f32;
                for kv in 0..causal_end {
                    weights[kv] = (scores[kv] * scale - max_val).exp();
                    sum += weights[kv];
                }
                for kv in 0..causal_end {
                    weights[kv] /= sum;
                }
                // weighted V
                for d in 0..head_dim {
                    let mut val = 0.0f32;
                    for kv in 0..causal_end {
                        val += weights[kv] * v[kv * kv_stride + kv_h * head_dim + d];
                    }
                    std_out[r * q_stride + h * head_dim + d] = val;
                }
            }
        }

        let mut max_err = 0.0f32;
        for i in 0..seq_len * n_heads * head_dim {
            let err = (flash_out[i] - std_out[i]).abs();
            max_err = max_err.max(err);
        }
        assert!(max_err < 1e-5,
            "CPU flash prefill vs standard: max_err={}", max_err);
    }
}

/// Single-wave (WG=32) flash attention prefill kernel for head_dim = 128,
/// writing bf16 output to a padded [m_pad, q_dim] buffer.
///
/// Each lane holds 4 elements of the head (indices tid, tid+32, tid+64,
/// tid+96). All online-softmax state (4 accumulators, max, sum) is carried
/// across the KV loop in registers via multi-accumulator SSA loop params,
/// so there is no LDS traffic or barrier inside the KV loop; only one
/// wave_reduce_sum per KV position.
///
/// Kernarg layout: [Q:u64, K:u64, V:u64, out:u64, scale:f32,
///                  kv_stride:u32, q_stride:u32, pos:u32]
/// Grid: (n_heads * 32, seq_len, 1)
pub fn build_flash_attn_prefill_w32_bf16(gqa_ratio_log2: u8) -> BlockKernel {
    let mut kb = BlockKernel::new("flash_attn_prefill_w32_bf16", 32);

    let q_ptr = kb.arg_ptr("Q");
    let k_ptr = kb.arg_ptr("K");
    let v_ptr = kb.arg_ptr("V");
    let out_ptr = kb.arg_ptr("out");
    let scale = kb.arg_f32("scale");
    let kv_stride = kb.arg_u32("kv_stride");
    let q_stride = kb.arg_u32("q_stride");
    let pos = kb.arg_u32("pos");

    let tid = kb.arange(0, 32);
    let head = kb.program_id(0);
    let row = kb.program_id(1);

    let c_32 = kb.const_u32(32);
    let c_64 = kb.const_u32(64);
    let c_96 = kb.const_u32(96);
    let c_128 = kb.const_u32(128);
    let zero_u = kb.const_u32(0);
    let one_u = kb.const_u32(1);
    let wg_u = kb.const_u32(32);
    let all = tid.lt(&mut kb, wg_u);

    let kv_h = head.shr(&mut kb, gqa_ratio_log2);
    let h_offset = head.mul(&mut kb, c_128);
    let kv_h_offset = kv_h.mul(&mut kb, c_128);

    let q_row = row.mul(&mut kb, q_stride);
    let q_base = q_row.add(&mut kb, h_offset);
    let qo0 = q_base.add(&mut kb, tid);
    let qo1 = q_base.add(&mut kb, c_32).add(&mut kb, tid);
    let qo2 = q_base.add(&mut kb, c_64).add(&mut kb, tid);
    let qo3 = q_base.add(&mut kb, c_96).add(&mut kb, tid);

    let q0 = kb.load(q_ptr, qo0, all);
    let q1 = kb.load(q_ptr, qo1, all);
    let q2 = kb.load(q_ptr, qo2, all);
    let q3 = kb.load(q_ptr, qo3, all);

    let zero_f = kb.const_f32(0.0);
    let neg_inf = kb.const_f32(f32::NEG_INFINITY);
    let causal_end = pos.add(&mut kb, row).add(&mut kb, one_u);

    let (iter, accs) = kb.for_range_accs(
        zero_u, causal_end, 1,
        &[zero_f, zero_f, zero_f, zero_f, neg_inf, zero_f],
    );
    let a0 = accs[0];
    let a1 = accs[1];
    let a2 = accs[2];
    let a3 = accs[3];
    let old_max = accs[4];
    let old_sum = accs[5];

    let kv_row_base = iter.mul(&mut kb, kv_stride).add(&mut kb, kv_h_offset);
    let ko0 = kv_row_base.add(&mut kb, tid);
    let ko1 = kv_row_base.add(&mut kb, c_32).add(&mut kb, tid);
    let ko2 = kv_row_base.add(&mut kb, c_64).add(&mut kb, tid);
    let ko3 = kv_row_base.add(&mut kb, c_96).add(&mut kb, tid);

    let k0 = kb.load(k_ptr, ko0, all);
    let k1 = kb.load(k_ptr, ko1, all);
    let k2 = kb.load(k_ptr, ko2, all);
    let k3 = kb.load(k_ptr, ko3, all);

    let p0 = q0.mul(&mut kb, k0);
    let p1 = q1.mul(&mut kb, k1);
    let p2 = q2.mul(&mut kb, k2);
    let p3 = q3.mul(&mut kb, k3);
    let p01 = p0.add(&mut kb, p1);
    let p23 = p2.add(&mut kb, p3);
    let partial = p01.add(&mut kb, p23);
    let dot = kb.wave_reduce_sum_val(partial);
    let score = dot.mul(&mut kb, scale);

    let new_max = old_max.max(&mut kb, score);
    let diff_old = old_max.sub(&mut kb, new_max);
    let corr = diff_old.exp(&mut kb);
    let diff_score = score.sub(&mut kb, new_max);
    let pexp = diff_score.exp(&mut kb);

    let v0 = kb.load(v_ptr, ko0, all);
    let v1 = kb.load(v_ptr, ko1, all);
    let v2 = kb.load(v_ptr, ko2, all);
    let v3 = kb.load(v_ptr, ko3, all);

    let a0c = a0.mul(&mut kb, corr);
    let a1c = a1.mul(&mut kb, corr);
    let a2c = a2.mul(&mut kb, corr);
    let a3c = a3.mul(&mut kb, corr);
    let pv0 = pexp.mul(&mut kb, v0);
    let pv1 = pexp.mul(&mut kb, v1);
    let pv2 = pexp.mul(&mut kb, v2);
    let pv3 = pexp.mul(&mut kb, v3);
    let na0 = a0c.add(&mut kb, pv0);
    let na1 = a1c.add(&mut kb, pv1);
    let na2 = a2c.add(&mut kb, pv2);
    let na3 = a3c.add(&mut kb, pv3);
    let old_sum_scaled = old_sum.mul(&mut kb, corr);
    let new_sum = old_sum_scaled.add(&mut kb, pexp);

    let res = kb.end_for_accs(iter, &[na0, na1, na2, na3, new_max, new_sum]);

    let inv_sum = res[5].rcp(&mut kb);
    let r0 = res[0].mul(&mut kb, inv_sum);
    let r1 = res[1].mul(&mut kb, inv_sum);
    let r2 = res[2].mul(&mut kb, inv_sum);
    let r3 = res[3].mul(&mut kb, inv_sum);

    let out_row = row.mul(&mut kb, q_stride);
    let out_base = out_row.add(&mut kb, h_offset);
    let oo0 = out_base.add(&mut kb, tid);
    let oo1 = out_base.add(&mut kb, c_32).add(&mut kb, tid);
    let oo2 = out_base.add(&mut kb, c_64).add(&mut kb, tid);
    let oo3 = out_base.add(&mut kb, c_96).add(&mut kb, tid);

    kb.store_bf16(out_ptr, oo0, r0, all);
    kb.store_bf16(out_ptr, oo1, r1, all);
    kb.store_bf16(out_ptr, oo2, r2, all);
    kb.store_bf16(out_ptr, oo3, r3, all);

    kb
}

#[cfg(test)]
mod w32_kernel_tests {
    use super::*;
    #[test]
    fn grouped_prefill_is_single_wave_without_lds() {
        for heads in [2, 4] {
            let ck = build_prefill_grouped(2, heads)
                .compile_via_ssa(crate::t0::ir::Target::GFX1100)
                .expect("compile grouped GQA prefill");
            assert!(!ck.elf.is_empty());
            assert_eq!(ck.workgroup_size, [32, 1, 1]);
            assert_eq!(ck.lds_size, 0);
        }
    }

    #[test]
    fn test_flash_attn_prefill_w32_bf16_compiles() {
        let kb = build_flash_attn_prefill_w32_bf16(1);
        let ck = kb.compile_via_ssa(crate::t0::ir::Target::GFX1100)
            .expect("flash_attn_prefill_w32_bf16 compile");
        assert!(!ck.elf.is_empty());
        eprintln!("flash_attn_prefill_w32_bf16: {} bytes, wg={:?}, lds={}",
            ck.elf.len(), ck.workgroup_size, ck.lds_size);
    }
}

/// Share K/V across adjacent query heads for head_dim=128, BF16 output.
/// One wave owns one row of `heads` queries within a single GQA group.
pub fn build_prefill_grouped(log_ratio: u8, heads: usize) -> BlockKernel {
    assert!(heads.is_power_of_two() && heads <= 1 << log_ratio);
    let mut b = BlockKernel::new("prefill_grouped", 32);
    let q = b.arg_ptr("Q");
    let k = b.arg_ptr("K");
    let v = b.arg_ptr("V");
    let out = b.arg_ptr("out");
    let scale = b.arg_f32("scale");
    let kv_stride = b.arg_u32("kv_stride");
    let q_stride = b.arg_u32("q_stride");
    let pos = b.arg_u32("pos");
    let lane = b.arange(0, 32);
    let group = b.program_id(0);
    let row = b.program_id(1);

    let zero = b.const_u32(0);
    let one = b.const_u32(1);
    let all = lane.ge(&mut b, zero);
    let z = b.const_f32(0.);
    let neg = b.const_f32(f32::NEG_INFINITY);
    let dim = b.const_u32(128);
    let width = b.const_u32(128 * heads as u32);
    let kv_head = group.shr(&mut b, log_ratio - heads.trailing_zeros() as u8);
    let kv_base = kv_head.mul(&mut b, dim).add(&mut b, lane);
    let h = group.mul(&mut b, width);
    let base = row.mul(&mut b, q_stride).add(&mut b, h).add(&mut b, lane);
    let mut queries = Vec::new();
    for i in 0..4 * heads {
        let offset = b.const_u32(i as u32 * 32);
        let addr = base.add(&mut b, offset);
        queries.push((addr, b.load(q, addr, all)));
    }
    let end = pos.add(&mut b, row).add(&mut b, one);
    // Per query head: four weighted V sums, running maximum, partition sum.
    let init = [z, z, z, z, neg, z].repeat(heads);
    let (iter, mut state) = b.for_range_accs(zero, end, 1, &init);
    let start = iter.mul(&mut b, kv_stride).add(&mut b, kv_base);
    let mut keys = [z; 4];
    let mut values = [z; 4];
    for i in 0..4 {
        let offset = b.const_u32(i as u32 * 32);
        let addr = start.add(&mut b, offset);
        keys[i] = b.load(k, addr, all);
    }
    // Keep the V loads between the exponentials and their first use.
    // Interleaving each head's exp and multiply gave intermittent errors
    // on gfx1100. Exercise this ordering with T0_FA_CHECKS in fa_sweep.
    let mut factors = Vec::with_capacity(heads);
    for (query, s) in queries.chunks_exact(4).zip(state.chunks_exact(6)) {
        let mut p = [z; 4];
        for i in 0..4 {
            p[i] = query[i].1.mul(&mut b, keys[i]);
        }
        let lo = p[0].add(&mut b, p[1]);
        let hi = p[2].add(&mut b, p[3]);
        let partial = lo.add(&mut b, hi);
        let dot = b.wave_reduce_sum_val(partial);
        let score = dot.mul(&mut b, scale);
        let max = s[4].max(&mut b, score);
        let corr = s[4].sub(&mut b, max).exp(&mut b);
        let weight = score.sub(&mut b, max).exp(&mut b);
        factors.push((max, corr, weight));
    }
    for i in 0..4 {
        let offset = b.const_u32(i as u32 * 32);
        let addr = start.add(&mut b, offset);
        values[i] = b.load(v, addr, all);
    }
    for (s, (max, corr, weight)) in state.chunks_exact_mut(6).zip(factors) {
        for i in 0..4 {
            let old = s[i].mul(&mut b, corr);
            let pv = weight.mul(&mut b, values[i]);
            s[i] = old.add(&mut b, pv);
        }
        s[4] = max;
        s[5] = s[5].mul(&mut b, corr).add(&mut b, weight);
    }
    let result = b.end_for_accs(iter, &state);
    for (query, s) in queries.chunks_exact(4).zip(result.chunks_exact(6)) {
        let inv = s[5].rcp(&mut b);
        for i in 0..4 {
            let x = s[i].mul(&mut b, inv);
            b.store_bf16(out, query[i].0, x, all);
        }
    }
    b
}
