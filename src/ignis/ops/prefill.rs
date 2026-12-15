//! Prefill-only ops: split fused projections into contiguous tensors.

#[cfg(feature = "rocm")]
use std::sync::Arc;
#[cfg(feature = "rocm")]
use super::super::tensor::{Tensor, DType};
#[cfg(feature = "rocm")]
use super::super::gpu_context::GpuRuntime;

/// Build the QKV split kernel.
///
/// Kernarg layout: [src:u64, q_out:u64, k_out:u64, v_out:u64, q_dim:u32, kv_dim:u32]
/// Grid: (seq_len * 256, 1, 1) — one workgroup per token row.
#[cfg(feature = "rocm")]
fn build_split_qkv_kernel() -> crate::t0::block_dsl::BlockKernel {
    use crate::t0::block_dsl::BlockKernel;
    let wg: u32 = 256;
    let mut kb = BlockKernel::new("split_qkv_prefill", wg);

    let src = kb.arg_ptr("src");
    let q_out = kb.arg_ptr("q_out");
    let k_out = kb.arg_ptr("k_out");
    let v_out = kb.arg_ptr("v_out");
    let q_dim = kb.arg_u32("q_dim");
    let kv_dim = kb.arg_u32("kv_dim");

    let tid = kb.arange(0, wg);
    let pid = kb.program_id(0);
    let zero = kb.const_u32(0);
    let two = kb.const_u32(2);

    let kv2 = kv_dim.mul(&mut kb, two);
    let n_fused = q_dim.add(&mut kb, kv2);

    let src_row = pid.mul(&mut kb, n_fused);
    let q_row = pid.mul(&mut kb, q_dim);
    let kv_row = pid.mul(&mut kb, kv_dim);
    let k_src_base = src_row.add(&mut kb, q_dim);
    let v_src_base = k_src_base.add(&mut kb, kv_dim);

    let iter_q = kb.for_range(zero, q_dim, wg);
    {
        let col = iter_q.add(&mut kb, tid);
        let mask = col.lt(&mut kb, q_dim);
        let src_off = src_row.add(&mut kb, col);
        let dst_off = q_row.add(&mut kb, col);
        let val = kb.load(src, src_off, mask);
        kb.store(q_out, dst_off, val, mask);
    }
    kb.end_for(iter_q);

    let iter_k = kb.for_range(zero, kv_dim, wg);
    {
        let col = iter_k.add(&mut kb, tid);
        let mask = col.lt(&mut kb, kv_dim);
        let src_off = k_src_base.add(&mut kb, col);
        let dst_off = kv_row.add(&mut kb, col);
        let val = kb.load(src, src_off, mask);
        kb.store(k_out, dst_off, val, mask);
    }
    kb.end_for(iter_k);

    let iter_v = kb.for_range(zero, kv_dim, wg);
    {
        let col = iter_v.add(&mut kb, tid);
        let mask = col.lt(&mut kb, kv_dim);
        let src_off = v_src_base.add(&mut kb, col);
        let dst_off = kv_row.add(&mut kb, col);
        let val = kb.load(src, src_off, mask);
        kb.store(v_out, dst_off, val, mask);
    }
    kb.end_for(iter_v);

    kb
}

/// Split fused QKV output `[seq_len, q_dim + 2*kv_dim]` (f32) into three
/// contiguous f32 tensors `[seq_len, q_dim]`, `[seq_len, kv_dim]`, `[seq_len, kv_dim]`.
#[cfg(feature = "rocm")]
pub fn split_qkv(
    fused: &Tensor,
    seq_len: usize,
    q_dim: usize,
    kv_dim: usize,
    runtime: &Arc<GpuRuntime>,
) -> Result<(Tensor, Tensor, Tensor), String> {
    crate::profile_scope!("split_qkv");
    let n_fused = q_dim + 2 * kv_dim;
    assert_eq!(fused.shape(), &[seq_len, n_fused], "split_qkv: unexpected fused shape");

    let kernel = runtime.ensure_kernel_blockdsl("split_qkv_prefill", || build_split_qkv_kernel())?;

    let q_buf = runtime.alloc_f32_uninit(seq_len * q_dim)?;
    let k_buf = runtime.alloc_f32_uninit(seq_len * kv_dim)?;
    let v_buf = runtime.alloc_f32_uninit(seq_len * kv_dim)?;

    let ka = crate::kernargs![
        fused.buffer().gpu_addr() => u64,
        q_buf.gpu_addr() => u64,
        k_buf.gpu_addr() => u64,
        v_buf.gpu_addr() => u64,
        q_dim as u32 => u32,
        kv_dim as u32 => u32
    ];
    runtime.dispatch(&kernel, [seq_len as u32 * 256, 1, 1], &ka)?;

    let q = Tensor::from_buffer(Arc::new(q_buf), runtime, &[seq_len, q_dim], DType::F32, "q_split");
    let k = Tensor::from_buffer(Arc::new(k_buf), runtime, &[seq_len, kv_dim], DType::F32, "k_split");
    let v = Tensor::from_buffer(Arc::new(v_buf), runtime, &[seq_len, kv_dim], DType::F32, "v_split");
    Ok((q, k, v))
}
