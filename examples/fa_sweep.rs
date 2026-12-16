//! Compare Qwen3-4B FA wave sizes with the original GPU kernel and CPU samples.
//! Set T0_FA_CHECKS to repeat full readbacks at M=1024 outside timing.
use t0_gpu::{ignis::gpu_context::GpuRuntime, t0::flash_attn_kernels::*};
fn main() -> Result<(), String> {
    let r = GpuRuntime::new()?;
    let checks: usize = std::env::var("T0_FA_CHECKS")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .map_err(|_| "invalid T0_FA_CHECKS")?;
    let mut seed = 21u32;
    let mut input = |n| {
        let data: Vec<_> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32) as f32 / 2147483648.
            })
            .collect();
        let buf = r.alloc_f32(n)?;
        r.write_f32(&buf, &data);
        Ok::<_, String>((buf, data))
    };
    let (q, qh) = input(1024 * 4096)?;
    let (k, kh) = input(1024 * 1024)?;
    let (v, vh) = input(1024 * 1024)?;
    let y = r.alloc(1024 * 4096 * 2)?;
    let scale = 1f32 / 128f32.sqrt();
    for (m, pos) in [
        (17usize, 7usize),
        (128, 0),
        (256, 0),
        (384, 0),
        (512, 0),
        (513, 123),
        (1024, 0),
    ] {
        let mut reference: Option<Vec<u8>> = None;
        for h in [1usize, 2, 4] {
            let kernel = r.ensure_kernel_blockdsl(
                &format!("fa_prefill_w32_bf16_128_gqa4_h{h}_v10"),
                || {
                    if h == 1 {
                        build_flash_attn_prefill_w32_bf16(2)
                    } else {
                        build_prefill_grouped(2, h)
                    }
                },
            )?;
            let ka = t0_gpu::kernargs![
                q.gpu_addr() => u64, k.gpu_addr() => u64, v.gpu_addr() => u64,
                y.gpu_addr() => u64, scale => f32, 1024 => u32, 4096 => u32, pos as u32 => u32
            ];
            y.zero();
            let mut times = vec![];
            for _ in 0..15 {
                let start = std::time::Instant::now();
                r.dispatch(&kernel, [1024 / h as u32, m as u32, 1], &ka)?;
                times.push(start.elapsed().as_secs_f64() * 1e6);
            }
            times.drain(..4);
            times.sort_by(f64::total_cmp);
            let data = r.read_bytes_fast(&y, m * 4096 * 2)?;
            let errors = reference
                .as_ref()
                .map_or(0, |x| x.iter().zip(&data).filter(|(a, b)| a != b).count());
            println!(
                "{m} pos={pos} heads={h} {:.1} us diff_bytes={errors}",
                times[5]
            );
            assert_eq!(errors, 0);
            for (row, head, col) in [(0, 0, 0), (m / 2, 15, 39), (m - 1, 31, 127)] {
                let start = row * 4096 + head * 128;
                let mut denom = 0.;
                let mut sum = 0.;
                for t in 0..=row + pos {
                    let kv = t * 1024 + (head / 4) * 128;
                    let score = (0..128)
                        .map(|d| qh[start + d] as f64 * kh[kv + d] as f64)
                        .sum::<f64>()
                        / 128f64.sqrt();
                    let weight = score.exp();
                    denom += weight;
                    sum += weight * vh[kv + col] as f64;
                }
                let idx = 2 * (start + col);
                let got = f32::from_le_bytes([0, 0, data[idx], data[idx + 1]]) as f64;
                let expected = sum / denom;
                assert!(
                    (got - expected).abs() <= 0.008 * expected.abs() + 1e-6,
                    "{got} vs {expected}"
                );
            }
            if m == 1024 && h == 4 && checks > 0 {
                for rep in 0..checks {
                    r.dispatch(&kernel, [1024 / h as u32, m as u32, 1], &ka)?;
                    let check = r.read_bytes_fast(&y, data.len())?;
                    if let Some(i) = check.iter().zip(&data).position(|(a, b)| a != b) {
                        return Err(format!("rep {rep} byte {i}: {} vs {}", check[i], data[i]));
                    }
                }
                println!("M={m} heads={h} exact_repeats={checks}");
            }
            if reference.is_none() {
                reference = Some(data);
            }
        }
    }
    Ok(())
}
