//! Offline gfx1100 sweep for the four Qwen3-4B prefill projections.
//! cargo run --release --features rocm --example qwen3_4b_sweep
use t0_gpu::{
    ignis::gpu_context::GpuRuntime,
    t0::gemm_gen::{self, GemmConfig as G},
};
fn main() -> Result<(), String> {
    let r = GpuRuntime::new()?;
    let mut seed = 17u32;
    let mut input = |n: usize| {
        let buf = r.device.alloc_vram(n * 2)?;
        let data: Vec<_> = (0..n)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = ((seed >> 16) as i32 - 32768) as f32 / 32768.;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        buf.write_bytes(0, &data);
        Ok::<_, String>((buf, data))
    };
    println!("projection,m,config,median_us,p90_us");
    for (name, k, n) in [
        ("gate_up", 2560, 19456),
        ("down", 9728, 2560),
        ("qkv", 2560, 6144),
        ("wo", 4096, 2560),
    ] {
        let (x, x_host) = input(1024 * k)?;
        let (w, w_host) = input(k * n)?;
        let y = r.alloc_f32_uninit(1024 * n)?;
        for m in [32usize, 64, 128, 256, 512, 1024] {
            let mut reference = None;
            for cfg in [
                G::tile_32x64_k16(),
                G::tile_32x64_k32(),
                G::tile_32x128_k16(),
                G::tile_64x64_k16(),
                G::tile_64x64_k32(),
                G::tile_64x64_k64(),
                G::tile_128x64_k16(),
                G::tile_128x64_k32(),
            ] {
                if !cfg.is_feasible()
                    || cfg.split_k.is_some()
                    || m % cfg.tile_m as usize != 0
                    || k % cfg.tile_k as usize != 0
                    || n % cfg.tile_n as usize != 0
                {
                    continue;
                }
                let kernel = r.ensure_kernel_t0(
                    &cfg.name(),
                    || gemm_gen::generate(&cfg),
                    [cfg.wg_size, 1, 1],
                    cfg.lds_total(),
                )?;
                let ka = gemm_gen::build_kernargs(
                    x.gpu_addr(),
                    w.gpu_addr(),
                    y.gpu_addr(),
                    k as u32,
                    n as u32,
                    m as u32,
                    &cfg,
                );
                let (gx, gy) = gemm_gen::compute_grid_auto(&cfg, m as u32, n as u32);
                y.zero();
                let run = || r.dispatch(&kernel, [gx, gy, 1], &ka);
                for _ in 0..5 {
                    run()?;
                }
                let mut times = Vec::new();
                for _ in 0..101 {
                    let start = std::time::Instant::now();
                    run()?;
                    times.push(start.elapsed().as_secs_f64() * 1e6);
                }
                times.sort_by(f64::total_cmp);
                let data = r.read_f32(&y, m * n);
                // Check against independent f64 dots as well as the complete
                // reference output. BF16 inputs have already been truncated.
                for (row, col) in [(0, 0), (m / 2, n / 3), (m - 1, n - 1)] {
                    let expected = (0..k)
                        .map(|i| bf16(&x_host, row * k + i) * bf16(&w_host, col * k + i))
                        .sum::<f64>();
                    let got = data[row * n + col] as f64;
                    if (got - expected).abs() > 0.002 + 0.0001 * expected.abs() {
                        return Err(format!(
                            "{} {name} M={m} [{row},{col}] {got} vs {expected}",
                            cfg.name()
                        ));
                    }
                }
                if !data.iter().all(|v| v.is_finite())
                    || reference.get_or_insert_with(|| data.clone()) != &data
                {
                    return Err(format!("mismatch {name} M={m} {}", cfg.name()));
                }
                println!(
                    "{name},{m},{},{:.2},{:.2}",
                    cfg.name(),
                    times[50],
                    times[90]
                );
            }
        }
    }
    Ok(())
}

fn bf16(data: &[u8], i: usize) -> f64 {
    f32::from_le_bytes([0, 0, data[2 * i], data[2 * i + 1]]) as f64
}
