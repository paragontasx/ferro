//! Synthetic 48-visit Inkling 2 Mini HR-NAX decode dispatch-gap micro-audit (Track C).
//!
//! Builds an in-tempdir synthetic 24-layer / 48-visit (`core 6..18 x 3 passes`, `topk = 8`,
//! `local_layer_ids` & `attn_res_block = 6` identical to real Inkling 2 Mini) toy-width (`H=128`,
//! `I=128`, `E=32`, `V=4096`) HR-NAX Cand A model (<100 MiB total, zero real weights) so the
//! compute/DRAM work is negligible and every microsecond of CPU encoding, Metal submission/wakeup,
//! and on-GPU inter-dispatch/barrier overhead across all 48 visits is directly exposed.
//!
//! Run with:
//! `cargo test -p model-inkling2 --release --test decode_gap -- --ignored --nocapture`

#![cfg(target_os = "macos")]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use gpu_rt::{Backend, ScratchPool, metal};
use hrnax_format::{HrnaxPack, Tier};
use hrnax_kernels::{HrnaxKernels, KernelOpts as HrnaxKernelOpts};
use hrnax_ref::{PackOptions, QuantizationConfig, TensorSpec, expected_manifest};
use model_common::Cx;
use model_inkling2::config::Config;
use model_inkling2::pack::hrnax_arch_from_config;
use model_inkling2::toypack::{TEMPLATE, TOY_GENERATION_CONFIG, TOY_MARKER, TOY_TOKENIZER};
use model_inkling2::{HrnaxPackSource, Input, Logits, Model, ModelOpts};
use ops::Ops;
use safetensors_mmap::testkit::{write_index, write_shard};
use serde_json::{Value, json};

const REAL_CONFIG: &str = include_str!("data/inkling2_config.json");

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    let m = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[m - 1] + xs[m])
    } else {
        xs[m]
    }
}

fn pct(mut xs: Vec<f64>, p: f64) -> f64 {
    xs.sort_by(f64::total_cmp);
    let idx = ((xs.len() as f64 - 1.0) * p).round() as usize;
    xs[idx.min(xs.len() - 1)]
}

fn synth_48visit_config_json() -> String {
    let mut v: Value = serde_json::from_str(REAL_CONFIG).expect("real config parses");
    let t = v["text_config"].as_object_mut().expect("text_config");
    // Preserve EXACT 48-visit Inkling 2 Mini topology:
    // 24 layers, core_start=6, core_end=18, num_passes=3 -> 6 + 36 + 6 = 48 visits,
    // identical local_layer_ids (40 sliding + 8 full), n_layers_per_attn_res_block=6,
    // gate_rank=64, topk=8. Shrink widths to H=128, I=128, E=32, V=4096 (~25 MiB weights).
    for (k, x) in [
        ("hidden_size", json!(128)),
        ("vocab_size", json!(4096)),
        ("unpadded_vocab_size", json!(4096)),
        ("num_attention_heads", json!(8)),
        ("num_key_value_heads", json!(4)),
        ("head_dim", json!(32)),
        ("swa_num_attention_heads", json!(8)),
        ("swa_num_key_value_heads", json!(4)),
        ("swa_head_dim", json!(32)),
        ("d_rel", json!(16)),
        ("rel_extent", json!(16)),
        ("n_routed_experts", json!(32)),
        ("num_experts_per_tok", json!(8)),
        ("intermediate_size", json!(128)),
    ] {
        t.insert(k.into(), x);
    }
    let vis = v["vision_config"].as_object_mut().expect("vision_config");
    for (k, x) in [
        ("text_hidden_size", json!(128)),
        ("projection_hidden_dim", json!(128)),
        ("hidden_size", json!(128)),
        ("num_hidden_layers", json!(2)),
        ("num_attention_heads", json!(2)),
        ("mlp_ratio", json!(1.0)),
        ("posemb_grid_size", json!(4)),
    ] {
        vis.insert(k.into(), x);
    }
    let qcfg = QuantizationConfig::from_options(&PackOptions {
        block_size: None,
        t8_expert_layers: vec![],
        int8_embed: false,
    });
    v["quantization_config"] = serde_json::to_value(&qcfg).expect("qcfg json");
    serde_json::to_string_pretty(&v).expect("json")
}

fn fill_synth_tensor(
    spec: &TensorSpec,
    seed: u64,
    weight_meta: &HashMap<&str, (Tier, u64)>,
) -> Vec<u8> {
    let n = spec.shape.iter().product::<u64>() as usize;
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    for b in spec.name.bytes() {
        s = (s ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
    let mut next_u64 = || {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        s.wrapping_mul(0x2545_f491_4f6c_dd1d)
    };
    if spec.name.ends_with(".hrq_w") {
        let mut out = vec![0u8; n];
        for c in out.chunks_mut(8) {
            let v = next_u64().to_le_bytes();
            c.copy_from_slice(&v[..c.len()]);
        }
        return out;
    }
    if spec.name.ends_with(".hrq_su") {
        let b2 = half::f16::from_f32(1.0).to_bits().to_le_bytes();
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&b2);
        }
        return out;
    }
    if let Some(base) = spec.name.strip_suffix(".hrq_s") {
        let (tier, logical_k) = weight_meta[base];
        let val = match tier {
            Tier::T8 => 0.01 / (logical_k as f32).sqrt(),
            Tier::T4 => 0.15 / (logical_k as f32).sqrt(),
        };
        let b2 = half::f16::from_f32(val).to_bits().to_le_bytes();
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            out.extend_from_slice(&b2);
        }
        return out;
    }
    let val = if spec.name.ends_with("norm.weight")
        || spec.name.ends_with(".scale")
        || spec.name.ends_with(".gamma")
        || (spec.name.contains(".ln_") && spec.name.ends_with(".weight"))
    {
        1.0f32
    } else {
        0.02f32
    };
    match spec.dtype {
        hrnax_ref::DType::F32 => {
            let b4 = val.to_le_bytes();
            let mut out = Vec::with_capacity(n * 4);
            for _ in 0..n {
                out.extend_from_slice(&b4);
            }
            out
        }
        hrnax_ref::DType::BF16 => {
            let b2 = half::bf16::from_f32(val).to_bits().to_le_bytes();
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                out.extend_from_slice(&b2);
            }
            out
        }
        hrnax_ref::DType::F16 => {
            let b2 = half::f16::from_f32(val).to_bits().to_le_bytes();
            let mut out = Vec::with_capacity(n * 2);
            for _ in 0..n {
                out.extend_from_slice(&b2);
            }
            out
        }
        other => panic!("unexpected synth dtype {other:?}"),
    }
}

fn write_synth_48visit_pack(dir: &std::path::Path) -> (Config, model_inkling2::twin::TextConfig) {
    let cfg_json = synth_48visit_config_json();
    let cfg = Config::parse(&cfg_json).expect("48-visit synth config parses");
    let v: Value = serde_json::from_str(&cfg_json).unwrap();
    let tc = model_inkling2::twin::TextConfig::from_json(&v["text_config"]).unwrap();
    assert_eq!(tc.visits().len(), 48, "must have exact 48 visits");

    let opts = PackOptions {
        block_size: None,
        t8_expert_layers: vec![],
        int8_embed: false,
    };
    let arch = hrnax_arch_from_config(&cfg);
    let specs = expected_manifest(&arch, &opts);
    let mut weight_meta: HashMap<&str, (Tier, u64)> = HashMap::new();
    for s in &specs {
        if let Some(base) = s.name.strip_suffix(".hrq_w") {
            let tier = match s.dtype {
                hrnax_ref::DType::I8 => Tier::T8,
                hrnax_ref::DType::U8 => Tier::T4,
                other => panic!("unexpected hrq_w dtype {other:?}"),
            };
            let stored_k = *s.shape.last().unwrap();
            let logical_k = tier.logical_k(stored_k).unwrap();
            weight_meta.insert(base, (tier, logical_k));
        }
    }
    let data: Vec<(&TensorSpec, Vec<u8>)> = specs
        .iter()
        .map(|s| (s, fill_synth_tensor(s, 0x4848_0001, &weight_meta)))
        .collect();
    let file = "model-00001-of-00001.safetensors";
    let refs: Vec<(&str, &str, &[u64], &[u8])> = data
        .iter()
        .map(|(s, b)| {
            (
                s.name.as_str(),
                s.dtype.name(),
                s.shape.as_slice(),
                b.as_slice(),
            )
        })
        .collect();
    write_shard(&dir.join(file), &refs, &[]);
    let ix: Vec<(&str, &str)> = data.iter().map(|(s, _)| (s.name.as_str(), file)).collect();
    write_index(&dir.join("model.safetensors.index.json"), &ix);
    std::fs::write(dir.join("config.json"), &cfg_json).unwrap();
    std::fs::write(dir.join("tokenizer.json"), TOY_TOKENIZER).unwrap();
    std::fs::write(dir.join("generation_config.json"), TOY_GENERATION_CONFIG).unwrap();
    std::fs::write(dir.join("chat_template.jinja"), TEMPLATE).unwrap();
    std::fs::write(
        dir.join(TOY_MARKER),
        "synthetic 48-visit dispatch audit toy pack\n",
    )
    .unwrap();
    (cfg, tc)
}

#[test]
#[ignore = "synthetic 48-visit Inkling 2 decode dispatch-gap audit; run with --release -- --ignored --nocapture"]
fn audit_48visit_decode_dispatch_gap_m5_max() {
    let dir = tempfile::tempdir().unwrap();
    let (cfg, tc) = write_synth_48visit_pack(dir.path());
    let pack = HrnaxPack::open(dir.path()).unwrap();
    assert!(pack.admission().ok(), "{:?}", pack.summary());

    let bk = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let hrnax = Arc::new(
        HrnaxKernels::new_with_pool(Arc::clone(&bk), HrnaxKernelOpts::default(), pool.clone())
            .unwrap(),
    );
    let ops = Arc::new(Ops::new(Arc::clone(&bk), pool).unwrap());
    let cx = Cx::new(ops).with_hrnax(Arc::clone(&hrnax));

    let src = HrnaxPackSource::new(&cfg, &pack).unwrap();
    let model = Model::load(tc.clone(), &src, cx, ModelOpts::default()).unwrap();
    model.warm_decode_rows_pipelines().unwrap();

    let mem = bk.memory();
    println!(
        "\n=== Synthetic 48-Visit Inkling 2 HR-NAX Decode Dispatch-Gap Audit (device={}) ===",
        bk.caps().device_name
    );
    println!(
        "Topology: 24 layers, {} visits (40 sliding + 8 full), topk=8, E=32, H=128, I=128, V=4096 (weights={:.1} MiB, buffers={})",
        tc.visits().len(),
        mem.weights_bytes as f64 / (1024.0 * 1024.0),
        mem.buffers,
    );

    let run_case = |label: &str, prefill_len: usize, step_m: usize, iters: usize| {
        let mut slot = model
            .new_slot((prefill_len + (iters + 10) * step_m + 64) as u32)
            .unwrap();
        let prompt: Vec<u32> = (0..prefill_len)
            .map(|i| ((i * 13 + 7) % 4000) as u32)
            .collect();
        model
            .prefill(&mut slot, &Input::text(&prompt), Logits::None, None)
            .unwrap();

        let step_toks: Vec<u32> = (0..step_m).map(|i| (100 + i) as u32).collect();
        // Warmup (compile any remaining pipelines + wake GPU DVFS)
        for _ in 0..10 {
            let _ = model.decode_with_topk(&mut slot, &step_toks).unwrap();
        }
        let _ = hrnax.take_launches();

        let mut wall_ms = Vec::with_capacity(iters);
        let mut enc_ms = Vec::with_capacity(iters);
        let mut c2w_ms = Vec::with_capacity(iters);
        let mut gpu_ms = Vec::with_capacity(iters);
        let mut gap_ms = Vec::with_capacity(iters);
        let mut sub_ms = Vec::with_capacity(iters);
        let mut host_io_ms = Vec::with_capacity(iters);
        let mut last_t = gpu_rt::LastBatchTiming::default();

        for _ in 0..iters {
            let t0 = Instant::now();
            let _ = model.decode_with_topk(&mut slot, &step_toks).unwrap();
            let w = t0.elapsed().as_secs_f64() * 1e3;
            let t = bk.last_batch_timing();
            last_t = t;
            let e = t.encode_seconds * 1e3;
            let c2w = t.commit_to_wait_seconds * 1e3;
            let g = t.gpu_seconds * 1e3;
            wall_ms.push(w);
            enc_ms.push(e);
            c2w_ms.push(c2w);
            gpu_ms.push(g);
            gap_ms.push(w - g);
            sub_ms.push(c2w - g);
            host_io_ms.push(w - e - c2w);
        }
        let hrnax_launches = hrnax.take_launches();
        let hrnax_per_step: u64 = hrnax_launches.values().sum::<u64>() / iters as u64;

        println!("\n--- {label} (prefill_ctx={prefill_len}, M={step_m}, {iters} iters) ---");
        println!(
            "  Command buffers: 1 | Compute encoders: {} | Dispatches: {} (HR-NAX={hrnax_per_step}, other={}) | Barriers: {}",
            last_t.compute_encoders,
            last_t.dispatches,
            last_t.dispatches as u64 - hrnax_per_step,
            last_t.barriers,
        );
        println!(
            "  wall_ms          : med={:6.3} ms  (p10={:6.3}, p90={:6.3})",
            median(wall_ms.clone()),
            pct(wall_ms.clone(), 0.1),
            pct(wall_ms, 0.9),
        );
        println!(
            "  gpu_ms           : med={:6.3} ms  (p10={:6.3}, p90={:6.3})  [= {:.2} us/dispatch, {:.2} us/barrier]",
            median(gpu_ms.clone()),
            pct(gpu_ms.clone(), 0.1),
            pct(gpu_ms.clone(), 0.9),
            median(gpu_ms.clone()) * 1e3 / f64::from(last_t.dispatches),
            median(gpu_ms) * 1e3 / f64::from(last_t.barriers.max(1)),
        );
        println!(
            "  wall - gpu (gap) : med={:6.3} ms  (p10={:6.3}, p90={:6.3})",
            median(gap_ms.clone()),
            pct(gap_ms.clone(), 0.1),
            pct(gap_ms, 0.9),
        );
        println!(
            "    - encode_ms    : med={:6.3} ms  ({:.2} us/dispatch)  [CPU encoding begin->commit]",
            median(enc_ms.clone()),
            median(enc_ms) * 1e3 / f64::from(last_t.dispatches),
        );
        println!(
            "    - submit+wake  : med={:6.3} ms  [commit->wait minus GPU span]",
            median(sub_ms),
        );
        println!(
            "    - host_rw+glue : med={:6.3} ms  [b.write(ids) + b.read(topk) + Rust]",
            median(host_io_ms),
        );
        println!(
            "    - c2w_ms       : med={:6.3} ms  [commit->wait total]",
            median(c2w_ms),
        );
        let mut items: Vec<(&str, u64)> = hrnax_launches
            .iter()
            .map(|(&k, &v)| (k, v / iters as u64))
            .collect();
        items.sort_by_key(|a| std::cmp::Reverse(a.1));
        println!("  HR-NAX launches/step: {items:?}");
    };

    run_case("M=1 plain decode (short ctx)", 32, 1, 50);
    run_case("M=1 plain decode (1024 ctx)", 1024, 1, 50);
    run_case("M=8 verify step  (short ctx)", 32, 8, 50);
    println!();
}
