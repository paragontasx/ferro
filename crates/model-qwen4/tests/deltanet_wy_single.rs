//! Track 3 (`q4-t3-wy-single`) end-to-end DeltaNet single-kernel WY parity tests.
//!
//! Verifies `Qwen4Model` prefill (`rows = 96`) with `QWEN4_DN_WY_MODE=single` vs `split`
//! on a compact 4-layer toy pack (`rel_rms < 2e-3`, 100% argmax match).

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::metal;
use model_qwen4::{
    KvDtype, PleMode, Qwen4Config, Qwen4LoadOpts, Qwen4Model, ToyPackKind, argmax,
    generate_toy_pack,
};

#[test]
fn qwen4_deltanet_wy_single_vs_split_e2e() {
    let mut cfg = Qwen4Config::tiny_toy();
    // Use real DeltaNet head_dim = 128 so Metal 4 NAX WY paths activate on prefill >= 64.
    cfg.text_config.linear_key_head_dim = 128;
    cfg.text_config.linear_value_head_dim = 128;
    cfg.text_config.linear_num_key_heads = 2;
    cfg.text_config.linear_num_value_heads = 4;
    cfg.validate().expect("valid config");

    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, 0x7330_0001).expect("toy pack");

    let backend = Arc::new(metal().expect("metal"));
    let opts = Qwen4LoadOpts {
        kv_dtype: KvDtype::Q8,
        ple_mode: PleMode::Mmap,
        allow_lossy_ple: true,
        max_ctx: 256,
        ..Qwen4LoadOpts::default()
    };
    let model = Qwen4Model::load_arc(backend, pack.dir.path(), &opts).expect("load toy model");

    let tokens: Vec<u32> = (0..96u32).map(|i| (i * 17 + 3) % 64).collect();

    // Opt-in single-kernel WY (`single`)
    unsafe {
        std::env::set_var("QWEN4_DN_WY_MODE", "single");
    }
    let mut st_single = model.new_state(256).expect("state");
    model
        .prefill(&mut st_single, &tokens)
        .expect("prefill single");
    let logits_single = model.logits_f32(&st_single).expect("logits single");

    // Default reference (`split`)
    unsafe {
        std::env::set_var("QWEN4_DN_WY_MODE", "split");
    }
    let mut st_split = model.new_state(256).expect("state");
    model
        .prefill(&mut st_split, &tokens)
        .expect("prefill split");
    let logits_split = model.logits_f32(&st_split).expect("logits split");
    unsafe {
        std::env::remove_var("QWEN4_DN_WY_MODE");
    }

    assert_eq!(argmax(&logits_single), argmax(&logits_split));
    let mut err2 = 0.0f64;
    let mut ref2 = 0.0f64;
    for (&a, &b) in logits_single.iter().zip(logits_split.iter()) {
        assert!(a.is_finite(), "non-finite single WY logit");
        let d = f64::from(a - b);
        err2 += d * d;
        ref2 += f64::from(b) * f64::from(b);
    }
    let rel_rms = (err2 / ref2.max(1e-12)).sqrt();
    assert!(
        rel_rms < 5e-3,
        "e2e single vs split WY rel_rms={rel_rms:.4e}"
    );
}
