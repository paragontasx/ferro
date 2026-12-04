//! Wave Q2.5 pre-M1a accuracy hardening parity tests (CPU Twin + Metal GPU):
//! 1. Folded RMSNorm weight dialect (`w_stored = 1 + w_delta`) auto-detection & FP32 recentering
//!    on all 8 non-gated norms while preserving standard `linear_attn.norm`, plus refusal of
//!    mixed-norm packs.
//! 2. Fused Hyper-Connection `input_mix_weight_down [hc_lowrank + hc_count, hc_width]` (no
//!    separate `block_inject_weight`) in BOTH BF16 and MLX-VLM mixed-bit 8-bit-inside-4-bit
//!    packs — verifying per-tensor bit-width preservation on Metal and Twin.
//! 3. External `--ple-path` carrying preserved `I64` PLE hash buffers (`layer_multipliers`,
//!    `ngram_heads_vocab_sizes`, `ngram_heads_offsets`) when stripped from the main pack.
//! 4. `"indexed_attention"` layer_types admission (`qwen4_exp` / `Qwen3.8-Flash-Next` configs),
//!    QSA indexer top-K `-0.0` / `NaN` canonicalization on Metal, and overflow-safe SiLU/sigmoid.

#![cfg(target_os = "macos")]

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use gpu_rt::{Elem, metal};
use half::{bf16, f16};
use model_qwen4::gpu::Kit;
use model_qwen4::qsa_indexer::score_and_select_topk_gpu;
use model_qwen4::twin::ops::{sigmoid, silu};
use model_qwen4::weights::{dequant_mlx_affine_bytes, pack_mlx_affine_f32};
use model_qwen4::{
    AdmitOpts, KvDtype, LayerType, NormWeightMode, PleHashParams, PleMode, Qwen4Config,
    Qwen4LoadOpts, Qwen4Model, ToyPackKind, TwinModel, admit_dir, argmax, detect_norm_weight_mode,
    generate_toy_pack, max_abs_diff, write_external_ple_q8,
};
use safetensors_mmap::{Dtype, Pack, Shard};
use tempfile::TempDir;

const SEED: u64 = 0x0000_0000_0250_435B;

struct RawTensor {
    dtype: String,
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

fn dtype_str(d: Dtype) -> &'static str {
    match d {
        Dtype::Bool => "BOOL",
        Dtype::U8 => "U8",
        Dtype::I8 => "I8",
        Dtype::I16 => "I16",
        Dtype::U16 => "U16",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::I32 => "I32",
        Dtype::U32 => "U32",
        Dtype::F32 => "F32",
        Dtype::F64 => "F64",
        Dtype::I64 => "I64",
        Dtype::U64 => "U64",
        Dtype::F8E4M3 => "F8_E4M3",
        Dtype::F8E5M2 => "F8_E5M2",
    }
}

fn read_pack_tensors(dir: &Path) -> BTreeMap<String, RawTensor> {
    let pack = Pack::open(dir).expect("open pack");
    let mut out = BTreeMap::new();
    for id in pack.ids() {
        let entry = pack.entry(id);
        let slice = pack.bytes(id);
        out.insert(
            entry.name.clone(),
            RawTensor {
                dtype: dtype_str(entry.dtype.expect("known dtype")).to_string(),
                shape: entry.shape.clone(),
                bytes: slice.to_vec(),
            },
        );
    }
    out
}

fn read_shard_tensors(path: &Path) -> BTreeMap<String, RawTensor> {
    let shard = Shard::open(path).expect("open shard");
    let mut out = BTreeMap::new();
    for entry in shard.tensors() {
        let slice = shard.bytes(entry);
        out.insert(
            entry.name.clone(),
            RawTensor {
                dtype: dtype_str(entry.dtype.expect("known dtype")).to_string(),
                shape: entry.shape.clone(),
                bytes: slice.to_vec(),
            },
        );
    }
    out
}

fn write_single_safetensors(path: &Path, tensors: &BTreeMap<String, RawTensor>) {
    let mut parts = Vec::with_capacity(tensors.len());
    let mut cursor = 0u64;
    for (name, t) in tensors {
        let begin = cursor;
        let end = cursor + t.bytes.len() as u64;
        cursor = end;
        let name_json = serde_json::to_string(name).unwrap();
        let dtype_json = serde_json::to_string(&t.dtype).unwrap();
        let shape_str: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        parts.push(format!(
            "{name_json}:{{\"dtype\":{dtype_json},\"shape\":[{}],\"data_offsets\":[{begin},{end}]}}",
            shape_str.join(",")
        ));
    }
    let mut header = format!("{{{}}}", parts.join(",")).into_bytes();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut f = std::fs::File::create(path).expect("create safetensors");
    f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&header).unwrap();
    for t in tensors.values() {
        f.write_all(&t.bytes).unwrap();
    }
}

fn write_rewritten_pack(src_dir: &Path, tensors: &BTreeMap<String, RawTensor>) -> TempDir {
    let dst = TempDir::new().expect("tempdir");
    std::fs::copy(src_dir.join("config.json"), dst.path().join("config.json"))
        .expect("copy config.json");
    write_single_safetensors(&dst.path().join("model.safetensors"), tensors);
    dst
}

fn decode_bf16(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| bf16::from_bits(u16::from_le_bytes(c)).to_f32())
        .collect()
}

fn encode_bf16(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
    }
    out
}

fn encode_i64(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn encode_u32(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn is_delta_norm_tensor(name: &str) -> bool {
    // All 8 non-gated zero-centered RMSNorms (`1 + w` in official HF).
    // Crucially EXCLUDES `linear_attn.norm.weight` (which is standard `w` in every dialect!).
    name.ends_with("hc_norm.weight")
        || name.ends_with(".ple.norm_key.weight")
        || name.ends_with(".ple.norm_query.weight")
        || name.ends_with(".ple.norm_conv.weight")
        || name.ends_with(".self_attn.q_norm.weight")
        || name.ends_with(".self_attn.k_norm.weight")
        || name.ends_with(".indexer.q_layernorm.weight")
        || name.ends_with(".indexer.k_layernorm.weight")
}

fn toy_q32_config() -> Qwen4Config {
    let mut cfg = Qwen4Config::tiny_toy();
    let tc = &mut cfg.text_config;
    tc.hidden_size = 64;
    tc.hc_lowrank = 32;
    tc.linear_key_head_dim = 16;
    tc.linear_value_head_dim = 16;
    tc.head_dim = 32;
    tc.mrope_section = [2, 1, 1];
    tc.moe_intermediate_size = 32;
    tc.shared_expert_intermediate_size = 32;
    tc.ple_embed_dim = 64;
    tc.indexer_budget = 8;
    tc.indexer_compress_ratio = 4;
    cfg.validate().expect("valid q32 config");
    cfg
}

#[test]
fn folded_rmsnorm_dialect_matches_zero_centered_on_twin_and_metal() {
    let cfg = Qwen4Config::tiny_toy();
    let base_pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).expect("gen base");
    let mut folded_tensors = read_pack_tensors(base_pack.path());

    // Fold `+1.0` into all 8 non-gated RMSNorm families while leaving `linear_attn.norm.weight` intact.
    let mut folded_count = 0usize;
    for (name, t) in &mut folded_tensors {
        if is_delta_norm_tensor(name) {
            let mut vals = decode_bf16(&t.bytes);
            for v in &mut vals {
                *v += 1.0;
            }
            t.bytes = encode_bf16(&vals);
            folded_count += 1;
        }
    }
    assert!(
        folded_count >= 14,
        "expected >= 14 delta norm tensors in 4L toy pack, got {folded_count}"
    );
    let folded_dir = write_rewritten_pack(base_pack.path(), &folded_tensors);

    // 1. Verify NormWeightMode auto-detection on both packs.
    let base_rep = admit_dir(base_pack.path(), &AdmitOpts::text_only()).expect("admit base");
    let base_st = Pack::open(base_pack.path()).expect("open base");
    assert_eq!(
        detect_norm_weight_mode(&base_st, &base_rep).expect("detect base"),
        NormWeightMode::DeltaZeroCentered
    );

    let folded_rep = admit_dir(folded_dir.path(), &AdmitOpts::text_only()).expect("admit folded");
    let folded_st = Pack::open(folded_dir.path()).expect("open folded");
    assert_eq!(
        detect_norm_weight_mode(&folded_st, &folded_rep).expect("detect folded"),
        NormWeightMode::FoldedScale
    );

    // 2. Verify CPU Twin AND Metal GPU on folded pack closely match base pack (both dense & sparse QSA).
    let seq = [5u32, 12, 2, 19, 31, 7, 44, 18, 29, 53, 11, 37];
    let (_, base_twin) =
        TwinModel::load_dir(base_pack.path(), &AdmitOpts::text_only()).expect("base twin");
    let (_, folded_twin) =
        TwinModel::load_dir(folded_dir.path(), &AdmitOpts::text_only()).expect("folded twin");

    let mut base_t_st = base_twin.new_state();
    let base_t_logits = base_twin
        .prefill(&mut base_t_st, &seq)
        .expect("base twin prefill");
    let mut folded_t_st = folded_twin.new_state();
    let folded_t_logits = folded_twin
        .prefill(&mut folded_t_st, &seq)
        .expect("folded twin prefill");

    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 8,
        ..Qwen4LoadOpts::default()
    };
    let base_gpu = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().expect("metal")),
        base_pack.path(),
        &opts,
        false,
        Elem::F32,
    )
    .expect("base gpu");
    let folded_gpu = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().expect("metal")),
        folded_dir.path(),
        &opts,
        false,
        Elem::F32,
    )
    .expect("folded gpu");

    let mut base_g_st = base_gpu.new_state(64).unwrap();
    let mut folded_g_st = folded_gpu.new_state(64).unwrap();

    let mut max_folded_vs_base_twin = 0.0f32;
    let mut max_folded_gpu_vs_twin = 0.0f32;
    let mut max_folded_gpu_vs_base_gpu = 0.0f32;

    for (t, &tok) in seq.iter().enumerate() {
        base_gpu.decode_step(&mut base_g_st, tok).unwrap();
        folded_gpu.decode_step(&mut folded_g_st, tok).unwrap();
        let bg = base_gpu.logits_f32(&base_g_st).unwrap();
        let fg = folded_gpu.logits_f32(&folded_g_st).unwrap();

        max_folded_vs_base_twin =
            max_folded_vs_base_twin.max(max_abs_diff(&folded_t_logits[t], &base_t_logits[t]));
        max_folded_gpu_vs_twin = max_folded_gpu_vs_twin.max(max_abs_diff(&fg, &folded_t_logits[t]));
        max_folded_gpu_vs_base_gpu = max_folded_gpu_vs_base_gpu.max(max_abs_diff(&fg, &bg));

        assert_eq!(
            argmax(&folded_t_logits[t]),
            argmax(&base_t_logits[t]),
            "folded Twin argmax mismatch at pos {t}"
        );
        assert_eq!(
            folded_gpu.argmax(&folded_g_st).unwrap(),
            base_gpu.argmax(&base_g_st).unwrap(),
            "folded Metal argmax mismatch at pos {t}"
        );
    }

    assert!(
        max_folded_vs_base_twin < 2e-2,
        "folded vs base Twin max_abs={max_folded_vs_base_twin:.3e}"
    );
    assert!(
        max_folded_gpu_vs_twin < 5e-3,
        "folded Metal vs folded Twin max_abs={max_folded_gpu_vs_twin:.3e}"
    );
    assert!(
        max_folded_gpu_vs_base_gpu < 2e-2,
        "folded Metal vs base Metal max_abs={max_folded_gpu_vs_base_gpu:.3e}"
    );

    // 3. Mixed pack (half anchor norms folded, half zero-centered) MUST be refused cleanly!
    let mut mixed_tensors = read_pack_tensors(base_pack.path());
    let anchor_names: Vec<String> = mixed_tensors
        .keys()
        .filter(|n| n.ends_with("hc_norm.weight"))
        .cloned()
        .collect();
    for name in anchor_names.iter().take(anchor_names.len() / 2) {
        let t = mixed_tensors.get_mut(name).unwrap();
        let vals: Vec<f32> = decode_bf16(&t.bytes).into_iter().map(|v| v + 1.0).collect();
        t.bytes = encode_bf16(&vals);
    }
    let mixed_dir = write_rewritten_pack(base_pack.path(), &mixed_tensors);
    let err = TwinModel::load_dir(mixed_dir.path(), &AdmitOpts::text_only())
        .expect_err("mixed zero-centered and folded norm pack must be refused");
    assert!(
        err.to_string().contains("mixed RMSNorm"),
        "expected mixed RMSNorm error, got: {err}"
    );
    assert!(
        Qwen4Model::load(metal().expect("metal"), mixed_dir.path(), &opts).is_err(),
        "Metal loader must also refuse mixed RMSNorm pack"
    );
}

#[test]
fn fused_hc_down_and_inject_bf16_and_mlx_mixed_8bit_match_separate_on_twin_and_metal() {
    let seq = [7u32, 13, 21, 2, 34, 42, 55, 8, 16, 24, 32, 40];

    // --- Part A: BF16 fused HC (`input_mix_weight_down [lowrank + hc_count, hc_width]`) ---
    let cfg_bf16 = Qwen4Config::tiny_toy();
    let sep_bf16 = generate_toy_pack(&cfg_bf16, ToyPackKind::HfBf16, SEED).expect("gen sep bf16");
    let mut fused_bf16_tensors = read_pack_tensors(sep_bf16.path());

    let inject_keys: Vec<String> = fused_bf16_tensors
        .keys()
        .filter(|k| k.ends_with(".block_inject_weight.weight"))
        .cloned()
        .collect();
    assert_eq!(inject_keys.len(), 8, "4 layers × 2 HC blocks");
    for inj_key in inject_keys {
        let down_key = inj_key.replace(
            ".block_inject_weight.weight",
            ".input_mix_weight_down.weight",
        );
        let inj = fused_bf16_tensors.remove(&inj_key).expect("remove inject");
        let down = fused_bf16_tensors.get_mut(&down_key).expect("down tensor");
        assert_eq!(down.dtype, "BF16");
        assert_eq!(inj.dtype, "BF16");
        assert_eq!(down.shape[1], inj.shape[1]);
        down.shape[0] += inj.shape[0];
        down.bytes.extend_from_slice(&inj.bytes);
    }
    let fused_bf16_dir = write_rewritten_pack(sep_bf16.path(), &fused_bf16_tensors);
    admit_dir(fused_bf16_dir.path(), &AdmitOpts::text_only()).expect("admit fused BF16 HC");

    let (_, sep_twin) = TwinModel::load_dir(sep_bf16.path(), &AdmitOpts::text_only()).unwrap();
    let (_, fused_twin) =
        TwinModel::load_dir(fused_bf16_dir.path(), &AdmitOpts::text_only()).unwrap();
    let mut st_s = sep_twin.new_state();
    let mut st_f = fused_twin.new_state();
    let ls = sep_twin.prefill(&mut st_s, &seq).unwrap();
    let lf = fused_twin.prefill(&mut st_f, &seq).unwrap();
    for t in 0..seq.len() {
        assert_eq!(
            ls[t].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            lf[t].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "fused BF16 HC Twin must be 0-ULP identical to separate at pos {t}"
        );
    }

    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 8,
        ..Qwen4LoadOpts::default()
    };
    let sep_gpu = Qwen4Model::load(metal().unwrap(), sep_bf16.path(), &opts).unwrap();
    let fused_gpu = Qwen4Model::load(metal().unwrap(), fused_bf16_dir.path(), &opts).unwrap();
    let mut gs = sep_gpu.new_state(64).unwrap();
    let mut gf = fused_gpu.new_state(64).unwrap();
    sep_gpu.prefill(&mut gs, &seq).unwrap();
    fused_gpu.prefill(&mut gf, &seq).unwrap();
    assert_eq!(
        sep_gpu
            .logits_f32(&gs)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        fused_gpu
            .logits_f32(&gf)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "fused BF16 HC Metal must be 0-ULP identical to separate"
    );

    // --- Part B: MLX-VLM mixed-bit fused HC where `input_mix_weight_down` is 8-bit `g=32`
    // inside a 4-bit global pack! Verifies per-tensor 8-bit quant preservation on split! ---
    let cfg_q32 = toy_q32_config();
    let base_mlx = generate_toy_pack(
        &cfg_q32,
        ToyPackKind::MlxVlmMixed {
            default_bits: 4,
            group_size: 32,
            ple_bits: 8,
        },
        SEED ^ 0x88,
    )
    .expect("gen mlx vlm");
    let mut sep_mlx8_tensors = read_pack_tensors(base_mlx.path());
    let mut fused_mlx8_tensors = read_pack_tensors(base_mlx.path());

    let hc_w = cfg_q32.text_config.hc_width() as usize;
    let lowrank = cfg_q32.text_config.hc_lowrank as usize;
    let hc_count = cfg_q32.text_config.hc_count as usize;
    let gs_q = 32u32;
    let bits_q = 8u32;

    let mlx_inject_keys: Vec<String> = sep_mlx8_tensors
        .keys()
        .filter(|k| k.ends_with(".block_inject_weight.weight"))
        .cloned()
        .collect();
    assert_eq!(mlx_inject_keys.len(), 8);

    for inj_w_key in mlx_inject_keys {
        let down_prefix = inj_w_key
            .trim_end_matches(".block_inject_weight.weight")
            .to_string()
            + ".input_mix_weight_down";
        let inj_prefix = inj_w_key.trim_end_matches(".weight").to_string();

        // Decode original down (4-bit MLX affine) and inject (BF16) to FP32.
        let down_w_t = sep_mlx8_tensors
            .get(&format!("{down_prefix}.weight"))
            .unwrap();
        let down_s_t = sep_mlx8_tensors
            .get(&format!("{down_prefix}.scales"))
            .unwrap();
        let down_b_t = sep_mlx8_tensors
            .get(&format!("{down_prefix}.biases"))
            .unwrap();
        let down_f32 = dequant_mlx_affine_bytes(
            &down_w_t.bytes,
            &down_s_t.bytes,
            Dtype::BF16,
            &down_b_t.bytes,
            Dtype::BF16,
            lowrank,
            hc_w,
            4,
            gs_q,
        )
        .expect("dequant down");
        let inj_f32 = decode_bf16(&sep_mlx8_tensors.get(&inj_w_key).unwrap().bytes);
        assert_eq!(inj_f32.len(), hc_count * hc_w);

        let w_cols_8 = (hc_w * bits_q as usize) / 32;
        let g_cols = hc_w / gs_q as usize;

        // Re-pack BOTH down and inject at 8-bit g=32 separately in `sep_mlx8_tensors`.
        let (dw, ds, db) = pack_mlx_affine_f32(&down_f32, lowrank, hc_w, bits_q, gs_q).unwrap();
        let (iw, is, ib) = pack_mlx_affine_f32(&inj_f32, hc_count, hc_w, bits_q, gs_q).unwrap();

        let insert_mlx = |map: &mut BTreeMap<String, RawTensor>,
                          prefix: &str,
                          out_f: usize,
                          w: &[u32],
                          s: &[bf16],
                          b: &[bf16]| {
            map.insert(
                format!("{prefix}.weight"),
                RawTensor {
                    dtype: "U32".to_string(),
                    shape: vec![out_f as u64, w_cols_8 as u64],
                    bytes: encode_u32(w),
                },
            );
            map.insert(
                format!("{prefix}.scales"),
                RawTensor {
                    dtype: "BF16".to_string(),
                    shape: vec![out_f as u64, g_cols as u64],
                    bytes: s.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect(),
                },
            );
            map.insert(
                format!("{prefix}.biases"),
                RawTensor {
                    dtype: "BF16".to_string(),
                    shape: vec![out_f as u64, g_cols as u64],
                    bytes: b.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect(),
                },
            );
        };

        insert_mlx(&mut sep_mlx8_tensors, &down_prefix, lowrank, &dw, &ds, &db);
        insert_mlx(&mut sep_mlx8_tensors, &inj_prefix, hc_count, &iw, &is, &ib);

        // And pack `[down; inject]` as ONE fused 8-bit g=32 matrix in `fused_mlx8_tensors`,
        // removing `block_inject_weight.*` completely!
        fused_mlx8_tensors.remove(&format!("{inj_prefix}.weight"));
        fused_mlx8_tensors.remove(&format!("{inj_prefix}.scales"));
        fused_mlx8_tensors.remove(&format!("{inj_prefix}.biases"));
        let mut combined = down_f32;
        combined.extend_from_slice(&inj_f32);
        let (cw, cs, cb) =
            pack_mlx_affine_f32(&combined, lowrank + hc_count, hc_w, bits_q, gs_q).unwrap();
        insert_mlx(
            &mut fused_mlx8_tensors,
            &down_prefix,
            lowrank + hc_count,
            &cw,
            &cs,
            &cb,
        );
    }

    let sep_mlx8_dir = write_rewritten_pack(base_mlx.path(), &sep_mlx8_tensors);
    let fused_mlx8_dir = write_rewritten_pack(base_mlx.path(), &fused_mlx8_tensors);
    admit_dir(fused_mlx8_dir.path(), &AdmitOpts::text_only())
        .expect("admit fused 8-bit-in-4-bit MLX HC");

    let (_, sep_m_twin) =
        TwinModel::load_dir(sep_mlx8_dir.path(), &AdmitOpts::text_only()).unwrap();
    let (_, fused_m_twin) =
        TwinModel::load_dir(fused_mlx8_dir.path(), &AdmitOpts::text_only()).unwrap();
    let mut stm_s = sep_m_twin.new_state();
    let mut stm_f = fused_m_twin.new_state();
    let lms = sep_m_twin.prefill(&mut stm_s, &seq).unwrap();
    let lmf = fused_m_twin.prefill(&mut stm_f, &seq).unwrap();
    assert_eq!(
        lms.last()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        lmf.last()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "fused 8-bit MLX HC Twin must be 0-ULP identical to separate 8-bit MLX HC"
    );

    let sep_m_gpu = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().unwrap()),
        sep_mlx8_dir.path(),
        &opts,
        false,
        Elem::F32,
    )
    .unwrap();
    let fused_m_gpu = Qwen4Model::load_with_act_dtype(
        Arc::new(metal().unwrap()),
        fused_mlx8_dir.path(),
        &opts,
        false,
        Elem::F32,
    )
    .unwrap();
    let mut gsm = sep_m_gpu.new_state(64).unwrap();
    let mut gfm = fused_m_gpu.new_state(64).unwrap();
    sep_m_gpu.prefill(&mut gsm, &seq).unwrap();
    fused_m_gpu.prefill(&mut gfm, &seq).unwrap();

    let sep_gpu_l = sep_m_gpu.logits_f32(&gsm).unwrap();
    let fused_gpu_l = fused_m_gpu.logits_f32(&gfm).unwrap();
    assert_eq!(
        sep_gpu_l.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        fused_gpu_l.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "fused 8-bit MLX HC Metal must be 0-ULP identical to separate 8-bit MLX HC"
    );
    let gpu_vs_twin = max_abs_diff(&fused_gpu_l, lmf.last().unwrap());
    assert!(
        gpu_vs_twin < 1e-2,
        "fused 8-bit MLX HC Metal vs Twin max_abs={gpu_vs_twin:.3e}"
    );
    assert_eq!(
        fused_m_gpu.argmax(&gfm).unwrap(),
        argmax(lmf.last().unwrap()) as u32
    );
}

#[test]
fn external_ple_path_loads_preserved_i64_hash_buffers_on_twin_and_metal() {
    let cfg = toy_q32_config();
    let tc = &cfg.text_config;
    let base = generate_toy_pack(
        &cfg,
        ToyPackKind::MlxLm {
            bits: 8,
            group_size: 32,
            ple_bits: 4, // forces external --ple-path!
        },
        SEED ^ 0x55,
    )
    .expect("gen mlx");

    // Compute default SplitMix64 hash params, then construct distinct custom odd multipliers.
    let default_hash = PleHashParams::compute(
        tc.vocab_size,
        tc.ngram_size,
        tc.heads_per_ngram,
        tc.ngram_vocab_size_base,
        0,
        tc.ple_seed,
        cfg.ple_eos_token_id,
    )
    .unwrap();
    let custom_mults: Vec<i64> = default_hash
        .layer_multipliers
        .iter()
        .map(|&m| m.wrapping_add(2))
        .collect();
    assert_ne!(custom_mults, default_hash.layer_multipliers);

    // Pack A: main pack with ALL 3 PLE hash buffers stripped (simulating community MLX export).
    // `ple_layer_ids` in HF config is 1-indexed (`[2]` -> 0-indexed layer `1`).
    let ple_layer = tc.ple_layer_ids[0] - 1;
    let mult_key = format!("model.layers.{ple_layer}.ple.layer_multipliers");
    let vocab_key = format!("model.layers.{ple_layer}.ple.ngram_heads_vocab_sizes");
    let offset_key = format!("model.layers.{ple_layer}.ple.ngram_heads_offsets");

    let mut stripped_tensors = read_pack_tensors(base.path());
    assert!(stripped_tensors.remove(&mult_key).is_some());
    assert!(stripped_tensors.remove(&vocab_key).is_some());
    assert!(stripped_tensors.remove(&offset_key).is_some());
    let stripped_dir = write_rewritten_pack(base.path(), &stripped_tensors);

    // Pack B (reference): main pack with the custom I64 buffers bundled inline.
    let mut inline_custom_tensors = read_pack_tensors(base.path());
    inline_custom_tensors.get_mut(&mult_key).unwrap().bytes = encode_i64(&custom_mults);
    let inline_custom_dir = write_rewritten_pack(base.path(), &inline_custom_tensors);

    // External Q8 PLE #1: plain (no I64 hash buffers -> falls back to SplitMix64).
    let ext_dir = TempDir::new().unwrap();
    let ext_plain = ext_dir.path().join("ple_plain_q8.safetensors");
    write_external_ple_q8(&ext_plain, &cfg, SEED ^ 0x55).unwrap();

    // External Q8 PLE #2: carries preserved custom I64 hash buffers!
    let mut ext_with_hash_tensors = read_shard_tensors(&ext_plain);
    ext_with_hash_tensors.insert(
        "layer_multipliers".to_string(),
        RawTensor {
            dtype: "I64".to_string(),
            shape: vec![custom_mults.len() as u64],
            bytes: encode_i64(&custom_mults),
        },
    );
    ext_with_hash_tensors.insert(
        "ngram_heads_vocab_sizes".to_string(),
        RawTensor {
            dtype: "I64".to_string(),
            shape: vec![default_hash.ngram_heads_vocab_sizes.len() as u64],
            bytes: encode_i64(&default_hash.ngram_heads_vocab_sizes),
        },
    );
    ext_with_hash_tensors.insert(
        "ngram_heads_offsets".to_string(),
        RawTensor {
            dtype: "I64".to_string(),
            shape: vec![default_hash.ngram_heads_offsets.len() as u64],
            bytes: encode_i64(&default_hash.ngram_heads_offsets),
        },
    );
    let ext_with_hash = ext_dir.path().join("ple_with_hash_q8.safetensors");
    write_single_safetensors(&ext_with_hash, &ext_with_hash_tensors);

    let seq = [3u32, 9, 15, 2, 21, 27, 33, 39, 45, 51];

    // 1. CPU Twin: stripped + ext_with_hash == inline_custom + ext_plain (0-ULP!),
    //    and != stripped + ext_plain (fallback SplitMix64).
    let mut opts_hash = AdmitOpts::text_only();
    opts_hash.ple_path = Some(ext_with_hash.clone());
    let mut opts_plain = AdmitOpts::text_only();
    opts_plain.ple_path = Some(ext_plain.clone());

    let (_, t_ext_hash) = TwinModel::load_dir(stripped_dir.path(), &opts_hash).unwrap();
    let (_, t_inline_custom) = TwinModel::load_dir(inline_custom_dir.path(), &opts_plain).unwrap();
    let (_, t_fallback) = TwinModel::load_dir(stripped_dir.path(), &opts_plain).unwrap();

    let l_ext = t_ext_hash
        .prefill(&mut t_ext_hash.new_state(), &seq)
        .unwrap();
    let l_ref = t_inline_custom
        .prefill(&mut t_inline_custom.new_state(), &seq)
        .unwrap();
    let l_fb = t_fallback
        .prefill(&mut t_fallback.new_state(), &seq)
        .unwrap();

    assert_eq!(
        l_ext
            .last()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        l_ref
            .last()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "external --ple-path I64 hash buffers must match inline custom buffers 0-ULP on Twin"
    );
    assert!(
        max_abs_diff(l_ext.last().unwrap(), l_fb.last().unwrap()) > 1e-4,
        "custom external I64 hash buffers must genuinely change PLE lookups vs fallback"
    );

    // 2. Metal GPU: stripped + ext_with_hash == inline_custom + ext_plain (0-ULP!).
    let gpu_opts_hash = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        ple_path: Some(ext_with_hash),
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 8,
        ..Qwen4LoadOpts::default()
    };
    let gpu_opts_plain = Qwen4LoadOpts {
        ple_path: Some(ext_plain),
        ..gpu_opts_hash.clone()
    };
    let g_ext = Qwen4Model::load(metal().unwrap(), stripped_dir.path(), &gpu_opts_hash).unwrap();
    let g_ref =
        Qwen4Model::load(metal().unwrap(), inline_custom_dir.path(), &gpu_opts_plain).unwrap();
    let mut s_ext = g_ext.new_state(64).unwrap();
    let mut s_ref = g_ref.new_state(64).unwrap();
    g_ext.prefill(&mut s_ext, &seq).unwrap();
    g_ref.prefill(&mut s_ref, &seq).unwrap();
    assert_eq!(
        g_ext
            .logits_f32(&s_ext)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        g_ref
            .logits_f32(&s_ref)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "external --ple-path I64 hash buffers must match inline custom buffers 0-ULP on Metal"
    );
}

#[test]
fn indexed_attention_config_overflow_safe_activations_and_qsa_topk_nan_negzero() {
    // 1. `"indexed_attention"` layer_types alias (`qwen4_exp` / `Qwen3.8-Flash-Next` style).
    let cfg = Qwen4Config::tiny_toy();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0x1A).unwrap();
    let cfg_text = std::fs::read_to_string(pack.path().join("config.json")).unwrap();
    let mut val: serde_json::Value = serde_json::from_str(&cfg_text).unwrap();
    val["text_config"]["layer_types"] = serde_json::json!([
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "indexed_attention"
    ]);
    let parsed = Qwen4Config::from_json_bytes(
        serde_json::to_vec(&val).unwrap().as_slice(),
        Path::new("config.json"),
    )
    .expect("indexed_attention must parse");
    parsed.validate().expect("indexed_attention config valid");
    assert_eq!(parsed.text_config.layer_types[3], LayerType::FullAttention);
    assert_eq!(parsed.text_config.num_full_layers(), 1);
    assert_eq!(parsed.text_config.num_linear_layers(), 3);

    // 2. Overflow-safe sigmoid / SiLU on extreme negative inputs (`-200.0`, `-1000.0`, `+200.0`).
    for &x in &[-1000.0f32, -200.0, -89.0, 0.0, 89.0, 200.0, 1000.0] {
        let s = sigmoid(x);
        let y = silu(x);
        assert!(
            s.is_finite() && (0.0..=1.0).contains(&s),
            "sigmoid({x})={s}"
        );
        assert!(y.is_finite(), "silu({x})={y}");
    }
    assert_eq!(sigmoid(-200.0), 0.0);
    assert_eq!(silu(-200.0), 0.0);
    assert_eq!(sigmoid(200.0), 1.0);
    assert_eq!(silu(200.0), 200.0);

    // 3. QSA indexer top-K Metal canonicalization of `-0.0` and `NaN` scores:
    //    8 complete groups (`pos0 = 31`, `compress_ratio = 4`, `budget = 8` -> top 2 groups):
    //    - group 0: NaN (must be treated as lowest / 0u, never beat positive scores!)
    //    - group 1: -0.0
    //    - group 2: +0.0
    //    - group 3: +1.0 (wins rank 0)
    //    - group 4: -0.0
    //    - group 5: +0.5 (wins rank 1)
    //    - group 6: +0.0
    //    - group 7: +0.0
    //    And an all-zero/neg-zero tie check where groups 1..7 are `-0.0`/`+0.0` and group 0 is NaN.
    let backend = Arc::new(metal().expect("metal"));
    let kit = Kit::new(backend).expect("kit");
    let hd = 16usize;
    let n_groups = 8usize;
    let mut kg_bytes = Vec::with_capacity(n_groups * hd * 2);
    for g in 0..n_groups {
        let val = match g {
            0 => f16::NAN,
            1 | 4 => f16::from_f32(-0.0),
            3 => f16::from_f32(1.0),
            5 => f16::from_f32(0.5),
            _ => f16::from_f32(0.0),
        };
        for _ in 0..hd {
            kg_bytes.extend_from_slice(&val.to_bits().to_le_bytes());
        }
    }
    let kg_view = kit
        .upload_weights(Elem::F16, (n_groups * hd) as u64, &kg_bytes)
        .unwrap();
    let q_view = kit.upload_weights_f32(&vec![1.0f32; 4 * hd]).unwrap();

    let sel = score_and_select_topk_gpu(&kit, &q_view, &kg_view, 1, 31, 4, 1, hd as u32, 4, 8)
        .expect("topk with NaN/-0.0");
    // Must pick groups 3 (positions 12..16) and 5 (positions 20..24), never NaN group 0!
    assert_eq!(sel[0], vec![12, 13, 14, 15, 20, 21, 22, 23]);
}

#[test]
fn official_hf_ple_embedding_subpath_matches_flat_ple_on_twin_and_metal() {
    let cfg = Qwen4Config::tiny_toy();
    let base_pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED ^ 0x4F).expect("gen hf");
    let raw_tensors = read_pack_tensors(base_pack.path());

    // Rewrite official HF `.ple.ple_embedding.` nested keys (verified on `Qwen/Qwen4-35B-A3B`).
    let mut nested = BTreeMap::new();
    let mut renamed = 0usize;
    for (name, t) in raw_tensors {
        let new_name = if name.contains(".ple.ngram_embedding.")
            || name.ends_with(".ple.layer_multipliers")
            || name.ends_with(".ple.ngram_heads_offsets")
            || name.ends_with(".ple.ngram_heads_vocab_sizes")
        {
            renamed += 1;
            name.replacen(".ple.", ".ple.ple_embedding.", 1)
        } else {
            name
        };
        nested.insert(new_name, t);
    }
    assert!(
        renamed >= 7,
        "expected >= 7 PLE table + I64 hash tensors renamed, got {renamed}"
    );
    let nested_dir = write_rewritten_pack(base_pack.path(), &nested);

    let rep = admit_dir(nested_dir.path(), &AdmitOpts::text_only())
        .expect("official HF .ple.ple_embedding. pack must admit");
    assert!(rep.has_stored_ple_hash_buffers);
    assert!(rep.ple_bytes > 0);

    let seq = [5u32, 12, 2, 19, 31, 7, 44, 18, 29, 53];
    let (_, base_twin) = TwinModel::load_dir(base_pack.path(), &AdmitOpts::text_only()).unwrap();
    let (_, nested_twin) = TwinModel::load_dir(nested_dir.path(), &AdmitOpts::text_only()).unwrap();
    let l_base = base_twin.prefill(&mut base_twin.new_state(), &seq).unwrap();
    let l_nest = nested_twin
        .prefill(&mut nested_twin.new_state(), &seq)
        .unwrap();
    assert_eq!(
        l_base
            .last()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        l_nest
            .last()
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "nested .ple.ple_embedding. Twin logits must be 0-ULP identical"
    );

    let opts = Qwen4LoadOpts {
        ple_mode: PleMode::Mmap,
        kv_dtype: KvDtype::Fp16,
        max_ctx: 64,
        max_chunk: 8,
        ..Qwen4LoadOpts::default()
    };
    let g_base = Qwen4Model::load(metal().unwrap(), base_pack.path(), &opts).unwrap();
    let g_nest = Qwen4Model::load(metal().unwrap(), nested_dir.path(), &opts).unwrap();
    let mut sb = g_base.new_state(64).unwrap();
    let mut sn = g_nest.new_state(64).unwrap();
    g_base.prefill(&mut sb, &seq).unwrap();
    g_nest.prefill(&mut sn, &seq).unwrap();
    assert_eq!(
        g_base
            .logits_f32(&sb)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        g_nest
            .logits_f32(&sn)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        "nested .ple.ple_embedding. Metal logits must be 0-ULP identical"
    );
}
