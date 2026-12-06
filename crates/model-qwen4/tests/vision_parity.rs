//! Metal GPU vs FP32 CPU twin parity tests for Wave Q5:
//! - `smart_resize`, bilinear `pos_embed` interpolation, axial 2D vision RoPE, PNG/WebP decode
//! - `Qwen4VisionTower` (Metal) vs `VisionTwin` (FP32 CPU) across square, non-square, unaligned
//!   bicubic-resized, and multi-frame video inputs on both HF BF16 and MLX affine quantized packs
//! - Interleaved 3D mRoPE text-only bitwise equivalence to 1D RoPE
//! - End-to-end multimodal image+text prefill (dense & sparse QSA, split chunks) + incremental
//!   decode parity (`max_abs < 5e-3`, 100% argmax match) and `--disable-vision` behavior.

#![cfg(target_os = "macos")]

use std::sync::Arc;

use gpu_rt::{Elem, metal};
use model_qwen4::twin::ops::{apply_partial_mrope_inplace, apply_partial_rope_inplace};
use model_qwen4::{
    AdmitOpts, ImagePreprocessConfig, KvDtype, MediaPlacement, PleMode, Qwen4Config, Qwen4LoadOpts,
    Qwen4Model, RgbImage, ToyPackKind, TwinModel, VisionConfig, argmax, bilinear_pos_embed_interp,
    compute_3d_position_ids, decode_image_bytes, generate_toy_pack, max_abs_diff,
    merged_image_tokens, mrope_axis_map, preprocess_rgb, preprocess_rgb_frames, smart_resize,
};

const SEED: u64 = 0x5157_4E34_5649_5335;

fn make_gradient_rgb(height: u32, width: u32, salt: u32) -> RgbImage {
    let mut pixels = Vec::with_capacity((height * width * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 19 + y * 7 + salt * 31) % 256) as u8;
            let g = ((x * 5 + y * 23 + salt * 17) % 256) as u8;
            let b = ((x * 13 + y * 11 + salt * 43 + 90) % 256) as u8;
            pixels.extend_from_slice(&[r, g, b]);
        }
    }
    RgbImage::from_rgb(height, width, pixels).expect("valid rgb")
}

fn encode_rgb_png(rgb: &RgbImage) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, rgb.width, rgb.height);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("png header");
        writer.write_image_data(&rgb.pixels).expect("png data");
    }
    out
}

#[test]
fn vision_smart_resize_bilinear_interp_png_decode_and_3d_mrope_geometry() {
    // 1. Full Qwen4-35B-A3B smart_resize bounds (factor=32, [65536, 16777216]).
    let full = Qwen4Config::full_35b_a3b();
    let vc_full = full.vision_config.as_ref().expect("full vision_config");
    assert_eq!(vc_full.factor(), 32);
    assert_eq!(vc_full.head_dim(), 72);
    assert_eq!(vc_full.patch_in_dim(), 1536);
    assert_eq!(vc_full.num_grid_per_side(), 48);

    // 512x512 -> stays 512x512 -> 16*16 = 256 merged tokens.
    let (h, w) = smart_resize(512, 512, 32, 65_536, 16_777_216).unwrap();
    assert_eq!((h, w), (512, 512));
    assert_eq!(merged_image_tokens(512, 512, vc_full).unwrap(), 256);

    // Tiny image upscaled to >= 65536 pixels, both multiples of 32.
    let (hs, ws) = smart_resize(100, 200, 32, 65_536, 16_777_216).unwrap();
    assert_eq!(hs % 32, 0);
    assert_eq!(ws % 32, 0);
    assert!(u64::from(hs) * u64::from(ws) >= 65_536);

    // Extreme aspect ratio > 200:1 is rejected.
    assert!(smart_resize(10, 3000, 32, 65_536, 16_777_216).is_err());

    // 2. Interleaved mRoPE axis map for full 35B-A3B: [11, 11, 10] -> 32 rotary pairs.
    let axes = mrope_axis_map([11, 11, 10], 32);
    assert_eq!(axes.len(), 32);
    assert_eq!(axes.iter().filter(|&&a| a == 0).count(), 11);
    assert_eq!(axes.iter().filter(|&&a| a == 1).count(), 11);
    assert_eq!(axes.iter().filter(|&&a| a == 2).count(), 10);
    assert_eq!(&axes[..9], &[0, 1, 2, 0, 1, 2, 0, 1, 2]);
    assert_eq!(&axes[27..32], &[0, 1, 2, 0, 1]);

    // 3. Bilinear pos_embed interpolation on non-square [1, 2, 6] grid over 4x4 table.
    let interp = bilinear_pos_embed_interp([1, 2, 6], 4, 2).unwrap();
    assert_eq!(interp.indices.len(), 12 * 4);
    for p in 0..12 {
        let sum: f32 = interp.weights[p * 4..(p + 1) * 4].iter().sum();
        assert!((sum - 1.0).abs() < 1e-6, "patch {p} weight sum {sum}");
    }
    // Patch 0 is (bh=0,bw=0,sh=0,sw=0) -> (y=0,x=0) -> exact corner 0 with weight 1.0.
    assert_eq!(interp.indices[0], 0);
    assert!((interp.weights[0] - 1.0).abs() < 1e-6);
    // Patch 11 is (bh=0,bw=2,sh=1,sw=1) -> (y=1,x=5) -> bottom-right corner 15.
    let last_base = 11 * 4;
    let w_at_15: f32 = (0..4)
        .filter(|&k| interp.indices[last_base + k] == 15)
        .map(|k| interp.weights[last_base + k])
        .sum();
    assert!((w_at_15 - 1.0).abs() < 1e-6);

    // 4. 3D position IDs across [2 text, vis_start, 3 img_pad (1x2x6 -> 1x3 merged), vis_end, 2 text].
    let prompt = vec![10, 11, 58, 60, 60, 60, 59, 12, 13];
    let ([pt, ph, pw], next_rp) =
        compute_3d_position_ids(&prompt, Some(60), Some(61), &[[1, 2, 6]], 2, 0).unwrap();
    // Text tokens 0,1,2 -> (0,0,0), (1,1,1), (2,2,2).
    // Image tokens 3,4,5 (mh=1, mw=3) -> t=[3,3,3], h=[3,3,3], w=[3,4,5]; cur_pos advances by max(1,3)=3 -> 6.
    // Tokens 6,7,8 -> (6,6,6), (7,7,7), (8,8,8); next_rp = 9.
    assert_eq!(pt, vec![0, 1, 2, 3, 3, 3, 6, 7, 8]);
    assert_eq!(ph, vec![0, 1, 2, 3, 3, 3, 6, 7, 8]);
    assert_eq!(pw, vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(next_rp, 9);

    // 5. Pure-Rust PNG decode roundtrip.
    let src = make_gradient_rgb(8, 16, 7);
    let png_bytes = encode_rgb_png(&src);
    let decoded = decode_image_bytes(&png_bytes).expect("decode png");
    assert_eq!(decoded, src);
}

#[test]
fn vision_tower_metal_vs_twin_bf16_and_mlx_affine_non_square() {
    let mut cfg_bf16 = Qwen4Config::tiny_toy_multimodal();
    cfg_bf16.text_config.mrope_section = [1, 1, 0];

    let mut cfg_mlx = Qwen4Config::tiny_toy_multimodal();
    cfg_mlx.text_config.hidden_size = 64;
    cfg_mlx.text_config.hc_lowrank = 32;
    cfg_mlx.text_config.head_dim = 32;
    cfg_mlx.text_config.mrope_section = [2, 1, 1];
    cfg_mlx.text_config.moe_intermediate_size = 32;
    cfg_mlx.text_config.shared_expert_intermediate_size = 32;
    cfg_mlx.text_config.ple_embed_dim = 64;
    cfg_mlx.vision_config = Some(VisionConfig::tiny_toy(64));
    cfg_mlx.validate().expect("mlx multimodal cfg valid");

    let cases: [(&str, Qwen4Config, ToyPackKind); 2] = [
        ("hf_bf16", cfg_bf16, ToyPackKind::HfBf16),
        (
            "mlx_vlm_q8",
            cfg_mlx,
            ToyPackKind::MlxVlmMixed {
                default_bits: 8,
                group_size: 32,
                ple_bits: 8,
            },
        ),
    ];

    for (label, cfg, kind) in cases {
        let pack = generate_toy_pack(&cfg, kind, SEED).expect("generate multimodal toy pack");
        let admit_opts = AdmitOpts {
            disable_vision: false,
            ..AdmitOpts::text_only()
        };
        let (report, twin) = TwinModel::load_dir(pack.path(), &admit_opts).expect("load twin");
        assert!(report.has_vision, "{label}: expected admitted vision");
        let vtwin = twin.vision.as_ref().expect("twin vision");

        let bk = metal().expect("metal backend");
        let model =
            Qwen4Model::load(bk, pack.path(), &Qwen4LoadOpts::default()).expect("load Metal model");
        assert!(model.has_vision(), "{label}: expected Metal vision");

        // Test square, two non-square aspect ratios, and an unaligned size triggering bicubic smart_resize.
        for (idx, (h, w)) in [(16, 16), (8, 24), (24, 16), (13, 19)]
            .into_iter()
            .enumerate()
        {
            let rgb = make_gradient_rgb(h, w, idx as u32 + 1);
            let patches = preprocess_rgb(&rgb, &vtwin.config).expect("preprocess_rgb");
            let cpu_emb = vtwin.forward(&patches).expect("cpu vision forward");
            let gpu_enc = model.encode_image(&rgb).expect("gpu encode_image");
            let gpu_emb = model
                .read_encoded_image_f32(&gpu_enc)
                .expect("readback vision");

            assert_eq!(gpu_enc.grid_thw, patches.grid_thw);
            assert_eq!(gpu_emb.len(), cpu_emb.len());
            let diff = max_abs_diff(&cpu_emb, &gpu_emb);
            eprintln!(
                "vision_parity[{label}] {h}x{w} -> grid={:?} merged_tokens={} max_abs={diff:.6}",
                patches.grid_thw, gpu_enc.num_tokens
            );
            assert!(
                diff < 5e-3,
                "{label} {h}x{w} vision max_abs {diff:.6} >= 5e-3"
            );
        }

        // Also test multi-frame video (4 frames -> grid_t = 2).
        let frames = vec![
            make_gradient_rgb(8, 16, 10),
            make_gradient_rgb(8, 16, 20),
            make_gradient_rgb(8, 16, 30),
            make_gradient_rgb(8, 16, 40),
        ];
        let pcfg = ImagePreprocessConfig::from_vision_config(&vtwin.config);
        let vid_patches = preprocess_rgb_frames(&frames, &pcfg).expect("preprocess video");
        assert_eq!(vid_patches.grid_thw, [2, 2, 4]);
        let cpu_vid = vtwin.forward(&vid_patches).expect("cpu video forward");
        let gpu_vid_enc = model
            .encode_patches(&vid_patches)
            .expect("gpu encode video");
        let gpu_vid = model
            .read_encoded_image_f32(&gpu_vid_enc)
            .expect("readback video");
        let vid_diff = max_abs_diff(&cpu_vid, &gpu_vid);
        eprintln!(
            "vision_parity[{label}] video 4x(8x16) -> grid={:?} merged_tokens={} max_abs={vid_diff:.6}",
            vid_patches.grid_thw, gpu_vid_enc.num_tokens
        );
        assert!(
            vid_diff < 5e-3,
            "{label} video vision max_abs {vid_diff:.6} >= 5e-3"
        );
    }
}

#[test]
fn mrope_text_only_is_bitwise_identical_to_1d_rope() {
    // 1. CPU RoPE bitwise equivalence for pure-text (p, p, p) across full 35B-A3B [11, 11, 10].
    let mut v1d: Vec<f32> = (0..256).map(|i| ((i as f32) * 0.037).sin()).collect();
    let mut v3d = v1d.clone();
    apply_partial_rope_inplace(&mut v1d, 64, 137, 10_000_000.0);
    apply_partial_mrope_inplace(&mut v3d, 64, [137, 137, 137], [11, 11, 10], 10_000_000.0);
    for (a, b) in v1d.iter().zip(v3d.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "CPU 3D (p,p,p) != 1D RoPE");
    }

    // 2. Metal GPU bitwise equivalence: 1D prefill vs explicit 3D [p, p, p] prefill.
    let mut cfg = Qwen4Config::tiny_toy_multimodal();
    cfg.text_config.head_dim = 32;
    cfg.text_config.mrope_section = [2, 1, 1];
    cfg.validate().unwrap();
    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).unwrap();

    let bk = metal().expect("metal");
    let model = Qwen4Model::load(bk, pack.path(), &Qwen4LoadOpts::default()).unwrap();
    let tokens: Vec<u32> = vec![4, 9, 15, 22, 31, 7, 18, 25, 33, 12];
    let pos3d: Vec<[u32; 3]> = (0..tokens.len() as u32).map(|p| [p, p, p]).collect();

    let mut st_1d = model.new_state(64).unwrap();
    model.prefill(&mut st_1d, &tokens).unwrap();
    let logits_1d = model.logits_f32(&st_1d).unwrap();

    let mut st_3d = model.new_state(64).unwrap();
    model
        .prefill_slice_with_pos3d(&mut st_3d, &tokens, &pos3d, tokens.len() as u32, &[], true)
        .unwrap();
    let logits_3d = model.logits_f32(&st_3d).unwrap();

    for (i, (a, b)) in logits_1d.iter().zip(logits_3d.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "GPU 3D (p,p,p) logit[{i}] {b} != 1D {a}"
        );
    }
}

#[test]
fn multimodal_prefill_and_incremental_decode_match_cpu_twin_and_disable_vision() {
    let mut cfg = Qwen4Config::tiny_toy_multimodal();
    cfg.text_config.head_dim = 32;
    cfg.text_config.mrope_section = [2, 1, 1];
    // Keep indexer_budget = 8 so our multimodal prompt (length > 16) exercises BOTH dense and
    // sparse QSA with 3D interleaved mRoPE!
    cfg.text_config.indexer_budget = 8;
    cfg.validate().unwrap();

    let pack = generate_toy_pack(&cfg, ToyPackKind::HfBf16, SEED).unwrap();

    // Verify `--disable-vision` cleanly skips vision admission & loading.
    let bk_novis = Arc::new(metal().expect("metal"));
    let model_novis =
        Qwen4Model::load_arc_with_vision(bk_novis, pack.path(), &Qwen4LoadOpts::default(), true)
            .expect("load with disable_vision");
    assert!(!model_novis.has_vision());
    assert!(!model_novis.admission().has_vision);

    let admit_opts = AdmitOpts {
        disable_vision: false,
        ..AdmitOpts::text_only()
    };
    let (_, twin) = TwinModel::load_dir(pack.path(), &admit_opts).unwrap();

    let vis_start = cfg.vision_start_token_id.unwrap();
    let vis_end = cfg.vision_end_token_id.unwrap();
    let img_pad = cfg.image_token_id.unwrap();

    let img1 = make_gradient_rgb(8, 24, 1); // grid [1, 2, 6] -> 1*3 = 3 merged tokens (advances rope_pos by 3)
    let img2 = make_gradient_rgb(16, 16, 2); // grid [1, 4, 4] -> 2*2 = 4 merged tokens (advances rope_pos by 2)

    // Prompt: [3 text] + <vs> + 3*<img_pad> + <ve> + [4 text] + <vs> + 4*<img_pad> + <ve> + [4 text] = 22 tokens.
    let mut prompt = vec![5, 12, 19, vis_start];
    let img1_pos = prompt.len();
    prompt.extend(std::iter::repeat_n(img_pad, 3));
    prompt.push(vis_end);
    prompt.extend_from_slice(&[21, 7, 14, 28, vis_start]);
    let img2_pos = prompt.len();
    prompt.extend(std::iter::repeat_n(img_pad, 4));
    prompt.push(vis_end);
    prompt.extend_from_slice(&[3, 17, 29, 8]);
    assert_eq!(prompt.len(), 22);
    // Expected rope_pos: 3 + 1 + max(1,3)=3 + 1 + 4 + 1 + max(2,2)=2 + 1 + 4 = 20 (differs from seq_len=22!).

    let mut twin_st = twin.new_state();
    let twin_prefill = twin
        .prefill_with_media(
            &mut twin_st,
            &prompt,
            &[(img1_pos, &img1), (img2_pos, &img2)],
        )
        .expect("twin multimodal prefill");
    assert_eq!(twin_st.seq_len, 22);
    assert_eq!(twin_st.rope_pos, 20);

    // Run Metal GPU with BOTH Fp16 and Q8 KV AND a small max_chunk=5 that splits right through
    // BOTH image spans to verify chunk-boundary overlay slicing + 3D mRoPE indexer tail tracking!
    for kv_dtype in [KvDtype::Fp16, KvDtype::Q8] {
        let bk = metal().expect("metal");
        let load_opts = Qwen4LoadOpts {
            ple_mode: PleMode::Mmap,
            ple_path: None,
            allow_lossy_ple: false,
            kv_dtype,
            max_ctx: 128,
            max_chunk: 5,
            exl3_trunk_mode: model_qwen4::Exl3TrunkMode::Auto,
        };
        let model = Qwen4Model::load_with_act_dtype(
            Arc::new(bk),
            pack.path(),
            &load_opts,
            false,
            Elem::F32,
        )
        .unwrap();
        let enc1 = model.encode_image(&img1).unwrap();
        let enc2 = model.encode_image(&img2).unwrap();

        let mut gpu_st = model.new_state(128).unwrap();
        model
            .prefill_with_media(
                &mut gpu_st,
                &prompt,
                &[
                    MediaPlacement {
                        first_pos: img1_pos as u32,
                        image: &enc1,
                    },
                    MediaPlacement {
                        first_pos: img2_pos as u32,
                        image: &enc2,
                    },
                ],
            )
            .expect("gpu multimodal prefill");
        assert_eq!(gpu_st.seq_len(), 22);
        assert_eq!(gpu_st.rope_pos(), 20);

        let gpu_prefill_logits = model.logits_f32(&gpu_st).unwrap();
        let cpu_prefill_logits = twin_prefill.last().unwrap();
        let prefill_diff = max_abs_diff(cpu_prefill_logits, &gpu_prefill_logits);
        let cpu_tok = argmax(cpu_prefill_logits) as u32;
        let gpu_tok = model.argmax(&gpu_st).unwrap();
        eprintln!(
            "multimodal_prefill[{kv_dtype:?}] max_abs={prefill_diff:.6} cpu_tok={cpu_tok} gpu_tok={gpu_tok}"
        );
        let tol = if kv_dtype == KvDtype::Fp16 {
            5e-3
        } else {
            2e-2
        };
        assert!(
            prefill_diff < tol,
            "{kv_dtype:?} multimodal prefill max_abs {prefill_diff:.6} >= {tol}"
        );
        assert_eq!(gpu_tok, cpu_tok, "{kv_dtype:?} prefill argmax mismatch");

        // Run 8 incremental decode steps after multimodal prefill and verify 100% argmax match!
        let mut twin_dec = twin_st.clone();
        let mut next_tok = cpu_tok;
        let mut max_dec_diff = 0.0f32;
        for step in 0..8 {
            let cpu_l = twin.decode_step(&mut twin_dec, next_tok).unwrap();
            model.decode_step(&mut gpu_st, next_tok).unwrap();
            assert_eq!(gpu_st.seq_len(), twin_dec.seq_len as u32);
            assert_eq!(gpu_st.rope_pos(), twin_dec.rope_pos as u32);

            let gpu_l = model.logits_f32(&gpu_st).unwrap();
            let d = max_abs_diff(&cpu_l, &gpu_l);
            max_dec_diff = max_dec_diff.max(d);
            let ct = argmax(&cpu_l) as u32;
            let gt = model.argmax(&gpu_st).unwrap();
            assert_eq!(gt, ct, "{kv_dtype:?} decode step {step} argmax mismatch");
            assert!(
                d < tol,
                "{kv_dtype:?} decode step {step} max_abs {d:.6} >= {tol}"
            );
            next_tok = ct;
        }
        eprintln!("multimodal_decode_8steps[{kv_dtype:?}] max_abs={max_dec_diff:.6} argmax=8/8");
    }
}
