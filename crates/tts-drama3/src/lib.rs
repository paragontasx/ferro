//! Clean-room native Rust/Metal streaming Fish Audio Drama 3 TTS engine (`tts-drama3`).
//!
//! Supports BOTH:
//! - Clean-room Ferro EXL3 mixed-precision packs (`drama3-exl3-k192-2.5bpw`: `E=192` or `256`
//!   EXL3 routed experts with uniform or mixed `K in {2, 3, 4}`, 8-bit g64 dense/tower/head,
//!   `~11.4 GB` live GPU).
//! - Standard MLX mixed-quant packs (`mlx-community/fish-audio-drama-3-3bit` / `4bit` / `8bit`:
//!   `switch_mlp` routed experts at 3/4/6/8-bit, 8-bit g64 dense/tower/head, `~19.7 GB`).

#![forbid(unsafe_code)]

pub mod admit;
pub mod backbone;
pub mod bill;
pub mod config;
pub mod dac;
pub mod engine;
pub mod error;
pub mod kernels;
pub mod prompt;
pub mod tower;
pub mod voice_cache;

pub use admit::{Drama3Admission, TensorLoc, admit_drama3_dir, is_drama3_pack};
pub use bill::Drama3Bill;
pub use config::{
    AudioDecoderConfig, DEFAULT_FIRST_CHUNK_FRAMES, DEFAULT_STREAMING_INTERVAL_SECS,
    DEFAULT_VOICE_CACHE_CAPACITY, DEFAULT_VOICE_NAME, Drama3Config, Drama3ExpertFormat,
    Exl3ExpertsMeta, FRAME_RATE_HZ, LIVE_SAMPLE_RATE, NATIVE_SAMPLE_RATE, NUM_CODEBOOKS,
    NUM_RESIDUAL_CODEBOOKS, QAffineSpec, SAMPLES_PER_FRAME, TextConfig,
};
pub use dac::{
    FishDacDecoder, FishDacDecoderState, FishDacEncoder, decode_wav_bytes_mono_44k,
    read_wav_mono_44k,
};
pub use engine::{Drama3Engine, Drama3Request, Drama3SynthStats, Drama3Trace, VoiceWarmStats};
pub use error::{Drama3Error, Result};
pub use prompt::{Drama3Sampler, Drama3Sampling, Drama3Tokenizer};
pub use voice_cache::{
    ResolvedVoice, VoiceCacheKey, VoicePrefixCache, VoiceSpec, default_voices_dir,
    is_legacy_preset_alias, resolve_voice_in_dir,
};

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use super::*;

    fn make_pcm16_wav(samples: &[f32], sample_rate: u32, channels: u16) -> Vec<u8> {
        let data_len = (samples.len() * 2) as u32;
        let riff_len = 36 + data_len;
        let byte_rate = sample_rate * u32::from(channels) * 2;
        let block_align = channels * 2;
        let mut buf = Vec::with_capacity(44 + data_len as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&riff_len.to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf
    }

    #[test]
    fn wav_decoder_mono_and_resample() {
        let tone_24k: Vec<f32> = (0..2400)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * (i as f32) / 24_000.0).sin() * 0.5)
            .collect();
        let wav = make_pcm16_wav(&tone_24k, 24_000, 1);
        let out_44k = decode_wav_bytes_mono_44k(&wav).expect("decode 24k -> 44.1k");
        let expected = (2400.0 * 44_100.0 / 24_000.0) as usize;
        assert!(
            out_44k.len().abs_diff(expected) <= 32,
            "unexpected resampled len {} vs {expected}",
            out_44k.len()
        );
        let peak = out_44k.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        assert!((peak - 0.5).abs() < 0.05, "unexpected peak {peak}");
    }

    #[test]
    fn voice_preset_legacy_aliases_map_to_live_voice() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav = make_pcm16_wav(&[0.0; 2048], 44_100, 1);
        std::fs::write(dir.path().join("relay-drama3.wav"), &wav).unwrap();
        std::fs::write(dir.path().join("relay-drama3.txt"), "Hello there.").unwrap();
        std::fs::write(dir.path().join("custom-voice.wav"), &wav).unwrap();
        std::fs::write(dir.path().join("custom-voice.txt"), "Custom ref.").unwrap();

        for legacy in ["haru-warm", "af_heart", "bf_emma", "serena", "default", ""] {
            assert!(is_legacy_preset_alias(legacy), "should alias `{legacy}`");
            let r = resolve_voice_in_dir(
                &VoiceSpec::Named(legacy.to_string()),
                dir.path(),
                "relay-drama3",
            )
            .unwrap();
            match r {
                ResolvedVoice::Reference {
                    label, ref_text, ..
                } => {
                    assert_eq!(label, "relay-drama3");
                    assert_eq!(ref_text, "Hello there.");
                }
                ResolvedVoice::ZeroShot => panic!("expected relay-drama3 reference"),
            }
        }

        let custom = resolve_voice_in_dir(
            &VoiceSpec::Named("custom-voice".to_string()),
            dir.path(),
            "relay-drama3",
        )
        .unwrap();
        match custom {
            ResolvedVoice::Reference {
                label, ref_text, ..
            } => {
                assert_eq!(label, "custom-voice");
                assert_eq!(ref_text, "Custom ref.");
            }
            ResolvedVoice::ZeroShot => panic!("expected custom-voice reference"),
        }
    }

    #[test]
    fn sampler_repetition_retry_and_greedy() {
        let cfg = Drama3Config {
            model_type: "fish_drama3".into(),
            architectures: vec![],
            eos_token_id: 151_645,
            pad_token_id: None,
            audio_pad_token_id: None,
            semantic_start_token_id: 248_070,
            semantic_end_token_id: 252_165,
            text_config: TextConfig {
                hidden_size: 2048,
                num_hidden_layers: 40,
                num_attention_heads: 16,
                num_key_value_heads: 2,
                head_dim: 256,
                vocab_size: 252_288,
                rms_norm_eps: 1e-6,
                num_experts: 192,
                num_experts_per_tok: 8,
                moe_intermediate_size: 512,
                shared_expert_intermediate_size: 512,
                full_attention_interval: 4,
                linear_conv_kernel_dim: 4,
                linear_key_head_dim: 128,
                linear_value_head_dim: 128,
                linear_num_key_heads: 16,
                linear_num_value_heads: 32,
                layer_types: vec![],
                rope_parameters: None,
                rope_theta: 10_000_000.0,
                partial_rotary_factor: 0.25,
                norm_topk_prob: true,
                max_position_embeddings: 32_768,
            },
            audio_decoder_config: AudioDecoderConfig {
                dim: 2048,
                intermediate_size: 6144,
                n_head: 16,
                n_local_heads: 2,
                head_dim: 256,
                num_shared_layers: 4,
                num_codebooks: 10,
                vocab_size: 4096,
                rope_base: 10_000_000.0,
                partial_rotary_factor: 0.25,
                norm_eps: 1e-6,
                attention_qkv_gate: true,
            },
            quantization: None,
            exl3_experts: None,
        };
        cfg.validate().unwrap();

        let mut logits = vec![-10.0f32; cfg.semantic_head_rows()];
        logits[42] = 5.0;
        let mut s_greedy = Drama3Sampler::new(Drama3Sampling {
            greedy: true,
            ..Default::default()
        });
        assert_eq!(s_greedy.sample_semantic(&logits, &cfg, &[]), 248_070 + 42);

        logits[4096] = 10.0; // EOS row
        assert_eq!(s_greedy.sample_semantic(&logits, &cfg, &[]), 151_645);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn fish_dac_streaming_matches_full_decode_zero_seams() {
        let backend = Arc::new(gpu_rt::metal().expect("metal device"));
        let gpu = kernels::Drama3Gpu::new(backend).expect("gpu");
        let dac = FishDacDecoder::synthetic_for_test(&gpu, 1337).expect("synthetic dac");

        let frames: Vec<[u32; NUM_CODEBOOKS]> = (0..11)
            .map(|f| std::array::from_fn(|cb| ((f * 7 + cb * 3) % 32) as u32))
            .collect();

        // Full 11-frame decode in one call.
        let mut st_full = dac.new_state(&gpu, 16).unwrap();
        let full_pcm = dac.streaming_step(&gpu, &mut st_full, &frames).unwrap();

        // Chunked streaming decode (4 + 3 + 4 = 11 frames).
        let mut st_stream = dac.new_state(&gpu, 16).unwrap();
        let mut stream_pcm = Vec::with_capacity(full_pcm.len());
        stream_pcm.extend_from_slice(
            &dac.streaming_step(&gpu, &mut st_stream, &frames[0..4])
                .unwrap(),
        );
        stream_pcm.extend_from_slice(
            &dac.streaming_step(&gpu, &mut st_stream, &frames[4..7])
                .unwrap(),
        );
        stream_pcm.extend_from_slice(
            &dac.streaming_step(&gpu, &mut st_stream, &frames[7..11])
                .unwrap(),
        );

        assert_eq!(full_pcm.len(), frames.len() * SAMPLES_PER_FRAME);
        assert_eq!(stream_pcm.len(), full_pcm.len());

        let mut max_diff = 0.0f32;
        for (&a, &b) in full_pcm.iter().zip(stream_pcm.iter()) {
            assert!(a.is_finite() && b.is_finite(), "non-finite DAC output");
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(
            max_diff < 1e-4,
            "streaming vs full Fish DAC mismatch: max_diff={max_diff}"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_deltanet_gqa_and_moe_kernels_match_cpu_ref() {
        use gpu_rt::{Backend, Elem};

        let backend = Arc::new(gpu_rt::metal().expect("metal device"));
        let gpu = kernels::Drama3Gpu::new(backend).expect("gpu");

        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.6
        };

        // 1. Gated DeltaNet: conv_silu + recurrence + norm_gate (split 2+2 vs single 4-row prefill!).
        let k_heads = 2usize;
        let v_heads = 4usize;
        let hd = 128usize;
        let conv_dim = k_heads * hd * 2 + v_heads * hd; // 1024
        let rows = 4usize;
        let qkv_raw: Vec<f32> = (0..rows * conv_dim).map(|_| next_f()).collect();
        let conv_w: Vec<f32> = (0..conv_dim * 4).map(|_| next_f()).collect();
        let a_in: Vec<f32> = (0..rows * v_heads).map(|_| next_f()).collect();
        let b_in: Vec<f32> = (0..rows * v_heads).map(|_| next_f()).collect();
        let a_log: Vec<f32> = (0..v_heads).map(|_| next_f() - 1.0).collect();
        let dt_bias: Vec<f32> = (0..v_heads).map(|_| next_f()).collect();
        let z_in: Vec<f32> = (0..rows * v_heads * hd).map(|_| next_f()).collect();
        let norm_w: Vec<f32> = (0..hd).map(|_| next_f().abs() + 0.5).collect();

        let run_dn = |chunk_lens: &[usize]| -> Vec<f32> {
            let conv_w_g = gpu.upload_f32(&conv_w).unwrap();
            let a_log_g = gpu.upload_f32(&a_log).unwrap();
            let dt_b_g = gpu.upload_f32(&dt_bias).unwrap();
            let nw_g = gpu.upload_f32(&norm_w).unwrap();
            let conv_st = gpu.alloc(Elem::F32, 3 * conv_dim).unwrap();
            let ssm_st = gpu.alloc(Elem::F32, v_heads * hd * hd).unwrap();
            let mut out_all = Vec::new();
            let mut off = 0usize;
            for &cl in chunk_lens {
                let qkv_g = gpu
                    .upload_f32(&qkv_raw[off * conv_dim..(off + cl) * conv_dim])
                    .unwrap();
                let a_g = gpu
                    .upload_f32(&a_in[off * v_heads..(off + cl) * v_heads])
                    .unwrap();
                let b_g = gpu
                    .upload_f32(&b_in[off * v_heads..(off + cl) * v_heads])
                    .unwrap();
                let z_g = gpu
                    .upload_f32(&z_in[off * v_heads * hd..(off + cl) * v_heads * hd])
                    .unwrap();
                let qkv_act = gpu.alloc(Elem::F32, cl * conv_dim).unwrap();
                let y_raw = gpu.alloc(Elem::F32, cl * v_heads * hd).unwrap();
                let y_out = gpu.alloc(Elem::F32, cl * v_heads * hd).unwrap();
                let mut batch = gpu.backend.begin();
                gpu.dn_conv_silu(
                    &mut batch,
                    &qkv_g,
                    &conv_w_g,
                    &conv_st,
                    &qkv_act,
                    cl as u32,
                    conv_dim as u32,
                )
                .unwrap();
                gpu.dn_recurrence(
                    &mut batch,
                    &qkv_act,
                    &a_g,
                    &b_g,
                    &a_log_g,
                    &dt_b_g,
                    &ssm_st,
                    &y_raw,
                    cl as u32,
                    k_heads as u32,
                    v_heads as u32,
                    conv_dim as u32,
                )
                .unwrap();
                gpu.dn_norm_gate(
                    &mut batch,
                    &y_raw,
                    &z_g,
                    &nw_g,
                    &y_out,
                    cl as u32,
                    v_heads as u32,
                    hd as u32,
                    1e-6,
                )
                .unwrap();
                gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
                out_all.extend_from_slice(&gpu.read_f32(&y_out).unwrap());
                off += cl;
            }
            out_all
        };

        let dn_full = run_dn(&[4]);
        let dn_split = run_dn(&[2, 1, 1]);
        let dn_diff = dn_full
            .iter()
            .zip(dn_split.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(dn_diff < 1e-5, "DeltaNet split vs full mismatch: {dn_diff}");

        // 2. Backbone NeoX RoPE + GQA vs split prefill+decode (proves exact KV prefix caching!).
        let nq = 4u32;
        let nkv = 2u32;
        let ghd = 256u32;
        let rdim = 64u32;
        let t_tot = 5usize;
        let q_gate_all: Vec<f32> = (0..t_tot * (nq as usize) * (2 * ghd as usize))
            .map(|_| next_f())
            .collect();
        let k_all: Vec<f32> = (0..t_tot * (nkv as usize) * (ghd as usize))
            .map(|_| next_f())
            .collect();
        let v_all: Vec<f32> = (0..t_tot * (nkv as usize) * (ghd as usize))
            .map(|_| next_f())
            .collect();
        let qn: Vec<f32> = (0..ghd).map(|_| next_f().abs() + 0.5).collect();
        let kn: Vec<f32> = (0..ghd).map(|_| next_f().abs() + 0.5).collect();

        let run_gqa = |chunks: &[usize]| -> Vec<f32> {
            let qn_g = gpu.upload_f32(&qn).unwrap();
            let kn_g = gpu.upload_f32(&kn).unwrap();
            let kc = gpu
                .alloc(Elem::F32, 16 * (nkv as usize) * (ghd as usize))
                .unwrap();
            let vc = gpu
                .alloc(Elem::F32, 16 * (nkv as usize) * (ghd as usize))
                .unwrap();
            let mut out = Vec::new();
            let mut pos = 0usize;
            for &cl in chunks {
                let qg = gpu
                    .upload_f32(
                        &q_gate_all[pos * (nq as usize) * (2 * ghd as usize)
                            ..(pos + cl) * (nq as usize) * (2 * ghd as usize)],
                    )
                    .unwrap();
                let ki = gpu
                    .upload_f32(
                        &k_all[pos * (nkv as usize) * (ghd as usize)
                            ..(pos + cl) * (nkv as usize) * (ghd as usize)],
                    )
                    .unwrap();
                let vi = gpu
                    .upload_f32(
                        &v_all[pos * (nkv as usize) * (ghd as usize)
                            ..(pos + cl) * (nkv as usize) * (ghd as usize)],
                    )
                    .unwrap();
                let q_o = gpu
                    .alloc(Elem::F32, cl * (nq as usize) * (ghd as usize))
                    .unwrap();
                let g_o = gpu
                    .alloc(Elem::F32, cl * (nq as usize) * (ghd as usize))
                    .unwrap();
                let a_o = gpu
                    .alloc(Elem::F32, cl * (nq as usize) * (ghd as usize))
                    .unwrap();
                let mut batch = gpu.backend.begin();
                gpu.bb_qk_rope_kv(
                    &mut batch,
                    &qg,
                    &ki,
                    &vi,
                    &qn_g,
                    &kn_g,
                    &q_o,
                    &g_o,
                    &kc,
                    &vc,
                    pos as u32,
                    cl as u32,
                    nq,
                    nkv,
                    ghd,
                    rdim,
                    1e-6,
                    10_000_000.0,
                )
                .unwrap();
                gpu.gqa_attn_gate(
                    &mut batch, &q_o, &g_o, &kc, &vc, &a_o, pos as u32, cl as u32, nq, nkv, ghd,
                )
                .unwrap();
                gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
                out.extend_from_slice(&gpu.read_f32(&a_o).unwrap());
                pos += cl;
            }
            out
        };

        let gqa_full = run_gqa(&[5]);
        let gqa_split = run_gqa(&[3, 1, 1]);
        let gqa_diff = gqa_full
            .iter()
            .zip(gqa_split.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(gqa_diff < 1e-5, "GQA split vs full mismatch: {gqa_diff}");

        // 3. MoE top-K router softmax + combine exact CPU check.
        let ne = 192usize;
        let tk = 8usize;
        let logits: Vec<f32> = (0..ne).map(|_| next_f() * 3.0).collect();
        let lg_g = gpu.upload_f32(&logits).unwrap();
        let ids_g = gpu.alloc(Elem::U32, tk).unwrap();
        let ws_g = gpu.alloc(Elem::F32, tk).unwrap();
        let mut batch = gpu.backend.begin();
        gpu.moe_topk(
            &mut batch, &lg_g, &ids_g, &ws_g, 1, ne as u32, tk as u32, true,
        )
        .unwrap();
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        let got_ids = gpu.read_u32(&ids_g).unwrap();
        let got_ws = gpu.read_f32(&ws_g).unwrap();

        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
        let s: f32 = exps.iter().sum();
        let mut pairs: Vec<(usize, f32)> =
            exps.iter().enumerate().map(|(i, &e)| (i, e / s)).collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top_sum: f32 = pairs[..tk].iter().map(|p| p.1).sum();
        for k in 0..tk {
            assert_eq!(
                got_ids[k] as usize, pairs[k].0,
                "router top-{k} id mismatch"
            );
            let want_w = pairs[k].1 / top_sum;
            assert!(
                (got_ws[k] - want_w).abs() < 1e-5,
                "router top-{k} weight {} != {want_w}",
                got_ws[k]
            );
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_q8_g64_and_tower_sampler_match_ref() {
        use gpu_rt::{Backend, Elem};
        use half::bf16;
        use ops::{QAffineBits, QAffineGroup, QAffineWeight};

        let backend = Arc::new(gpu_rt::metal().expect("metal device"));
        let gpu = kernels::Drama3Gpu::new(backend).expect("gpu");

        let mut seed = 0xCAFE_BABE_1234_5678u64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };
        let next_f = |s: &mut u64| -> f32 {
            let u = (next_u32(s) >> 8) as f32 / ((1u32 << 24) as f32);
            (u - 0.5) * 0.8
        };

        // 1. Test Q8 G64 matvec (TO=1 and TO=4) and tiled matmul (non-multiple rows/cols)
        // against `ops.linear_q_affine`.
        for &(out_f, in_f, rows) in &[
            (64u32, 128u32, 1u32),
            (256, 192, 1),
            (160, 192, 19),
            (160, 192, 55),
        ] {
            let groups = (in_f / 64) as usize;
            let w_u32: Vec<u32> = (0..(out_f as usize) * (in_f as usize / 4))
                .map(|_| next_u32(&mut seed))
                .collect();
            let s_bf16: Vec<bf16> = (0..(out_f as usize) * groups)
                .map(|_| bf16::from_f32((next_f(&mut seed).abs() + 0.05) * 0.01))
                .collect();
            let b_bf16: Vec<bf16> = (0..(out_f as usize) * groups)
                .map(|_| bf16::from_f32(next_f(&mut seed) * 0.5))
                .collect();
            let x_bf16: Vec<bf16> = (0..(rows as usize) * (in_f as usize))
                .map(|_| bf16::from_f32(next_f(&mut seed)))
                .collect();

            let qw = QAffineWeight {
                weight: gpu.upload_u32(&w_u32).unwrap(),
                scales: gpu.upload_bf16(&s_bf16).unwrap(),
                biases: gpu.upload_bf16(&b_bf16).unwrap(),
                out_features: out_f,
                in_features: in_f,
                bits: QAffineBits::B8,
                group_size: QAffineGroup::G64,
            };
            let x_g = gpu.upload_bf16(&x_bf16).unwrap();
            let y_ref = gpu.alloc(Elem::F32, (rows * out_f) as usize).unwrap();
            let y_fast = gpu.alloc(Elem::F32, (rows * out_f) as usize).unwrap();

            let mut batch = gpu.backend.begin();
            gpu.ops
                .linear_q_affine(&mut batch, &qw, &x_g, rows, &y_ref)
                .unwrap();
            if rows == 1 {
                gpu.q8_g64_matvec(&mut batch, &qw, &x_g, &y_fast).unwrap();
            } else {
                gpu.q8_g64_matmul(&mut batch, &qw, &x_g, rows, &y_fast)
                    .unwrap();
            }
            gpu.backend.wait(gpu.backend.commit(batch)).unwrap();

            let got_ref = gpu.read_f32(&y_ref).unwrap();
            let got_fast = gpu.read_f32(&y_fast).unwrap();
            let max_diff = got_ref
                .iter()
                .zip(got_fast.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 5e-4,
                "q8_g64 ({out_f}x{in_f}, rows={rows}) mismatch: max_diff={max_diff}"
            );
        }

        // 2. Test tower_sample_and_embed (greedy + stochastic + embed copy).
        let vocab = 4096usize;
        let dim = 256usize;
        let mut logits = vec![-2.0f32; vocab];
        logits[1337] = 6.5;
        logits[42] = 6.0;
        logits[999] = 5.5;
        let emb_bf16: Vec<bf16> = (0..vocab * dim)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let logits_g = gpu.upload_f32(&logits).unwrap();
        let emb_g = gpu.upload_bf16(&emb_bf16).unwrap();
        let codes_g = gpu.alloc(Elem::U32, 9).unwrap();
        let e_next_g = gpu.alloc(Elem::BF16, dim).unwrap();

        // Greedy (is_sem = true -> looks up embedding row for code 1337)
        let mut batch = gpu.backend.begin();
        gpu.tower_sample_and_embed(
            &mut batch,
            &logits_g,
            &emb_g,
            &codes_g,
            &e_next_g,
            vocab as u32,
            dim as u32,
            0,
            true,
            0.8,
            30,
            0.8,
            0.5,
            true,
            true,
        )
        .unwrap();
        // Stochastic top_k=3, top_p=0.99 with u=0.01 (picks top logit 1337) and u=0.98 (picks 999 or 42)
        gpu.tower_sample_and_embed(
            &mut batch,
            &logits_g,
            &emb_g,
            &codes_g,
            &e_next_g,
            vocab as u32,
            dim as u32,
            1,
            false,
            0.8,
            3,
            0.99,
            0.01,
            true,
            false,
        )
        .unwrap();
        gpu.tower_sample_and_embed(
            &mut batch,
            &logits_g,
            &emb_g,
            &codes_g,
            &e_next_g,
            vocab as u32,
            dim as u32,
            2,
            false,
            0.8,
            3,
            0.99,
            0.98,
            true,
            false,
        )
        .unwrap();
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();

        let codes = gpu.read_u32(&codes_g).unwrap();
        assert_eq!(codes[0], 1337, "greedy argmax mismatch");
        assert_eq!(codes[1], 1337, "stochastic u=0.01 mismatch");
        assert!(
            codes[2] == 42 || codes[2] == 999,
            "stochastic u=0.98 should pick within top-3, got {}",
            codes[2]
        );
        let e_got = gpu.read_f32(&e_next_g).unwrap();
        for d in 0..dim {
            let want = emb_bf16[1337 * dim + d].to_f32();
            assert_eq!(e_got[d], want, "embed lookup mismatch at dim {d}");
        }

        // Also verify is_sem = false writes zeros to e_next
        let mut batch = gpu.backend.begin();
        gpu.tower_sample_and_embed(
            &mut batch,
            &logits_g,
            &emb_g,
            &codes_g,
            &e_next_g,
            vocab as u32,
            dim as u32,
            3,
            true,
            0.8,
            30,
            0.8,
            0.5,
            false,
            true,
        )
        .unwrap();
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        let e_zero = gpu.read_f32(&e_next_g).unwrap();
        assert!(
            e_zero.iter().all(|&v| v == 0.0),
            "is_sem=false should zero e_next"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn metal_fused_decode_kernels_match_unfused() {
        use gpu_rt::{Backend, Elem};
        use half::bf16;
        use ops::{QAffineBits, QAffineGroup, QAffineWeight};

        let backend = Arc::new(gpu_rt::metal().expect("metal device"));
        let gpu = kernels::Drama3Gpu::new(backend).expect("gpu");

        let mut seed = 0x55AA_33CC_9911_7722u64;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };
        let next_f = |s: &mut u64| -> f32 {
            let u = (next_u32(s) >> 8) as f32 / ((1u32 << 24) as f32);
            (u - 0.5) * 0.6
        };

        // 1. dn_fused_step vs separate dn_conv_silu + dn_recurrence + dn_norm_gate
        let kh = 2u32;
        let vh = 4u32;
        let cd = kh * 128 * 2 + vh * 128; // 1024
        let qkv_raw: Vec<bf16> = (0..cd as usize)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let z_in: Vec<bf16> = (0..(vh * 128) as usize)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let a_in: Vec<bf16> = (0..vh as usize)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let b_in: Vec<bf16> = (0..vh as usize)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let conv_w: Vec<f32> = (0..(cd * 4) as usize).map(|_| next_f(&mut seed)).collect();
        let conv_init: Vec<f32> = (0..(3 * cd) as usize).map(|_| next_f(&mut seed)).collect();
        let ssm_init: Vec<f32> = (0..(vh * 128 * 128) as usize)
            .map(|_| next_f(&mut seed))
            .collect();
        let a_log: Vec<f32> = (0..vh as usize).map(|_| next_f(&mut seed) - 1.0).collect();
        let dt_b: Vec<f32> = (0..vh as usize).map(|_| next_f(&mut seed)).collect();
        let nw: Vec<f32> = (0..128).map(|_| next_f(&mut seed).abs() + 0.5).collect();

        let qkv_g = gpu.upload_bf16(&qkv_raw).unwrap();
        let z_g = gpu.upload_bf16(&z_in).unwrap();
        let a_g = gpu.upload_bf16(&a_in).unwrap();
        let b_g = gpu.upload_bf16(&b_in).unwrap();
        let cw_g = gpu.upload_f32(&conv_w).unwrap();
        let al_g = gpu.upload_f32(&a_log).unwrap();
        let dt_g = gpu.upload_f32(&dt_b).unwrap();
        let nw_g = gpu.upload_f32(&nw).unwrap();

        let conv_ref = gpu.upload_f32(&conv_init).unwrap();
        let ssm_ref = gpu.upload_f32(&ssm_init).unwrap();
        let qkv_act = gpu.alloc(Elem::F32, cd as usize).unwrap();
        let y_raw = gpu.alloc(Elem::F32, (vh * 128) as usize).unwrap();
        let y_ref = gpu.alloc(Elem::BF16, (vh * 128) as usize).unwrap();

        let conv_in_f = gpu.upload_f32(&conv_init).unwrap();
        let conv_out_f = gpu.alloc(Elem::F32, (3 * cd) as usize).unwrap();
        let ssm_f = gpu.upload_f32(&ssm_init).unwrap();
        let y_f = gpu.alloc(Elem::BF16, (vh * 128) as usize).unwrap();

        let mut batch = gpu.backend.begin();
        gpu.dn_conv_silu(&mut batch, &qkv_g, &cw_g, &conv_ref, &qkv_act, 1, cd)
            .unwrap();
        gpu.dn_recurrence(
            &mut batch, &qkv_act, &a_g, &b_g, &al_g, &dt_g, &ssm_ref, &y_raw, 1, kh, vh, cd,
        )
        .unwrap();
        gpu.dn_norm_gate(&mut batch, &y_raw, &z_g, &nw_g, &y_ref, 1, vh, 128, 1e-6)
            .unwrap();
        gpu.dn_fused_step(
            &mut batch,
            &qkv_g,
            &z_g,
            &a_g,
            &b_g,
            &cw_g,
            &conv_in_f,
            &al_g,
            &dt_g,
            &nw_g,
            &conv_out_f,
            &ssm_f,
            &y_f,
            kh,
            vh,
            cd,
            1e-6,
        )
        .unwrap();
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();

        let max_y = gpu
            .read_f32(&y_ref)
            .unwrap()
            .iter()
            .zip(gpu.read_f32(&y_f).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_y < 1e-3, "dn_fused_step y mismatch: {max_y}");
        let max_c = gpu
            .read_f32(&conv_ref)
            .unwrap()
            .iter()
            .zip(gpu.read_f32(&conv_out_f).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_c < 1e-6, "dn_fused_step conv_state mismatch: {max_c}");

        // 2. bb_rope_gqa_decode vs separate bb_qk_rope_kv + gqa_attn_gate (pos = 5 with BF16 KV cache)
        let nq = 4u32;
        let nkv = 2u32;
        let hd = 256u32;
        let pos = 5u32;
        let kc_init: Vec<bf16> = (0..(16 * nkv * hd) as usize)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let vc_init: Vec<bf16> = (0..(16 * nkv * hd) as usize)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let qg_h: Vec<bf16> = (0..(nq * 2 * hd) as usize)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let ki_h: Vec<bf16> = (0..(nkv * hd) as usize)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let vi_h: Vec<bf16> = (0..(nkv * hd) as usize)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let qn_h: Vec<f32> = (0..hd).map(|_| next_f(&mut seed).abs() + 0.5).collect();
        let kn_h: Vec<f32> = (0..hd).map(|_| next_f(&mut seed).abs() + 0.5).collect();

        let kc1 = gpu.upload_bf16(&kc_init).unwrap();
        let vc1 = gpu.upload_bf16(&vc_init).unwrap();
        let kc2 = gpu.upload_bf16(&kc_init).unwrap();
        let vc2 = gpu.upload_bf16(&vc_init).unwrap();
        let qg_g = gpu.upload_bf16(&qg_h).unwrap();
        let ki_g = gpu.upload_bf16(&ki_h).unwrap();
        let vi_g = gpu.upload_bf16(&vi_h).unwrap();
        let qn_g = gpu.upload_f32(&qn_h).unwrap();
        let kn_g = gpu.upload_f32(&kn_h).unwrap();
        let q_tmp = gpu.alloc(Elem::F32, (nq * hd) as usize).unwrap();
        let g_tmp = gpu.alloc(Elem::BF16, (nq * hd) as usize).unwrap();
        let out_ref = gpu.alloc(Elem::BF16, (nq * hd) as usize).unwrap();
        let out_f = gpu.alloc(Elem::BF16, (nq * hd) as usize).unwrap();

        let mut batch = gpu.backend.begin();
        gpu.bb_qk_rope_kv(
            &mut batch,
            &qg_g,
            &ki_g,
            &vi_g,
            &qn_g,
            &kn_g,
            &q_tmp,
            &g_tmp,
            &kc1,
            &vc1,
            pos,
            1,
            nq,
            nkv,
            hd,
            64,
            1e-6,
            10_000_000.0,
        )
        .unwrap();
        gpu.gqa_attn_gate(
            &mut batch, &q_tmp, &g_tmp, &kc1, &vc1, &out_ref, pos, 1, nq, nkv, hd,
        )
        .unwrap();
        gpu.bb_rope_gqa_decode(
            &mut batch,
            &qg_g,
            &ki_g,
            &vi_g,
            &qn_g,
            &kn_g,
            &kc2,
            &vc2,
            &out_f,
            pos,
            nq,
            nkv,
            64,
            1e-6,
            10_000_000.0,
        )
        .unwrap();
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();

        let max_gqa = gpu
            .read_f32(&out_ref)
            .unwrap()
            .iter()
            .zip(gpu.read_f32(&out_f).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_gqa < 1e-3, "bb_rope_gqa_decode mismatch: {max_gqa}");

        // 3. linear_swiglu vs separate linear + linear + swiglu_2in
        let make_lin = |seed: &mut u64| -> kernels::Drama3Linear<_> {
            let of = 256u32;
            let inf = 192u32;
            let grps = (inf / 64) as usize;
            let wu: Vec<u32> = (0..(of * inf / 4) as usize)
                .map(|_| next_u32(seed))
                .collect();
            let sb: Vec<bf16> = (0..(of as usize) * grps)
                .map(|_| bf16::from_f32((next_f(seed).abs() + 0.05) * 0.01))
                .collect();
            let bb: Vec<bf16> = (0..(of as usize) * grps)
                .map(|_| bf16::from_f32(next_f(seed) * 0.5))
                .collect();
            kernels::Drama3Linear::QAffine(QAffineWeight {
                weight: gpu.upload_u32(&wu).unwrap(),
                scales: gpu.upload_bf16(&sb).unwrap(),
                biases: gpu.upload_bf16(&bb).unwrap(),
                out_features: of,
                in_features: inf,
                bits: QAffineBits::B8,
                group_size: QAffineGroup::G64,
            })
        };
        let wg = make_lin(&mut seed);
        let wu = make_lin(&mut seed);
        let xv: Vec<bf16> = (0..192)
            .map(|_| bf16::from_f32(next_f(&mut seed)))
            .collect();
        let x_g = gpu.upload_bf16(&xv).unwrap();
        let g_o = gpu.alloc(Elem::BF16, 256).unwrap();
        let u_o = gpu.alloc(Elem::BF16, 256).unwrap();
        let sw_ref = gpu.alloc(Elem::BF16, 256).unwrap();
        let sw_f = gpu.alloc(Elem::BF16, 256).unwrap();
        let mut batch = gpu.backend.begin();
        gpu.linear(&mut batch, &wg, &x_g, 1, &g_o).unwrap();
        gpu.linear(&mut batch, &wu, &x_g, 1, &u_o).unwrap();
        gpu.swiglu_2in(&mut batch, &g_o, &u_o, &sw_ref, 256)
            .unwrap();
        gpu.linear_swiglu(&mut batch, &wg, &wu, &x_g, 1, 256, &sw_f)
            .unwrap();
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        let max_sw = gpu
            .read_f32(&sw_ref)
            .unwrap()
            .iter()
            .zip(gpu.read_f32(&sw_f).unwrap().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_sw < 2e-2, "linear_swiglu mismatch: {max_sw}");
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "microbenchmark on Apple Silicon GPU"]
    fn microbench_drama3_kernels() {
        use gpu_rt::{Backend, Elem};
        use ops::{QAffineBits, QAffineGroup, QAffineWeight};
        use std::time::Instant;

        let backend = Arc::new(gpu_rt::metal().expect("metal device"));
        let gpu = kernels::Drama3Gpu::new(backend).expect("gpu");

        // Fill with non-zero random bytes so Apple Silicon zero-page / DCC compression cannot skew bandwidth!
        let make_q8 = |out_f: u32, in_f: u32| -> QAffineWeight<_> {
            let groups = (in_f / 64) as usize;
            let n_u32 = (out_f as usize) * (in_f as usize / 4);
            let mut w_host = vec![0u32; n_u32];
            let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(out_f);
            for v in &mut w_host {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = (s >> 32) as u32;
            }
            let w = gpu.upload_u32(&w_host).unwrap();
            let s_v = gpu
                .upload_bf16(&vec![half::bf16::from_f32(0.01); (out_f as usize) * groups])
                .unwrap();
            let b_v = gpu
                .upload_bf16(&vec![half::bf16::from_f32(-0.5); (out_f as usize) * groups])
                .unwrap();
            QAffineWeight {
                weight: w,
                scales: s_v,
                biases: b_v,
                out_features: out_f,
                in_features: in_f,
                bits: QAffineBits::B8,
                group_size: QAffineGroup::G64,
            }
        };

        // Allocate multiple distinct weights (~160 MB total) to bust L2/SLC cache!
        let n_mats = 16usize;
        let mats_6144x2048: Vec<_> = (0..n_mats).map(|_| make_q8(6144, 2048)).collect();
        let x1 = gpu.alloc(Elem::BF16, 2048).unwrap();
        let y1 = gpu.alloc(Elem::BF16, 6144).unwrap();
        let x24 = gpu.alloc(Elem::BF16, 24 * 2048).unwrap();
        let y24 = gpu.alloc(Elem::BF16, 24 * 6144).unwrap();

        // Warmup (run enough iterations to lock GPU boost clock + compile pipelines!)
        for _ in 0..8 {
            let mut batch = gpu.backend.begin();
            for m in &mats_6144x2048 {
                gpu.q8_g64_matvec(&mut batch, m, &x1, &y1).unwrap();
            }
            gpu.ops
                .linear_q_affine(&mut batch, &mats_6144x2048[0], &x1, 1, &y1)
                .unwrap();
            gpu.q8_g64_matmul(&mut batch, &mats_6144x2048[0], &x24, 24, &y24)
                .unwrap();
            gpu.ops
                .linear_q_affine(&mut batch, &mats_6144x2048[0], &x24, 24, &y24)
                .unwrap();
            gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        }

        // Also test every Drama 3 Tower / Backbone shape (`2048x4096`, `2048x6144`, `9216x2048`, `4096x2048`)!
        for &(of, inf) in &[
            (2048u32, 4096u32),
            (2048, 6144),
            (9216, 2048),
            (4096, 2048),
            (8192, 2048),
        ] {
            let ms: Vec<_> = (0..12).map(|_| make_q8(of, inf)).collect();
            let xv = gpu.alloc(Elem::BF16, inf as usize).unwrap();
            let yv = gpu.alloc(Elem::BF16, of as usize).unwrap();
            let b_op = (of as usize * inf as usize + of as usize * (inf as usize / 64) * 4) as f64;
            let t0 = Instant::now();
            let mut batch = gpu.backend.begin();
            for _ in 0..4 {
                for m in &ms {
                    gpu.q8_g64_matvec(&mut batch, m, &xv, &yv).unwrap();
                }
            }
            let st = gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
            let wall = t0.elapsed().as_secs_f64();
            eprintln!(
                "[bench] q8_g64_matvec {:4}x{:4}: gpu={:.3}ms ({:.1} GB/s) wall={:.3}ms",
                of,
                inf,
                st.gpu_seconds * 1e3 / 48.0,
                (b_op * 48.0) / st.gpu_seconds / 1e9,
                wall * 1e3 / 48.0,
            );
        }

        let bytes_per_mat = (6144 * 2048 + 6144 * 32 * 4) as f64;
        let reps = 4usize;

        // 0. Pure DRAM streaming bandwidth ceiling (256 MB non-zero copy)
        {
            let n = 32 * 1024 * 1024usize; // 128 MB src + 128 MB dst = 256 MB RW
            let mut h = vec![0u32; n];
            let mut s = 0x1234_5678u64;
            for v in &mut h {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = (s >> 32) as u32;
            }
            let src = gpu.upload_u32(&h).unwrap();
            let dst = gpu.alloc(Elem::U32, n).unwrap();
            let mut b = gpu.backend.begin();
            gpu.copy_view(&mut b, &src, &dst).unwrap();
            gpu.backend.wait(gpu.backend.commit(b)).unwrap();
            let mut b = gpu.backend.begin();
            for _ in 0..8 {
                gpu.copy_view(&mut b, &src, &dst).unwrap();
            }
            let st = gpu.backend.wait(gpu.backend.commit(b)).unwrap();
            let rw_gb = (8.0 * 2.0 * (n as f64) * 4.0) / st.gpu_seconds / 1e9;
            eprintln!(
                "[bench] PURE DRAM COPY 128MB R+W: gpu={:.3}ms/op ({:.1} GB/s)",
                st.gpu_seconds * 1e3 / 8.0,
                rw_gb
            );
        }

        // 1. q8_g64_matvec (rows=1) — measure gpu_seconds directly!
        let t0 = Instant::now();
        let mut batch = gpu.backend.begin();
        for _ in 0..reps {
            for m in &mats_6144x2048 {
                gpu.q8_g64_matvec(&mut batch, m, &x1, &y1).unwrap();
            }
        }
        let st_mv = gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        let dt_mv = t0.elapsed().as_secs_f64();
        eprintln!(
            "[bench] q8_g64_matvec 6144x2048 (rows=1): gpu={:.3}ms ({:.1} GB/s) wall={:.3}ms ({:.1} GB/s)",
            st_mv.gpu_seconds * 1e3 / (n_mats * reps) as f64,
            (bytes_per_mat * (n_mats * reps) as f64) / st_mv.gpu_seconds / 1e9,
            dt_mv * 1e3 / (n_mats * reps) as f64,
            (bytes_per_mat * (n_mats * reps) as f64) / dt_mv / 1e9,
        );

        // 2. ops.linear_q_affine (rows=1)
        let t0 = Instant::now();
        let mut batch = gpu.backend.begin();
        for _ in 0..reps {
            for m in &mats_6144x2048 {
                gpu.ops.linear_q_affine(&mut batch, m, &x1, 1, &y1).unwrap();
            }
        }
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        let dt_ref1 = t0.elapsed().as_secs_f64();
        let bw_ref1 = (bytes_per_mat * (n_mats * reps) as f64) / dt_ref1 / 1e9;
        eprintln!(
            "[bench] ops.linear_q_affine 6144x2048 (rows=1): {:.3} ms/op ({:.1} GB/s)",
            dt_ref1 * 1e3 / (n_mats * reps) as f64,
            bw_ref1
        );

        // 3. q8_g64_matmul (rows=24)
        let t0 = Instant::now();
        let mut batch = gpu.backend.begin();
        for _ in 0..reps {
            for m in &mats_6144x2048 {
                gpu.q8_g64_matmul(&mut batch, m, &x24, 24, &y24).unwrap();
            }
        }
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        let dt_mm = t0.elapsed().as_secs_f64();
        eprintln!(
            "[bench] q8_g64_matmul 6144x2048 (rows=24): {:.3} ms/op ({:.1} GB/s eq)",
            dt_mm * 1e3 / (n_mats * reps) as f64,
            (bytes_per_mat * (n_mats * reps) as f64) / dt_mm / 1e9
        );

        // 4. ops.linear_q_affine (rows=24)
        let t0 = Instant::now();
        let mut batch = gpu.backend.begin();
        for _ in 0..reps {
            for m in &mats_6144x2048 {
                gpu.ops
                    .linear_q_affine(&mut batch, m, &x24, 24, &y24)
                    .unwrap();
            }
        }
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        let dt_ref24 = t0.elapsed().as_secs_f64();
        eprintln!(
            "[bench] ops.linear_q_affine 6144x2048 (rows=24): {:.3} ms/op",
            dt_ref24 * 1e3 / (n_mats * reps) as f64
        );

        // 5. tower_sample_and_embed (9 calls, stochastic top_k=30 top_p=0.8)
        let logits_g = gpu.upload_f32(&vec![-1.0f32; 4096]).unwrap();
        let emb_g = gpu.alloc(Elem::BF16, 4096 * 2048).unwrap();
        let codes_g = gpu.alloc(Elem::U32, 9).unwrap();
        let e_next_g = gpu.alloc(Elem::BF16, 2048).unwrap();
        // Warmup all remaining kernels so timings exclude one-time Metal JIT compilation!
        let q_f32 = gpu.alloc(Elem::F32, 16 * 256).unwrap();
        let gate_bf = gpu.alloc(Elem::BF16, 16 * 256).unwrap();
        let kc = gpu.alloc(Elem::BF16, 512 * 2 * 256).unwrap();
        let vc = gpu.alloc(Elem::BF16, 512 * 2 * 256).unwrap();
        let gqa_out = gpu.alloc(Elem::BF16, 16 * 256).unwrap();
        let qkv_act = gpu.alloc(Elem::F32, 8192).unwrap();
        let a_in = gpu.alloc(Elem::BF16, 32).unwrap();
        let b_in = gpu.alloc(Elem::BF16, 32).unwrap();
        let a_log = gpu.alloc(Elem::F32, 32).unwrap();
        let dt_b = gpu.alloc(Elem::F32, 32).unwrap();
        let ssm_states: Vec<_> = (0..30)
            .map(|_| gpu.alloc(Elem::F32, 32 * 128 * 128).unwrap())
            .collect();
        let y_dn = gpu.alloc(Elem::F32, 32 * 128).unwrap();
        let v_a = gpu.alloc(Elem::BF16, 2048).unwrap();
        let v_b = gpu.alloc(Elem::BF16, 2048).unwrap();
        let w_n = gpu.upload_f32(&vec![1.0f32; 2048]).unwrap();
        {
            let mut batch = gpu.backend.begin();
            gpu.tower_sample_and_embed(
                &mut batch, &logits_g, &emb_g, &codes_g, &e_next_g, 4096, 2048, 0, false, 0.8, 30,
                0.8, 0.5, true, true,
            )
            .unwrap();
            gpu.gqa_attn_gate(
                &mut batch, &q_f32, &gate_bf, &kc, &vc, &gqa_out, 255, 1, 16, 2, 256,
            )
            .unwrap();
            gpu.dn_recurrence(
                &mut batch,
                &qkv_act,
                &a_in,
                &b_in,
                &a_log,
                &dt_b,
                &ssm_states[0],
                &y_dn,
                1,
                16,
                32,
                8192,
            )
            .unwrap();
            gpu.rms_norm(&mut batch, &v_a, &w_n, 1, 2048, 1e-6, &v_b)
                .unwrap();
            let lin0 = kernels::Drama3Linear::QAffine(mats_6144x2048[0].clone());
            let lin1 = kernels::Drama3Linear::QAffine(mats_6144x2048[1].clone());
            gpu.linear_swiglu(&mut batch, &lin0, &lin1, &x1, 1, 6144, &y1)
                .unwrap();
            gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        }

        // 5b. Fused q8_g64_matvec_swiglu (2 * 6144 x 2048)
        let lin_pairs: Vec<_> = (0..n_mats / 2)
            .map(|i| {
                (
                    kernels::Drama3Linear::QAffine(mats_6144x2048[2 * i].clone()),
                    kernels::Drama3Linear::QAffine(mats_6144x2048[2 * i + 1].clone()),
                )
            })
            .collect();
        let t0 = Instant::now();
        let mut batch = gpu.backend.begin();
        for _ in 0..reps {
            for (g, u) in &lin_pairs {
                gpu.linear_swiglu(&mut batch, g, u, &x1, 1, 6144, &y1)
                    .unwrap();
            }
        }
        let st_sw = gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        let dt_sw = t0.elapsed().as_secs_f64();
        eprintln!(
            "[bench] q8_g64_matvec_swiglu 2x(6144x2048): gpu={:.3}ms/pair ({:.1} GB/s) wall={:.3}ms/pair ({:.1} GB/s)",
            st_sw.gpu_seconds * 1e3 / (lin_pairs.len() * reps) as f64,
            (bytes_per_mat * (n_mats * reps) as f64) / st_sw.gpu_seconds / 1e9,
            dt_sw * 1e3 / (lin_pairs.len() * reps) as f64,
            (bytes_per_mat * (n_mats * reps) as f64) / dt_sw / 1e9,
        );

        let t0 = Instant::now();
        let mut batch = gpu.backend.begin();
        for i in 0..90u32 {
            gpu.tower_sample_and_embed(
                &mut batch,
                &logits_g,
                &emb_g,
                &codes_g,
                &e_next_g,
                4096,
                2048,
                i % 9,
                false,
                0.8,
                30,
                0.8,
                0.5,
                true,
                true,
            )
            .unwrap();
        }
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        eprintln!(
            "[bench] tower_sample_and_embed x9: {:.3} ms",
            t0.elapsed().as_secs_f64() * 1e3 / 10.0
        );

        // 6. gqa_attn_gate (13 blocks, kv_len=256, BF16 KV)
        let t0 = Instant::now();
        let mut batch = gpu.backend.begin();
        for _ in 0..130 {
            gpu.gqa_attn_gate(
                &mut batch, &q_f32, &gate_bf, &kc, &vc, &gqa_out, 255, 1, 16, 2, 256,
            )
            .unwrap();
        }
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        eprintln!(
            "[bench] gqa_attn_gate x13 (kv=256): {:.3} ms",
            t0.elapsed().as_secs_f64() * 1e3 / 10.0
        );

        // 7. dn_recurrence (30 layers, rows=1)
        let t0 = Instant::now();
        let mut batch = gpu.backend.begin();
        for _ in 0..5 {
            for st in &ssm_states {
                gpu.dn_recurrence(
                    &mut batch, &qkv_act, &a_in, &b_in, &a_log, &dt_b, st, &y_dn, 1, 16, 32, 8192,
                )
                .unwrap();
            }
        }
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        eprintln!(
            "[bench] dn_recurrence x30 (rows=1): {:.3} ms",
            t0.elapsed().as_secs_f64() * 1e3 / 5.0
        );

        // 8. Small elementwise / norm overhead x200 (measures barrier + dispatch latency)
        let t0 = Instant::now();
        let mut batch = gpu.backend.begin();
        for _ in 0..10 {
            for _ in 0..100 {
                gpu.rms_norm(&mut batch, &v_a, &w_n, 1, 2048, 1e-6, &v_b)
                    .unwrap();
                gpu.rms_norm(&mut batch, &v_b, &w_n, 1, 2048, 1e-6, &v_a)
                    .unwrap();
            }
        }
        gpu.backend.wait(gpu.backend.commit(batch)).unwrap();
        eprintln!(
            "[bench] 200 dependent rms_norm dispatches: {:.3} ms ({:.1} us/dispatch)",
            t0.elapsed().as_secs_f64() * 1e3 / 10.0,
            t0.elapsed().as_secs_f64() * 1e6 / 2000.0
        );
    }

    #[test]
    fn admit_local_packs_header_only_if_present() {
        // Header-only validation (zero model weights loaded into RAM/GPU!).
        let exl3_dir = Path::new("/Users/inference/hive-exl3-data/packs/drama3-exl3-k192-2.5bpw");
        if exl3_dir.is_dir() {
            assert!(is_drama3_pack(exl3_dir));
            let adm = admit_drama3_dir(exl3_dir).expect("admit EXL3 k192 pack");
            assert_eq!(adm.expert_format, Drama3ExpertFormat::Exl3);
            assert_eq!(adm.config.text_config.num_experts, 192);
            assert!(adm.is_compact_tier(), "EXL3 k192 bill = {:?}", adm.bill);
            let live_gb = adm.bill.live_gpu_bytes() as f64 / 1e9;
            assert!(
                live_gb > 9.0 && live_gb < 13.0,
                "unexpected EXL3 live GPU bill: {live_gb:.2} GB"
            );
        }

        let hf_root = Path::new(
            "/Users/inference/.cache/huggingface/hub/models--mlx-community--fish-audio-drama-3-3bit/snapshots",
        );
        if let Ok(entries) = std::fs::read_dir(hf_root)
            && let Some(snap) = entries.flatten().next()
        {
            let p = snap.path();
            if p.is_dir() {
                assert!(is_drama3_pack(&p));
                let adm = admit_drama3_dir(&p).expect("admit MLX 3-bit pack");
                assert_eq!(adm.config.text_config.num_experts, 256);
                assert!(matches!(
                    adm.expert_format,
                    Drama3ExpertFormat::MlxQAffine(_)
                ));
                let live_gb = adm.bill.live_gpu_bytes() as f64 / 1e9;
                assert!(
                    live_gb > 16.0 && live_gb < 22.0,
                    "unexpected MLX 3-bit live GPU bill: {live_gb:.2} GB"
                );
            }
        }
    }
}
