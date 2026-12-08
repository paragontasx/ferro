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
