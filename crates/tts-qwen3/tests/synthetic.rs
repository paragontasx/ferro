//! Unconditional synthetic tests for `tts-qwen3` (run in `./check.sh`, zero model files needed).

use std::collections::BTreeMap;
use std::sync::Arc;

use gpu_rt::metal::metal;
use gpu_rt::{Backend, Elem};
use tts_qwen3::admit::{
    EXPECTED_DECODER_TENSOR_COUNT, EXPECTED_MAIN_TENSOR_COUNT, EXPECTED_QUANTIZED_LINEAR_COUNT,
    expected_decoder_tensors, expected_main_tensors,
};
use tts_qwen3::bill::{PAGE_BYTES, Qwen3TtsBill, VocoderPrecision, round_page};
use tts_qwen3::config::{
    CodePredictorConfig, FADE_IN_SAMPLES, QuantizationConfig, Qwen3TtsConfig, SAMPLE_RATE,
    SAMPLES_PER_FRAME, SpeechTokenizerConfig, TalkerConfig, VocoderDecoderConfig,
};
use tts_qwen3::engine::{Qwen3SynthParams, apply_linear_fade_in};
use tts_qwen3::kernels::{
    Qwen3Gpu, causal_transpose_conv1d_cpu, repack_conv_transpose1d_poly, repack_conv1d_koc,
    snake_beta_cpu,
};
use tts_qwen3::prompt::{persona_to_instruct, resolve_effective_instruct};
use tts_qwen3::talker::{SamplingConfig, SplitMix64, sample_talker_token};

fn sample_config(size: &str) -> Qwen3TtsConfig {
    let spk_id = BTreeMap::from([
        ("aiden".into(), 2861),
        ("dylan".into(), 2878),
        ("eric".into(), 2875),
        ("ono_anna".into(), 2873),
        ("ryan".into(), 3061),
        ("serena".into(), 3066),
        ("sohee".into(), 2864),
        ("uncle_fu".into(), 3010),
        ("vivian".into(), 3065),
    ]);
    let codec_language_id = BTreeMap::from([
        ("chinese".into(), 2055),
        ("english".into(), 2050),
        ("french".into(), 2061),
        ("german".into(), 2053),
        ("italian".into(), 2070),
        ("japanese".into(), 2058),
        ("korean".into(), 2064),
        ("portuguese".into(), 2071),
        ("russian".into(), 2069),
        ("spanish".into(), 2054),
    ]);
    Qwen3TtsConfig {
        model_type: "qwen3_tts".into(),
        architectures: vec!["Qwen3TTSForConditionalGeneration".into()],
        tts_model_size: size.into(),
        tts_model_type: "custom_voice".into(),
        tokenizer_type: "qwen3_tts_tokenizer_12hz".into(),
        im_start_token_id: 151644,
        im_end_token_id: 151645,
        assistant_token_id: 77091,
        tts_pad_token_id: 151671,
        tts_bos_token_id: 151672,
        tts_eos_token_id: 151673,
        quantization: Some(QuantizationConfig {
            group_size: 64,
            bits: 8,
            mode: "affine".into(),
        }),
        quantization_config: None,
        talker_config: TalkerConfig {
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            attention_bias: false,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: None,
            max_position_embeddings: 32768,
            vocab_size: 3072,
            text_hidden_size: 2048,
            text_vocab_size: 151936,
            num_code_groups: 16,
            codec_bos_id: 2149,
            codec_eos_token_id: 2150,
            codec_pad_id: 2148,
            codec_think_id: 2154,
            codec_nothink_id: 2155,
            codec_think_bos_id: 2156,
            codec_think_eos_id: 2157,
            spk_id,
            codec_language_id,
            code_predictor_config: CodePredictorConfig {
                hidden_size: 1024,
                intermediate_size: 3072,
                num_hidden_layers: 5,
                num_attention_heads: 16,
                num_key_value_heads: 8,
                head_dim: 128,
                attention_bias: false,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                vocab_size: 2048,
                num_code_groups: 16,
            },
        },
        speaker_encoder_config: None,
    }
}

#[test]
fn qwen3_1b7_base_expected_tensors_include_mtp_projection() {
    let mut cfg = sample_config("1b7");
    cfg.tts_model_type = "base".into();
    cfg.talker_config.hidden_size = 2048;
    cfg.talker_config.intermediate_size = 6144;
    cfg.talker_config.spk_id.clear();
    cfg.validate().expect("1b7 base config valid");
    assert!(cfg.is_base());
    assert!(cfg.is_1b7());
    assert!(cfg.needs_mtp_projection());

    let expected = expected_main_tensors(&cfg);
    assert!(expected.contains_key("talker.code_predictor.small_to_mtp_projection.weight"));
    assert!(expected.contains_key("talker.code_predictor.small_to_mtp_projection.bias"));
    assert_eq!(
        expected["talker.code_predictor.model.codec_embedding.0.weight"].shape,
        vec![2048, 2048]
    );
}

fn sample_speech_tokenizer_config() -> SpeechTokenizerConfig {
    SpeechTokenizerConfig {
        model_type: "qwen3_tts_tokenizer_12hz".into(),
        output_sample_rate: SAMPLE_RATE,
        decode_upsample_rate: SAMPLES_PER_FRAME,
        decoder_config: VocoderDecoderConfig {
            latent_dim: 1024,
            codebook_dim: 512,
            codebook_size: 2048,
            decoder_dim: 1536,
            hidden_size: 512,
            intermediate_size: 1024,
            head_dim: 64,
            num_attention_heads: 16,
            num_key_value_heads: 16,
            num_hidden_layers: 8,
            num_quantizers: 16,
            num_semantic_quantizers: 1,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            sliding_window: 72,
            layer_scale_initial_scale: 0.01,
            upsample_rates: vec![8, 5, 4, 3],
            upsampling_ratios: vec![2, 2],
            vector_quantization_hidden_dimension: 512,
        },
    }
}

#[test]
fn config_validation_and_expected_inventory() {
    let cfg = sample_config("0b6");
    cfg.validate().expect("valid 0b6 config");
    let st_cfg = sample_speech_tokenizer_config();
    st_cfg.validate().expect("valid speech tokenizer config");

    let main = expected_main_tensors(&cfg);
    assert_eq!(main.len(), EXPECTED_MAIN_TENSOR_COUNT);
    let q_count = main.keys().filter(|k| k.ends_with(".scales")).count();
    assert_eq!(q_count, EXPECTED_QUANTIZED_LINEAR_COUNT);

    let dec = expected_decoder_tensors(&st_cfg);
    assert_eq!(dec.len(), EXPECTED_DECODER_TENSOR_COUNT);

    // Reject wrong quantization
    let mut bad = cfg.clone();
    bad.quantization.as_mut().unwrap().bits = 4;
    assert!(bad.validate().is_err());

    // Reject wrong model_type
    let mut bad_type = cfg.clone();
    bad_type.model_type = "qwen2".into();
    assert!(bad_type.validate().is_err());
}

#[test]
fn speaker_language_persona_and_0b6_instruct_rule() {
    let cfg_0b6 = sample_config("0b6");
    let cfg_1b7 = sample_config("1b7");

    // All 9 CustomVoice speakers
    for (name, expected_id) in [
        ("serena", 3066),
        ("SERENA", 3066),
        ("vivian", 3065),
        ("ryan", 3061),
        ("aiden", 2861),
        ("eric", 2875),
        ("dylan", 2878),
        ("uncle_fu", 3010),
        ("ono_anna", 2873),
        ("sohee", 2864),
    ] {
        assert_eq!(
            cfg_0b6.talker_config.resolve_speaker(name).unwrap(),
            expected_id
        );
    }
    assert!(cfg_0b6.talker_config.resolve_speaker("unknown").is_err());

    // Languages + auto
    assert_eq!(
        cfg_0b6.talker_config.resolve_language("English").unwrap(),
        Some(2050)
    );
    assert_eq!(
        cfg_0b6.talker_config.resolve_language("auto").unwrap(),
        None
    );
    assert!(cfg_0b6.talker_config.resolve_language("klingon").is_err());

    // Persona mappings
    assert_eq!(
        persona_to_instruct("warm"),
        Some("Warm, friendly, natural conversational tone.")
    );
    assert_eq!(
        persona_to_instruct("clear"),
        Some("Clear, steady, articulate tone.")
    );
    assert_eq!(
        persona_to_instruct("neutral"),
        Some("Calm, concise, natural conversational tone.")
    );
    assert_eq!(
        persona_to_instruct("urgent"),
        Some("Brisk, clear, attentive tone.")
    );
    assert_eq!(
        persona_to_instruct("calm"),
        Some("Soft, unhurried, reassuring tone.")
    );

    // 0b6 drops instruct to None; 1b7 preserves persona / explicit instruct
    assert_eq!(
        resolve_effective_instruct(&cfg_0b6, Some("warm"), None),
        None
    );
    assert_eq!(
        resolve_effective_instruct(&cfg_0b6, None, Some("Speak happily.")),
        None
    );
    assert_eq!(
        resolve_effective_instruct(&cfg_1b7, Some("warm"), None).as_deref(),
        Some("Warm, friendly, natural conversational tone.")
    );
    assert_eq!(
        resolve_effective_instruct(&cfg_1b7, Some("warm"), Some("Custom tone.")).as_deref(),
        Some("Custom tone.")
    );
}

#[test]
fn memory_bill_page_rounded_and_in_budget() {
    let cfg = sample_config("0b6");
    let text_mmap = 151_936u64 * 2048 * 2; // 593.5 MiB
    let talker_gpu = 636_000_000u64;
    let voc_heavy_elems = 108_000_000u64;
    let voc_f32_elems = 200_000u64;

    let bill_f32 = Qwen3TtsBill::estimate(
        &cfg,
        talker_gpu,
        voc_heavy_elems,
        voc_f32_elems,
        text_mmap,
        VocoderPrecision::F32,
    );
    assert_eq!(bill_f32.total_metal_bytes % PAGE_BYTES, 0);
    assert_eq!(bill_f32.text_embedding_mmap_bytes, text_mmap);
    assert!(
        (1.0..=1.45).contains(&bill_f32.total_metal_gib()),
        "F32 Metal bill {:.3} GiB out of expected range",
        bill_f32.total_metal_gib()
    );

    let bill_bf16 = Qwen3TtsBill::estimate(
        &cfg,
        talker_gpu,
        voc_heavy_elems,
        voc_f32_elems,
        text_mmap,
        VocoderPrecision::Bf16,
    );
    assert!(bill_bf16.total_metal_bytes < bill_f32.total_metal_bytes);
    assert_eq!(round_page(1), PAGE_BYTES);
    assert_eq!(round_page(0), 0);
}

#[test]
fn fade_in_chunk_frames_and_talker_sampling() {
    let params = Qwen3SynthParams::new("Hello.");
    assert_eq!(params.chunk_frames(), 5);

    let mut pcm = vec![1.0f32; 300];
    apply_linear_fade_in(&mut pcm, FADE_IN_SAMPLES);
    assert_eq!(pcm[0], 0.0);
    assert!((pcm[60] - 0.5).abs() < 1e-6);
    assert!((pcm[119] - 119.0 / 120.0).abs() < 1e-6);
    assert_eq!(pcm[120], 1.0);
    assert_eq!(pcm[299], 1.0);

    // Suppression mask: [2048, 3072) suppressed EXCEPT eos=2150
    let mut logits = vec![-10.0f32; 3072];
    logits[2048] = 100.0; // must be suppressed!
    logits[2149] = 99.0; // must be suppressed!
    logits[3066] = 98.0; // must be suppressed!
    logits[500] = 5.0; // valid audio token
    let mut rng = SplitMix64::new(1);
    let greedy = SamplingConfig::greedy();
    assert_eq!(
        sample_talker_token(&logits, 2150, &[], &greedy, &mut rng),
        500
    );

    // EOS (2150) is NOT suppressed
    logits[2150] = 10.0;
    assert_eq!(
        sample_talker_token(&logits, 2150, &[], &greedy, &mut rng),
        2150
    );

    // Repetition penalty reduces repeated positive logit
    logits[2150] = -10.0;
    logits[500] = 10.0;
    logits[501] = 9.7;
    assert_eq!(
        sample_talker_token(&logits, 2150, &[500], &greedy, &mut rng),
        501
    );
}

#[test]
fn snake_beta_metal_vs_cpu_parity() {
    let backend = Arc::new(metal().expect("Metal backend"));
    let gpu = Qwen3Gpu::new(backend).expect("Qwen3Gpu");

    let channels = 48;
    let t_len = 513;
    let mut rng = SplitMix64::new(1234);
    let x: Vec<f32> = (0..channels * t_len)
        .map(|_| rng.next_f32() * 6.0 - 3.0)
        .collect();
    let alpha: Vec<f32> = (0..channels).map(|_| rng.next_f32() * 2.0 - 1.0).collect();
    let beta: Vec<f32> = (0..channels).map(|_| rng.next_f32() * 2.0 - 1.0).collect();

    let expected = snake_beta_cpu(&x, &alpha, &beta, channels, t_len);

    let x_v = gpu.upload_scratch_f32(&x).unwrap();
    let a_v = gpu.upload_scratch_f32(&alpha).unwrap();
    let b_v = gpu.upload_scratch_f32(&beta).unwrap();
    let out_v = gpu
        .alloc_scratch(Elem::F32, (channels * t_len) as u64)
        .unwrap();

    let mut batch = gpu.backend.begin();
    gpu.snake_beta(&mut batch, &x_v, &a_v, &b_v, channels, t_len, &out_v)
        .unwrap();
    let ticket = gpu.backend.commit(batch);
    gpu.backend.wait(ticket).unwrap();

    let got = gpu.read_f32(&out_v).unwrap();
    let max_diff = got
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff < 1e-5,
        "SnakeBeta Metal vs CPU max_diff={max_diff:.3e}"
    );
}

#[test]
fn causal_transpose_conv1d_metal_vs_cpu_parity() {
    let backend = Arc::new(metal().expect("Metal backend"));
    let gpu = Qwen3Gpu::new(backend).expect("Qwen3Gpu");
    let mut rng = SplitMix64::new(5678);

    // Test both upsample (k=2, s=2, max_taps=1) and BigVGAN decoder stages (k=2r, s=r, max_taps=2)
    for (c_in, c_out, t_in, k, stride) in [
        (64usize, 64usize, 17usize, 2usize, 2usize),
        (96, 48, 25, 16, 8),
        (48, 32, 33, 10, 5),
        (32, 32, 70, 6, 3),
    ] {
        let max_taps = k / stride;
        let x: Vec<f32> = (0..c_in * t_in)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let w_iok: Vec<f32> = (0..c_in * c_out * k)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.1)
            .collect();
        let bias: Vec<f32> = (0..c_out).map(|_| rng.next_f32() * 0.5 - 0.25).collect();

        let expected =
            causal_transpose_conv1d_cpu(&x, &w_iok, Some(&bias), c_in, c_out, t_in, k, stride);
        let w_poly = repack_conv_transpose1d_poly(&w_iok, c_in, c_out, k, stride);

        let x_v = gpu.upload_scratch_f32(&x).unwrap();
        let w_v = gpu.upload_scratch_f32(&w_poly).unwrap();
        let b_v = gpu.upload_scratch_f32(&bias).unwrap();
        let out_v = gpu
            .alloc_scratch(Elem::F32, (c_out * t_in * stride) as u64)
            .unwrap();

        let mut batch = gpu.backend.begin();
        gpu.conv_transpose1d_poly(
            &mut batch,
            &x_v,
            &w_v,
            Some(&b_v),
            c_in,
            c_out,
            t_in,
            stride,
            max_taps,
            &out_v,
        )
        .unwrap();
        let ticket = gpu.backend.commit(batch);
        gpu.backend.wait(ticket).unwrap();

        let got = gpu.read_f32(&out_v).unwrap();
        let max_diff = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "CausalTransposeConv1d (c_in={c_in}, c_out={c_out}, t_in={t_in}, k={k}, s={stride}) max_diff={max_diff:.3e}"
        );
    }
}

#[test]
fn causal_conv1d_metal_vs_cpu_parity() {
    let backend = Arc::new(metal().expect("Metal backend"));
    let gpu = Qwen3Gpu::new(backend).expect("Qwen3Gpu");
    let mut rng = SplitMix64::new(9012);

    for (c_in, c_out, t_len, k, dil, with_res) in [
        (64usize, 64usize, 75usize, 7usize, 1usize, false),
        (64, 64, 140, 7, 3, false),
        (64, 64, 140, 7, 9, false),
        (64, 64, 140, 1, 1, true),
    ] {
        let pad_left = (k - 1) * dil;
        let x: Vec<f32> = (0..c_in * t_len)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();
        let w_ock: Vec<f32> = (0..c_out * c_in * k)
            .map(|_| (rng.next_f32() * 2.0 - 1.0) * 0.05)
            .collect();
        let bias: Vec<f32> = (0..c_out).map(|_| rng.next_f32() * 0.2 - 0.1).collect();
        let res: Vec<f32> = (0..c_out * t_len)
            .map(|_| rng.next_f32() * 2.0 - 1.0)
            .collect();

        // CPU reference causal conv1d
        let mut expected = vec![0.0f32; c_out * t_len];
        for co in 0..c_out {
            for to in 0..t_len {
                let mut acc = bias[co];
                if with_res {
                    acc += res[co * t_len + to];
                }
                for ci in 0..c_in {
                    for kt in 0..k {
                        let src = to as isize + (kt * dil) as isize - pad_left as isize;
                        if src >= 0 && (src as usize) < t_len {
                            acc += x[ci * t_len + src as usize] * w_ock[(co * c_in + ci) * k + kt];
                        }
                    }
                }
                expected[co * t_len + to] = acc;
            }
        }

        let w_koc = repack_conv1d_koc(&w_ock, c_out, c_in, k);
        let x_v = gpu.upload_scratch_f32(&x).unwrap();
        let w_v = gpu.upload_scratch_f32(&w_koc).unwrap();
        let b_v = gpu.upload_scratch_f32(&bias).unwrap();
        let r_v = gpu.upload_scratch_f32(&res).unwrap();
        let out_v = gpu
            .alloc_scratch(Elem::F32, (c_out * t_len) as u64)
            .unwrap();

        let mut batch = gpu.backend.begin();
        gpu.conv1d_koc(
            &mut batch,
            &x_v,
            &w_v,
            Some(&b_v),
            if with_res { Some(&r_v) } else { None },
            c_in,
            c_out,
            t_len,
            t_len,
            k,
            1,
            dil,
            pad_left,
            &out_v,
        )
        .unwrap();
        let ticket = gpu.backend.commit(batch);
        gpu.backend.wait(ticket).unwrap();

        let got = gpu.read_f32(&out_v).unwrap();
        let max_diff = got
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "CausalConv1d (k={k}, dil={dil}, res={with_res}) max_diff={max_diff:.3e}"
        );
    }
}
