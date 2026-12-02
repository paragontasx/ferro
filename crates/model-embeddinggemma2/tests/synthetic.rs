//! Unconditional synthetic tests for `model-embeddinggemma2`:
//! config/prompt parsing, Q8G64 & BF16 (`model.`-prefixed) toy-pack admission/billing,
//! Matryoshka/L2/padding invariants, and 2-layer (1 sliding + 1 full) CPU twin vs Metal parity.

use std::path::Path;
#[cfg(target_os = "macos")]
use std::sync::Arc;

use gpu_rt::Elem;
use half::bf16;
#[cfg(target_os = "macos")]
use model_embeddinggemma2::EmbeddingGemma2Engine;
use model_embeddinggemma2::{
    AdmitOptions, AdmitStatus, CpuTextModel, Eg2BillParams, Eg2Config, LayerType, OFFICIAL_PROMPTS,
    PoolingConfig, PoolingMode, PromptRegistry, WeightFormat, admit_dir, bill_dir,
    cosine_similarity, matryoshka_l2_normalize, max_abs_diff, mean_pool_cpu,
    validate_matryoshka_dims,
};
use ops::q8_g64::pack_q8_g64_cpu;
use safetensors_mmap::testkit::{TensorSpec, u16_bytes, write_shard};
use tempfile::TempDir;

/// Simple deterministic PRNG (xorshift64*) for reproducible synthetic weights.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.max(1))
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform float in `[-scale, scale]`.
    fn uniform(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.uniform(scale)).collect()
    }
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let bits: Vec<u16> = vals.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
    u16_bytes(&bits)
}

fn u32_vec_bytes(vals: &[u32]) -> Vec<u8> {
    vals.iter().flat_map(|w| w.to_le_bytes()).collect()
}

struct OwnedTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

fn build_toy_pack(dir: &Path, quantized: bool, with_model_prefix: bool, with_extra_towers: bool) {
    // 2-layer toy: layer 0 = sliding_attention (H_q=4, H_kv=2, D=64, r=4),
    // layer 1 = full_attention (H_q=4, H_kv=1, D=128 via per_layer_config).
    let quant_json = if quantized {
        r#""quantization": {"bits": 8, "group_size": 64, "mode": "affine"},"#
    } else {
        ""
    };
    let config_json = format!(
        r#"{{
  "model_type": "embedding_gemma2",
  {quant_json}
  "text_config": {{
    "model_type": "embedding_gemma2_text",
    "vocab_size": 64,
    "hidden_size": 64,
    "hidden_size_per_layer_input": 64,
    "intermediate_size": 128,
    "embedding_dim": 128,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "sliding_window": 4,
    "rms_norm_eps": 1e-6,
    "hidden_activation": "gelu_pytorch_tanh",
    "attention_bias": false,
    "max_position_embeddings": 1024,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
    "layer_types": ["sliding_attention", "full_attention"],
    "per_layer_config": {{
      "01": {{
        "head_dim": 128,
        "num_key_value_heads": 1
      }}
    }},
    "rope_parameters": {{
      "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
      "full_attention": {{"rope_theta": 1000000.0, "rope_type": "default"}}
    }}
  }}
}}"#
    );
    std::fs::write(dir.join("config.json"), config_json).unwrap();
    std::fs::create_dir_all(dir.join("1_Pooling")).unwrap();
    std::fs::write(
        dir.join("1_Pooling/config.json"),
        r#"{"embedding_dimension": 128, "pooling_mode": "mean", "include_prompt": true}"#,
    )
    .unwrap();

    struct ToyBuilder {
        rng: Rng,
        tensors: Vec<OwnedTensor>,
        quantized: bool,
        pfx: &'static str,
    }

    impl ToyBuilder {
        fn add_linear(&mut self, base: &str, out_f: usize, in_f: usize, scale: f32) {
            let dense = self.rng.vec(out_f * in_f, scale);
            let pfx = self.pfx;
            if self.quantized {
                let packed = pack_q8_g64_cpu(&dense, out_f, in_f, Elem::BF16);
                self.tensors.push(OwnedTensor {
                    name: format!("{pfx}{base}.weight"),
                    dtype: "U32",
                    shape: vec![out_f as u64, (in_f / 4) as u64],
                    bytes: u32_vec_bytes(&packed.weight),
                });
                self.tensors.push(OwnedTensor {
                    name: format!("{pfx}{base}.scales"),
                    dtype: "BF16",
                    shape: vec![out_f as u64, (in_f / 64) as u64],
                    bytes: bf16_bytes(&packed.scales),
                });
                self.tensors.push(OwnedTensor {
                    name: format!("{pfx}{base}.biases"),
                    dtype: "BF16",
                    shape: vec![out_f as u64, (in_f / 64) as u64],
                    bytes: bf16_bytes(&packed.biases),
                });
            } else {
                self.tensors.push(OwnedTensor {
                    name: format!("{pfx}{base}.weight"),
                    dtype: "BF16",
                    shape: vec![out_f as u64, in_f as u64],
                    bytes: bf16_bytes(&dense),
                });
            }
        }

        fn add_norm(&mut self, name: &str, len: usize, center: f32) {
            let pfx = self.pfx;
            let w: Vec<f32> = (0..len).map(|_| center + self.rng.uniform(0.25)).collect();
            self.tensors.push(OwnedTensor {
                name: format!("{pfx}{name}"),
                dtype: "BF16",
                shape: vec![len as u64],
                bytes: bf16_bytes(&w),
            });
        }
    }

    let pfx = if with_model_prefix { "model." } else { "" };
    let mut b = ToyBuilder {
        rng: Rng::new(0xE620_2026_1203),
        tensors: Vec::new(),
        quantized,
        pfx,
    };

    // Global language_model tensors
    b.add_linear("language_model.embed_tokens", 64, 64, 0.15);
    b.add_linear(
        "language_model.ple.per_layer_model_projection",
        128,
        64,
        0.12,
    );
    b.add_norm(
        "language_model.ple.per_layer_projection_norm.weight",
        64,
        1.2,
    );
    b.add_norm("language_model.norm.weight", 64, 1.5);
    b.add_linear("language_model.embedding_projection", 128, 64, 0.12);

    // 2 layers: layer 0 (sliding: q=4*64=256, kv=2*64=128), layer 1 (full: q=4*128=512, kv=1*128=128)
    for (i, &(hd, nkv)) in [(64usize, 2usize), (128usize, 1usize)].iter().enumerate() {
        let q_dim = 4 * hd;
        let kv_dim = nkv * hd;
        let base = format!("language_model.layers.{i}");
        b.add_norm(&format!("{base}.input_layernorm.weight"), 64, 1.1);
        b.add_norm(&format!("{base}.post_attention_layernorm.weight"), 64, 1.0);
        b.add_norm(&format!("{base}.pre_feedforward_layernorm.weight"), 64, 1.0);
        b.add_norm(
            &format!("{base}.post_feedforward_layernorm.weight"),
            64,
            1.0,
        );
        b.tensors.push(OwnedTensor {
            name: format!("{pfx}{base}.layer_scalar"),
            dtype: "BF16",
            shape: vec![1],
            bytes: bf16_bytes(&[if i == 0 { 0.75 } else { 0.45 }]),
        });
        b.add_linear(&format!("{base}.self_attn.q_proj"), q_dim, 64, 0.12);
        b.add_linear(&format!("{base}.self_attn.k_proj"), kv_dim, 64, 0.12);
        b.add_linear(&format!("{base}.self_attn.v_proj"), kv_dim, 64, 0.12);
        b.add_linear(&format!("{base}.self_attn.o_proj"), 64, q_dim, 0.12);
        b.add_norm(&format!("{base}.self_attn.q_norm.weight"), hd, 0.9);
        b.add_norm(&format!("{base}.self_attn.k_norm.weight"), hd, 0.15);

        b.add_linear(&format!("{base}.mlp.gate_proj"), 128, 64, 0.12);
        b.add_linear(&format!("{base}.mlp.up_proj"), 128, 64, 0.12);
        b.add_linear(&format!("{base}.mlp.down_proj"), 64, 128, 0.12);

        b.add_linear(
            &format!("{base}.ple_block.per_layer_input_gate"),
            64,
            64,
            0.12,
        );
        b.add_linear(
            &format!("{base}.ple_block.per_layer_projection"),
            64,
            64,
            0.12,
        );
        b.add_norm(
            &format!("{base}.ple_block.post_per_layer_input_norm.weight"),
            64,
            1.0,
        );
    }

    if with_extra_towers {
        b.tensors.push(OwnedTensor {
            name: format!("{pfx}vision_tower.dummy.weight"),
            dtype: "BF16",
            shape: vec![16],
            bytes: bf16_bytes(&[0.0; 16]),
        });
        b.tensors.push(OwnedTensor {
            name: format!("{pfx}embed_vision.dummy.weight"),
            dtype: "BF16",
            shape: vec![16],
            bytes: bf16_bytes(&[0.0; 16]),
        });
        b.tensors.push(OwnedTensor {
            name: format!("{pfx}audio_tower.dummy.weight"),
            dtype: "BF16",
            shape: vec![16],
            bytes: bf16_bytes(&[0.0; 16]),
        });
    }

    let specs: Vec<TensorSpec<'_>> = b
        .tensors
        .iter()
        .map(|t| {
            (
                t.name.as_str(),
                t.dtype,
                t.shape.as_slice(),
                t.bytes.as_slice(),
            )
        })
        .collect();
    write_shard(&dir.join("model.safetensors"), &specs, &[]);
}

#[test]
fn config_and_prompts_parsing() {
    let dir = TempDir::new().unwrap();
    build_toy_pack(dir.path(), true, false, false);

    let cfg = Eg2Config::from_dir(dir.path()).unwrap();
    assert_eq!(cfg.model_type, "embedding_gemma2");
    assert!(cfg.quantization.is_some());
    assert_eq!(cfg.text_config.layer_type(0), LayerType::SlidingAttention);
    assert_eq!(cfg.text_config.layer_type(1), LayerType::FullAttention);
    assert_eq!(cfg.text_config.layer_head_dim(0), 64);
    assert_eq!(cfg.text_config.layer_head_dim(1), 128);
    assert_eq!(cfg.text_config.layer_num_kv_heads(0), 2);
    assert_eq!(cfg.text_config.layer_num_kv_heads(1), 1);
    assert_eq!(cfg.text_config.layer_rope_theta(0), 10_000.0);
    assert_eq!(cfg.text_config.layer_rope_theta(1), 1_000_000.0);
    assert_eq!(cfg.text_config.layer_window(0), Some(4));
    assert_eq!(cfg.text_config.layer_window(1), None);

    let pooling = PoolingConfig::from_dir_optional(dir.path())
        .unwrap()
        .unwrap();
    assert_eq!(pooling.embedding_dimension, 128);
    assert_eq!(pooling.pooling_mode, PoolingMode::Mean);
    assert!(pooling.include_prompt);

    let reg = PromptRegistry::official_defaults();
    assert_eq!(reg.len(), 20);
    assert_eq!(OFFICIAL_PROMPTS.len(), 20);
    assert_eq!(
        reg.format("query", "What is Ferro?").unwrap(),
        "task: search result | query: What is Ferro?"
    );
    assert_eq!(
        reg.format("CodeRetrieval", "fn silu(x: f32) -> f32")
            .unwrap(),
        "task: code retrieval | query: fn silu(x: f32) -> f32"
    );
    assert_eq!(
        PromptRegistry::format_document(Some("Ferro"), "Rust and Metal"),
        "title: Ferro | text: Rust and Metal"
    );
    assert_eq!(
        PromptRegistry::format_document(None, "Untitled"),
        "title: none | text: Untitled"
    );
    assert_eq!(
        PromptRegistry::format_document(Some("   "), "Blank title"),
        "title: none | text: Blank title"
    );
    assert!(reg.format("NonexistentPrompt", "x").is_err());
}

#[test]
fn toy_pack_q8_and_bf16_admit_and_bill() {
    // Q8G64 with vision + audio towers skipped in text-only mode.
    let dir_q8 = TempDir::new().unwrap();
    build_toy_pack(dir_q8.path(), true, false, true);
    let (rep, bill) = bill_dir(dir_q8.path(), Eg2BillParams::text_only_8k()).unwrap();
    assert_eq!(rep.status, AdmitStatus::Admitted);
    assert_eq!(rep.weight_format, WeightFormat::Q8G64);
    assert!(!rep.stripped_model_prefix);
    // 2 layers * 35 + 11 global = 81 text tensors + 2 vision + 1 audio = 84 total
    assert_eq!(rep.text_tensors, 81);
    assert_eq!(rep.admitted_tensors, 81);
    assert_eq!(rep.vision_tensors, 2);
    assert_eq!(rep.audio_tensors, 1);
    assert_eq!(rep.total_tensors, 84);
    // 3 global + 2 * 9 = 21 quantized modules
    assert_eq!(rep.quantized_modules, 21);
    assert_eq!(rep.dense_modules, 0);
    assert!(bill.weights_bytes >= bill.raw_weights_bytes);
    assert_eq!(
        bill.total_bytes,
        bill.weights_bytes + bill.scratch_bytes + bill.safety_bytes
    );

    // Official BF16 layout with leading `model.` prefix.
    let dir_bf16 = TempDir::new().unwrap();
    build_toy_pack(dir_bf16.path(), false, true, false);
    let rep_bf16 = admit_dir(dir_bf16.path(), AdmitOptions::text_only()).unwrap();
    assert_eq!(rep_bf16.status, AdmitStatus::Admitted);
    assert_eq!(rep_bf16.weight_format, WeightFormat::Bf16);
    assert!(rep_bf16.stripped_model_prefix);
    // 2 layers * (9 linear + 8 norm/scalar = 17) + (3 linear + 2 norm = 5) = 39 tensors
    assert_eq!(rep_bf16.text_tensors, 39);
    assert_eq!(rep_bf16.dense_modules, 21);
    assert_eq!(rep_bf16.quantized_modules, 0);

    // Enabling vision on a pack with no vision tensors must be refused.
    assert!(admit_dir(dir_bf16.path(), AdmitOptions::full()).is_err());
}

#[test]
fn pool_matryoshka_and_padding_mask_invariants() {
    assert!(validate_matryoshka_dims(768, 768).is_ok());
    assert!(validate_matryoshka_dims(64, 768).is_ok());
    assert!(validate_matryoshka_dims(63, 768).is_err());
    assert!(validate_matryoshka_dims(769, 768).is_err());

    // Batch of 2, padded seq_len=4, dim=4. Sequence 0 has valid len 2 (positions 2,3 have huge garbage).
    let hidden = vec![
        // b=0, t=0..4
        1.0, 2.0, 3.0, 4.0, // valid
        3.0, 4.0, 5.0, 6.0, // valid
        1e6, -1e6, 9e5, 8e5, // padded -> must be ignored!
        -5e6, 2e6, -3e6, 4e6, // padded -> must be ignored!
        // b=1, t=0..4
        2.0, 0.0, 0.0, 0.0, // valid
        2.0, 0.0, 0.0, 0.0, // valid
        2.0, 0.0, 0.0, 0.0, // valid
        9e7, 9e7, 9e7, 9e7, // padded -> must be ignored!
    ];
    let pooled = mean_pool_cpu(&hidden, &[2, 3], 2, 4, 4);
    assert_eq!(pooled, vec![2.0, 3.0, 4.0, 5.0, 2.0, 0.0, 0.0, 0.0]);

    let norm_full = matryoshka_l2_normalize(&pooled, 2, 4, 4).unwrap();
    let norm_2 = matryoshka_l2_normalize(&pooled, 2, 4, 2).unwrap();
    for v in norm_full.iter().chain(norm_2.iter()) {
        let l2: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((l2 - 1.0).abs() < 1e-6, "expected unit norm, got {l2}");
    }
    assert!((norm_2[1][0] - 1.0).abs() < 1e-6);
    assert!(norm_2[1][1].abs() < 1e-6);
}

#[cfg(target_os = "macos")]
#[test]
fn toy_2layer_cpu_vs_metal_parity_q8_and_bf16() {
    let backend = Arc::new(gpu_rt::metal().expect("Metal backend"));

    for &(quantized, with_model_prefix) in &[(true, false), (false, true)] {
        let dir = TempDir::new().unwrap();
        build_toy_pack(dir.path(), quantized, with_model_prefix, true);

        let cpu = CpuTextModel::load(dir.path()).unwrap();
        let gpu = EmbeddingGemma2Engine::load_text_only(dir.path(), Arc::clone(&backend)).unwrap();

        // Single sequence longer than sliding_window=4 to exercise sliding window + full attention.
        let single = vec![vec![2u32, 5, 11, 17, 23, 31, 1]];
        let (cpu_pool_s, _) = cpu.forward_pooled_and_hidden(&single).unwrap();
        let gpu_pool_s = gpu.forward_pooled(&single).unwrap();
        let pool_err = max_abs_diff(&cpu_pool_s, &gpu_pool_s);
        let pool_cos = cosine_similarity(&cpu_pool_s, &gpu_pool_s);
        assert!(
            pool_err < 1e-4 && pool_cos > 0.999_999,
            "single pooled parity failed (quant={quantized}): max_abs={pool_err}, cos={pool_cos}"
        );

        // Variable-length right-padded batch [3, 7, 5].
        let batch = vec![
            vec![2u32, 9, 1],
            vec![2u32, 5, 11, 17, 23, 31, 1],
            vec![2u32, 13, 19, 29, 1],
        ];
        for dims in [128usize, 64] {
            let cpu_emb = cpu.embed_tokens(&batch, dims).unwrap();
            let gpu_emb = gpu.embed_tokens(&batch, dims).unwrap();
            assert_eq!(cpu_emb.len(), 3);
            assert_eq!(gpu_emb.len(), 3);
            for b in 0..3 {
                let err = max_abs_diff(&cpu_emb[b], &gpu_emb[b]);
                let cos = cosine_similarity(&cpu_emb[b], &gpu_emb[b]);
                let l2: f32 = gpu_emb[b].iter().map(|x| x * x).sum::<f32>().sqrt();
                assert!(
                    err < 1e-4 && cos > 0.999_999,
                    "batch[{b}] {dims}d CPU vs Metal failed (quant={quantized}): err={err}, cos={cos}"
                );
                assert!((l2 - 1.0).abs() < 1e-5, "unit norm failed: {l2}");
            }
        }

        // Single vs padded batch[1] must match identically (padding tokens strictly masked).
        let gpu_single_128 = gpu.embed_tokens(&single, 128).unwrap();
        let gpu_batch_128 = gpu.embed_tokens(&batch, 128).unwrap();
        let sb_err = max_abs_diff(&gpu_single_128[0], &gpu_batch_128[1]);
        let sb_cos = cosine_similarity(&gpu_single_128[0], &gpu_batch_128[1]);
        assert!(
            sb_err < 1e-5 && sb_cos > 0.999_999,
            "single vs padded batch drift (quant={quantized}): err={sb_err}, cos={sb_cos}"
        );
    }
}
