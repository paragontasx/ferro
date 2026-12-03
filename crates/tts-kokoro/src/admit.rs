//! Header-only admission of a Kokoro-82M snapshot directory (`config.json`,
//! `kokoro-v1_0.safetensors`, and `voices/*.safetensors`).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use safetensors_mmap::{Dtype, Shard, TensorEntry};

use crate::bill::{KokoroBill, KokoroPrecision};
use crate::config::KokoroConfig;
use crate::error::{KokoroError, Result};

/// Default model weights filename inside a Kokoro-82M snapshot.
pub const MODEL_FILENAME: &str = "kokoro-v1_0.safetensors";

/// Default config filename inside a Kokoro-82M snapshot.
pub const CONFIG_FILENAME: &str = "config.json";

/// Default voices subdirectory inside a Kokoro-82M snapshot.
pub const VOICES_DIRNAME: &str = "voices";

/// Tensor key inside every Kokoro voice pack `.safetensors` file.
pub const VOICE_TENSOR_KEY: &str = "voice";

/// Expected tensor count in the canonical Kokoro-82M v1.0 checkpoint.
pub const EXPECTED_TENSOR_COUNT: usize = 548;

/// Verified header-only admission summary of a Kokoro-82M directory.
#[derive(Clone, Debug)]
pub struct KokoroAdmission {
    pub root_dir: PathBuf,
    pub model_path: PathBuf,
    pub voices_dir: PathBuf,
    pub config: KokoroConfig,
    pub tensor_count: usize,
    pub raw_weight_bytes: u64,
    /// Element count of heavy tensors after weight-norm folding (stored in BF16 when `Bf16` is selected).
    pub folded_heavy_elements: u64,
    /// Element count of always-F32 tensors (norms, biases, alphas, small projections).
    pub folded_f32_elements: u64,
    /// Sorted list of available voice names (file stems under `voices/*.safetensors`).
    pub voice_names: Vec<String>,
    /// Number of rows per voice pack (`510` for canonical Kokoro-82M).
    pub voice_pack_rows: usize,
    /// Total raw bytes across all discovered voice packs.
    pub voice_pack_bytes: u64,
}

impl KokoroAdmission {
    /// Computes the page-rounded preflight memory bill for `precision`.
    pub fn bill(&self, precision: KokoroPrecision) -> KokoroBill {
        KokoroBill::from_admission(self, precision)
    }
}

/// Returns whether a folded tensor key is stored in `precision` (heavy weight) vs always F32.
pub(crate) fn is_heavy_tensor(name: &str) -> bool {
    // Unused in forward pass
    if name.starts_with("bert.pooler.") {
        return false;
    }
    // Keep norms, biases, Snake alphas, m_source, and final 1-ch/post projections in F32.
    if name.ends_with(".bias")
        || name.contains("LayerNorm")
        || name.contains("layer_norm")
        || name.contains(".alpha")
        || name.ends_with(".gamma")
        || name.ends_with(".beta")
        || name.contains("bias_ih")
        || name.contains("bias_hh")
        || name.contains("m_source.")
        || name.contains("F0_proj.")
        || name.contains("N_proj.")
        || name.contains("F0_conv.")
        || name.contains("N_conv.")
        || name.contains("conv_post.")
        || name.contains(".norm1.fc.")
        || name.contains(".norm2.fc.")
        || name.contains(".adain1.")
        || name.contains(".adain2.")
        || name.contains(".lstms.1.fc.")
        || name.contains(".lstms.3.fc.")
        || name.contains(".lstms.5.fc.")
    {
        return false;
    }
    // Weight-normed `weight_g` is folded away into `weight_v`.
    if name.ends_with(".weight_g") {
        return false;
    }
    true
}

/// Builds the complete expected `(tensor_name -> shape)` specification from `KokoroConfig`.
pub fn expected_tensor_shapes(cfg: &KokoroConfig) -> BTreeMap<String, Vec<u64>> {
    fn ins(m: &mut BTreeMap<String, Vec<u64>>, k: String, s: Vec<usize>) {
        m.insert(k, s.into_iter().map(|d| d as u64).collect());
    }

    fn add_bilstm(m: &mut BTreeMap<String, Vec<u64>>, prefix: &str, inp: usize, hid: usize) {
        let g = 4 * hid;
        for suf in ["", "_reverse"] {
            ins(m, format!("{prefix}.weight_ih_l0{suf}"), vec![g, inp]);
            ins(m, format!("{prefix}.weight_hh_l0{suf}"), vec![g, hid]);
            ins(m, format!("{prefix}.bias_ih_l0{suf}"), vec![g]);
            ins(m, format!("{prefix}.bias_hh_l0{suf}"), vec![g]);
        }
    }

    fn add_wn_conv1d(
        m: &mut BTreeMap<String, Vec<u64>>,
        prefix: &str,
        c_out: usize,
        c_in: usize,
        k: usize,
        has_bias: bool,
    ) {
        ins(m, format!("{prefix}.weight_g"), vec![c_out, 1, 1]);
        ins(m, format!("{prefix}.weight_v"), vec![c_out, c_in, k]);
        if has_bias {
            ins(m, format!("{prefix}.bias"), vec![c_out]);
        }
    }

    fn add_adain_resblk(
        m: &mut BTreeMap<String, Vec<u64>>,
        prefix: &str,
        dim_in: usize,
        dim_out: usize,
        style_dim: usize,
        upsample: bool,
    ) {
        add_wn_conv1d(m, &format!("{prefix}.conv1"), dim_out, dim_in, 3, true);
        add_wn_conv1d(m, &format!("{prefix}.conv2"), dim_out, dim_out, 3, true);
        ins(
            m,
            format!("{prefix}.norm1.fc.weight"),
            vec![2 * dim_in, style_dim],
        );
        ins(m, format!("{prefix}.norm1.fc.bias"), vec![2 * dim_in]);
        ins(
            m,
            format!("{prefix}.norm2.fc.weight"),
            vec![2 * dim_out, style_dim],
        );
        ins(m, format!("{prefix}.norm2.fc.bias"), vec![2 * dim_out]);
        if dim_in != dim_out {
            add_wn_conv1d(m, &format!("{prefix}.conv1x1"), dim_out, dim_in, 1, false);
        }
        if upsample {
            ins(m, format!("{prefix}.pool.weight_g"), vec![dim_in, 1, 1]);
            ins(m, format!("{prefix}.pool.weight_v"), vec![dim_in, 1, 3]);
            ins(m, format!("{prefix}.pool.bias"), vec![dim_in]);
        }
    }

    fn add_resblock1(
        m: &mut BTreeMap<String, Vec<u64>>,
        prefix: &str,
        ch: usize,
        k: usize,
        style_dim: usize,
    ) {
        for j in 0..3 {
            ins(
                m,
                format!("{prefix}.adain1.{j}.fc.weight"),
                vec![2 * ch, style_dim],
            );
            ins(m, format!("{prefix}.adain1.{j}.fc.bias"), vec![2 * ch]);
            ins(
                m,
                format!("{prefix}.adain2.{j}.fc.weight"),
                vec![2 * ch, style_dim],
            );
            ins(m, format!("{prefix}.adain2.{j}.fc.bias"), vec![2 * ch]);
            ins(m, format!("{prefix}.alpha1.{j}"), vec![1, ch, 1]);
            ins(m, format!("{prefix}.alpha2.{j}"), vec![1, ch, 1]);
            add_wn_conv1d(m, &format!("{prefix}.convs1.{j}"), ch, ch, k, true);
            add_wn_conv1d(m, &format!("{prefix}.convs2.{j}"), ch, ch, k, true);
        }
    }

    let mut m = BTreeMap::new();
    let p = &cfg.plbert;
    let h = cfg.hidden_dim;
    let s = cfg.style_dim;
    let half_h = h / 2;

    // 1. PLBERT (25 tensors)
    ins(
        &mut m,
        "bert.embeddings.word_embeddings.weight".into(),
        vec![cfg.n_token, p.embedding_size],
    );
    ins(
        &mut m,
        "bert.embeddings.position_embeddings.weight".into(),
        vec![p.max_position_embeddings, p.embedding_size],
    );
    ins(
        &mut m,
        "bert.embeddings.token_type_embeddings.weight".into(),
        vec![p.type_vocab_size, p.embedding_size],
    );
    ins(
        &mut m,
        "bert.embeddings.LayerNorm.weight".into(),
        vec![p.embedding_size],
    );
    ins(
        &mut m,
        "bert.embeddings.LayerNorm.bias".into(),
        vec![p.embedding_size],
    );
    ins(
        &mut m,
        "bert.encoder.embedding_hidden_mapping_in.weight".into(),
        vec![p.hidden_size, p.embedding_size],
    );
    ins(
        &mut m,
        "bert.encoder.embedding_hidden_mapping_in.bias".into(),
        vec![p.hidden_size],
    );

    let lp = "bert.encoder.albert_layer_groups.0.albert_layers.0";
    for proj in ["query", "key", "value", "dense"] {
        ins(
            &mut m,
            format!("{lp}.attention.{proj}.weight"),
            vec![p.hidden_size, p.hidden_size],
        );
        ins(
            &mut m,
            format!("{lp}.attention.{proj}.bias"),
            vec![p.hidden_size],
        );
    }
    ins(
        &mut m,
        format!("{lp}.attention.LayerNorm.weight"),
        vec![p.hidden_size],
    );
    ins(
        &mut m,
        format!("{lp}.attention.LayerNorm.bias"),
        vec![p.hidden_size],
    );
    ins(
        &mut m,
        format!("{lp}.ffn.weight"),
        vec![p.intermediate_size, p.hidden_size],
    );
    ins(&mut m, format!("{lp}.ffn.bias"), vec![p.intermediate_size]);
    ins(
        &mut m,
        format!("{lp}.ffn_output.weight"),
        vec![p.hidden_size, p.intermediate_size],
    );
    ins(&mut m, format!("{lp}.ffn_output.bias"), vec![p.hidden_size]);
    ins(
        &mut m,
        format!("{lp}.full_layer_layer_norm.weight"),
        vec![p.hidden_size],
    );
    ins(
        &mut m,
        format!("{lp}.full_layer_layer_norm.bias"),
        vec![p.hidden_size],
    );
    ins(
        &mut m,
        "bert.pooler.weight".into(),
        vec![p.hidden_size, p.hidden_size],
    );
    ins(&mut m, "bert.pooler.bias".into(), vec![p.hidden_size]);

    // 2. bert_encoder (2 tensors)
    ins(&mut m, "bert_encoder.weight".into(), vec![h, p.hidden_size]);
    ins(&mut m, "bert_encoder.bias".into(), vec![h]);

    // 3. text_encoder (24 tensors)
    ins(
        &mut m,
        "text_encoder.embedding.weight".into(),
        vec![cfg.n_token, h],
    );
    for i in 0..cfg.n_layer {
        add_wn_conv1d(
            &mut m,
            &format!("text_encoder.cnn.{i}.0"),
            h,
            h,
            cfg.text_encoder_kernel_size,
            true,
        );
        ins(&mut m, format!("text_encoder.cnn.{i}.1.gamma"), vec![h]);
        ins(&mut m, format!("text_encoder.cnn.{i}.1.beta"), vec![h]);
    }
    add_bilstm(&mut m, "text_encoder.lstm", h, half_h);

    // 4. predictor (122 tensors)
    for i in 0..cfg.n_layer {
        add_bilstm(
            &mut m,
            &format!("predictor.text_encoder.lstms.{}", 2 * i),
            h + s,
            half_h,
        );
        ins(
            &mut m,
            format!("predictor.text_encoder.lstms.{}.fc.weight", 2 * i + 1),
            vec![2 * h, s],
        );
        ins(
            &mut m,
            format!("predictor.text_encoder.lstms.{}.fc.bias", 2 * i + 1),
            vec![2 * h],
        );
    }
    add_bilstm(&mut m, "predictor.lstm", h + s, half_h);
    ins(
        &mut m,
        "predictor.duration_proj.linear_layer.weight".into(),
        vec![cfg.max_dur, h],
    );
    ins(
        &mut m,
        "predictor.duration_proj.linear_layer.bias".into(),
        vec![cfg.max_dur],
    );
    add_bilstm(&mut m, "predictor.shared", h + s, half_h);

    for branch in ["F0", "N"] {
        add_adain_resblk(&mut m, &format!("predictor.{branch}.0"), h, h, s, false);
        add_adain_resblk(&mut m, &format!("predictor.{branch}.1"), h, half_h, s, true);
        add_adain_resblk(
            &mut m,
            &format!("predictor.{branch}.2"),
            half_h,
            half_h,
            s,
            false,
        );
        ins(
            &mut m,
            format!("predictor.{branch}_proj.weight"),
            vec![1, half_h, 1],
        );
        ins(&mut m, format!("predictor.{branch}_proj.bias"), vec![1]);
    }

    // 5. decoder (375 tensors)
    add_wn_conv1d(&mut m, "decoder.F0_conv", 1, 1, 3, true);
    add_wn_conv1d(&mut m, "decoder.N_conv", 1, 1, 3, true);
    add_wn_conv1d(&mut m, "decoder.asr_res.0", cfg.dim_in, h, 1, true);
    let dec_c = cfg.max_conv_dim * 2; // 1024
    let gen_c0 = cfg.istftnet.upsample_initial_channel; // 512
    add_adain_resblk(&mut m, "decoder.encode", h + 2, dec_c, s, false);
    let decode_in = dec_c + cfg.dim_in + 2; // 1090
    for i in 0..3 {
        add_adain_resblk(
            &mut m,
            &format!("decoder.decode.{i}"),
            decode_in,
            dec_c,
            s,
            false,
        );
    }
    add_adain_resblk(&mut m, "decoder.decode.3", decode_in, gen_c0, s, true);

    // 6. ISTFTNet generator
    ins(
        &mut m,
        "decoder.generator.m_source.l_linear.weight".into(),
        vec![1, 9],
    );
    ins(
        &mut m,
        "decoder.generator.m_source.l_linear.bias".into(),
        vec![1],
    );
    let n_freq_2 = cfg.istftnet.n_freq() * 2; // 22

    let c1 = gen_c0 / 2; // 256
    let c2 = gen_c0 / 4; // 128
    let up_ch = [(gen_c0, c1), (c1, c2)];
    for (i, &(cin, cout)) in up_ch.iter().enumerate() {
        let ku = cfg.istftnet.upsample_kernel_sizes[i];
        ins(
            &mut m,
            format!("decoder.generator.ups.{i}.weight_g"),
            vec![cin, 1, 1],
        );
        ins(
            &mut m,
            format!("decoder.generator.ups.{i}.weight_v"),
            vec![cin, cout, ku],
        );
        ins(
            &mut m,
            format!("decoder.generator.ups.{i}.bias"),
            vec![cout],
        );
    }
    let noise_k0 = cfg.istftnet.upsample_rates[1] * 2; // 12
    ins(
        &mut m,
        "decoder.generator.noise_convs.0.weight".into(),
        vec![c1, n_freq_2, noise_k0],
    );
    ins(
        &mut m,
        "decoder.generator.noise_convs.0.bias".into(),
        vec![c1],
    );
    ins(
        &mut m,
        "decoder.generator.noise_convs.1.weight".into(),
        vec![c2, n_freq_2, 1],
    );
    ins(
        &mut m,
        "decoder.generator.noise_convs.1.bias".into(),
        vec![c2],
    );
    add_resblock1(&mut m, "decoder.generator.noise_res.0", c1, 7, s);
    add_resblock1(&mut m, "decoder.generator.noise_res.1", c2, 11, s);

    let nk = cfg.istftnet.resblock_kernel_sizes.len();
    for i in 0..2 {
        let ch = if i == 0 { c1 } else { c2 };
        for (j, &k) in cfg.istftnet.resblock_kernel_sizes.iter().enumerate() {
            add_resblock1(
                &mut m,
                &format!("decoder.generator.resblocks.{}", i * nk + j),
                ch,
                k,
                s,
            );
        }
    }
    add_wn_conv1d(&mut m, "decoder.generator.conv_post", n_freq_2, c2, 7, true);

    m
}

/// Performs header-only admission of a Kokoro-82M snapshot directory without paging weight data.
pub fn admit_kokoro_dir(dir: &Path) -> Result<KokoroAdmission> {
    let config_path = dir.join(CONFIG_FILENAME);
    let model_path = dir.join(MODEL_FILENAME);
    let voices_dir = dir.join(VOICES_DIRNAME);

    let config = KokoroConfig::from_file(&config_path)?;
    let shard = Shard::open(&model_path)?;

    let expected = expected_tensor_shapes(&config);
    let mut found: BTreeMap<&str, &TensorEntry> = BTreeMap::new();
    let mut raw_weight_bytes = 0u64;
    let mut folded_heavy_elements = 0u64;
    let mut folded_f32_elements = 0u64;

    for t in shard.tensors() {
        if t.dtype != Some(Dtype::F32) {
            return Err(KokoroError::Admit(format!(
                "tensor `{}` has dtype `{}`, expected `F32`",
                t.name, t.dtype_raw
            )));
        }
        raw_weight_bytes += t.len();
        found.insert(t.name.as_str(), t);

        if !t.name.ends_with(".weight_g") && !t.name.starts_with("bert.pooler.") {
            let elems = t.elements().ok_or_else(|| {
                KokoroError::Admit(format!("element overflow for tensor `{}`", t.name))
            })?;
            if is_heavy_tensor(&t.name) {
                folded_heavy_elements += elems;
            } else {
                folded_f32_elements += elems;
            }
        }
    }

    // Verify exact tensor set & shapes.
    for (name, exp_shape) in &expected {
        let Some(entry) = found.get(name.as_str()) else {
            return Err(KokoroError::Admit(format!(
                "missing required tensor `{name}` in `{}`",
                model_path.display()
            )));
        };
        if &entry.shape != exp_shape {
            return Err(KokoroError::Admit(format!(
                "tensor `{name}` shape {:?} != expected {exp_shape:?}",
                entry.shape
            )));
        }
    }
    for name in found.keys() {
        if !expected.contains_key(*name) {
            return Err(KokoroError::Admit(format!(
                "unexpected extra tensor `{name}` in `{}`",
                model_path.display()
            )));
        }
    }

    // Scan voices/*.safetensors header-only.
    let mut voice_names = Vec::new();
    let mut voice_pack_bytes = 0u64;
    let mut voice_pack_rows: Option<usize> = None;
    let style_total = (config.style_dim * 2) as u64;

    let read_dir = fs::read_dir(&voices_dir).map_err(|e| KokoroError::io(&voices_dir, e))?;
    let mut voice_files = Vec::new();
    for entry in read_dir {
        let entry = entry.map_err(|e| KokoroError::io(&voices_dir, e))?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            voice_files.push(path);
        }
    }
    voice_files.sort();
    if voice_files.is_empty() {
        return Err(KokoroError::Admit(format!(
            "no voice packs (`*.safetensors`) found under `{}`",
            voices_dir.display()
        )));
    }

    for vf in voice_files {
        let stem = vf
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| {
                KokoroError::Admit(format!("invalid voice filename `{}`", vf.display()))
            })?
            .to_string();
        let vs = Shard::open(&vf)?;
        let Some(vt) = vs.tensors().iter().find(|t| t.name == VOICE_TENSOR_KEY) else {
            return Err(KokoroError::Admit(format!(
                "voice pack `{}` missing `{VOICE_TENSOR_KEY}` tensor",
                vf.display()
            )));
        };
        if vt.dtype != Some(Dtype::F32) {
            return Err(KokoroError::Admit(format!(
                "voice pack `{}` dtype `{}`, expected `F32`",
                vf.display(),
                vt.dtype_raw
            )));
        }
        if vt.shape.len() != 3 || vt.shape[0] == 0 || vt.shape[1] != 1 || vt.shape[2] != style_total
        {
            return Err(KokoroError::Admit(format!(
                "voice pack `{}` shape {:?}, expected [N, 1, {style_total}]",
                vf.display(),
                vt.shape
            )));
        }
        let rows = vt.shape[0] as usize;
        if let Some(prev) = voice_pack_rows {
            if prev != rows {
                return Err(KokoroError::Admit(format!(
                    "voice pack `{}` has {rows} rows, expected {prev}",
                    vf.display()
                )));
            }
        } else {
            voice_pack_rows = Some(rows);
        }
        voice_pack_bytes += vt.len();
        voice_names.push(stem);
    }

    Ok(KokoroAdmission {
        root_dir: dir.to_path_buf(),
        model_path,
        voices_dir,
        config,
        tensor_count: shard.tensors().len(),
        raw_weight_bytes,
        folded_heavy_elements,
        folded_f32_elements,
        voice_names,
        voice_pack_rows: voice_pack_rows.unwrap_or(0),
        voice_pack_bytes,
    })
}
