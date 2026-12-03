//! Synthetic CPU vs Metal parity and end-to-end synthetic pack tests (run in `./check.sh`).

use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, PipeCache, ScratchPool, View};
use half::bf16;
use ops::{Ops, PlainWeight};
use safetensors_mmap::testkit::{TensorSpec, write_shard};
use speech_conformer::admit::{AdmitStatus, admit_dir, expected_tensors};
use speech_conformer::bill::{ParakeetBillParams, bill_dir};
use speech_conformer::config::ParakeetConfig;
use speech_conformer::conformer::{
    ConformerLayerWeights, ConformerLayerWeightsCpu, ConformerScratch, conformer_layer_cpu,
    conformer_layer_metal, rel_pos_encoding,
};
use speech_conformer::subsampling::{
    SubsamplingWeights, SubsamplingWeightsCpu, subsampling_cpu, subsampling_metal,
};
use speech_conformer::tdt::ParakeetTdtEngine;

fn det_vec(len: usize, seed: u32, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let x = ((i as u32).wrapping_mul(2654435761).wrapping_add(seed) >> 16) as f32 / 65535.0;
            (x * 2.0 - 1.0) * scale
        })
        .collect()
}

fn round_bf16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| bf16::from_f32(x).to_f32()).collect()
}

fn upload_bf16(dev: &MetalBackend, vals: &[f32]) -> View<MetalBackend> {
    let bytes = host::encode_f32(Elem::BF16, vals);
    let buf = dev
        .alloc(bytes.len() as u64, BufKind::Weights)
        .expect("alloc");
    dev.write(&buf, 0, &bytes).expect("write");
    View::new(buf, Elem::BF16, vals.len() as u64)
}

fn pw(dev: &MetalBackend, vals: &[f32], out_f: usize, in_f: usize) -> PlainWeight<MetalBackend> {
    PlainWeight {
        w: upload_bf16(dev, vals),
        groups: 1,
        out_features: out_f as u32,
        in_features: in_f as u32,
    }
}

#[test]
fn subsampling_cpu_vs_metal_parity() {
    let dev = Arc::new(gpu_rt::metal().expect("Metal device"));
    let ops = Ops::new(Arc::clone(&dev), ScratchPool::fine()).expect("ops");
    let pipes = PipeCache::new(Arc::clone(&dev));

    let t0 = 25usize;
    let feat_in = 32usize; // 32 -> 16 -> 8 -> 4
    let c_sub = 16usize;
    let d_model = 24usize;
    let f3 = 4usize;

    let mel = det_vec(t0 * feat_in, 1, 1.0);
    let conv0_w = round_bf16(&det_vec(c_sub * 9, 2, 0.3));
    let conv0_b = round_bf16(&det_vec(c_sub, 3, 0.1));
    let conv2_w = round_bf16(&det_vec(c_sub * 9, 4, 0.3));
    let conv2_b = round_bf16(&det_vec(c_sub, 5, 0.1));
    let conv3_w = round_bf16(&det_vec(c_sub * c_sub, 6, 0.2));
    let conv3_b = round_bf16(&det_vec(c_sub, 7, 0.1));
    let conv5_w = round_bf16(&det_vec(c_sub * 9, 8, 0.3));
    let conv5_b = round_bf16(&det_vec(c_sub, 9, 0.1));
    let conv6_w = round_bf16(&det_vec(c_sub * c_sub, 10, 0.2));
    let conv6_b = round_bf16(&det_vec(c_sub, 11, 0.1));
    let out_w = round_bf16(&det_vec(d_model * c_sub * f3, 12, 0.15));
    let out_b = round_bf16(&det_vec(d_model, 13, 0.1));

    let w_cpu = SubsamplingWeightsCpu {
        c_sub,
        feat_in,
        d_model,
        conv0_w: conv0_w.clone(),
        conv0_b: conv0_b.clone(),
        conv2_w: conv2_w.clone(),
        conv2_b: conv2_b.clone(),
        conv3_w: conv3_w.clone(),
        conv3_b: conv3_b.clone(),
        conv5_w: conv5_w.clone(),
        conv5_b: conv5_b.clone(),
        conv6_w: conv6_w.clone(),
        conv6_b: conv6_b.clone(),
        out_w: out_w.clone(),
        out_b: out_b.clone(),
    };
    let (want, t_enc_cpu) = subsampling_cpu(&w_cpu, &mel, t0).expect("cpu sub");

    let w_gpu = SubsamplingWeights {
        c_sub: c_sub as u32,
        feat_in: feat_in as u32,
        d_model: d_model as u32,
        conv0_w: upload_bf16(&dev, &conv0_w),
        conv0_b: upload_bf16(&dev, &conv0_b),
        conv2_w: upload_bf16(&dev, &conv2_w),
        conv2_b: upload_bf16(&dev, &conv2_b),
        conv3_w: pw(&dev, &conv3_w, c_sub, c_sub),
        conv3_b: upload_bf16(&dev, &conv3_b),
        conv5_w: upload_bf16(&dev, &conv5_w),
        conv5_b: upload_bf16(&dev, &conv5_b),
        conv6_w: pw(&dev, &conv6_w, c_sub, c_sub),
        conv6_b: upload_bf16(&dev, &conv6_b),
        out_w: pw(&dev, &out_w, d_model, c_sub * f3),
        out_b: upload_bf16(&dev, &out_b),
    };

    let mut batch = dev.begin();
    let mel_v = ops
        .scratch(&mut batch, Elem::F32, mel.len() as u64)
        .expect("mel scratch");
    dev.write(&mel_v.buf, mel_v.offset, &host::encode_f32(Elem::F32, &mel))
        .expect("write mel");
    let (out_v, t_enc_gpu) =
        subsampling_metal(&ops, &pipes, &mut batch, &w_gpu, &mel_v, t0 as u32).expect("gpu sub");
    let ticket = dev.commit(batch);
    dev.wait(ticket).expect("wait");
    assert_eq!(t_enc_gpu as usize, t_enc_cpu);

    let mut raw = vec![0u8; want.len() * 4];
    dev.read(&out_v.buf, out_v.offset, &mut raw).expect("read");
    let got = host::decode_f32(Elem::F32, &raw);

    let max_diff = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "subsampling CPU vs Metal max_diff = {max_diff}"
    );
}

fn run_conformer_layer_parity(d_model: usize, n_heads: usize, seq_len: usize) {
    let dev = Arc::new(gpu_rt::metal().expect("Metal device"));
    let ops = Ops::new(Arc::clone(&dev), ScratchPool::fine()).expect("ops");
    let pipes = PipeCache::new(Arc::clone(&dev));

    let ff_dim = d_model * 2;
    let conv_k = 9usize;

    let x = det_vec(seq_len * d_model, 100, 0.8);
    let pos_emb = rel_pos_encoding(seq_len, d_model);

    let norm_ff1_w = round_bf16(
        &det_vec(d_model, 101, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>(),
    );
    let norm_ff1_b = round_bf16(&det_vec(d_model, 102, 0.1));
    let ff1_l1 = round_bf16(&det_vec(ff_dim * d_model, 103, 0.12));
    let ff1_l2 = round_bf16(&det_vec(d_model * ff_dim, 104, 0.12));

    let norm_attn_w = round_bf16(
        &det_vec(d_model, 105, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>(),
    );
    let norm_attn_b = round_bf16(&det_vec(d_model, 106, 0.1));
    let attn_q = round_bf16(&det_vec(d_model * d_model, 107, 0.12));
    let attn_k = round_bf16(&det_vec(d_model * d_model, 108, 0.12));
    let attn_v = round_bf16(&det_vec(d_model * d_model, 109, 0.12));
    let attn_pos = round_bf16(&det_vec(d_model * d_model, 110, 0.12));
    let attn_out = round_bf16(&det_vec(d_model * d_model, 111, 0.12));
    let pos_bias_u = round_bf16(&det_vec(d_model, 112, 0.2));
    let pos_bias_v = round_bf16(&det_vec(d_model, 113, 0.2));

    let norm_conv_w = round_bf16(
        &det_vec(d_model, 114, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>(),
    );
    let norm_conv_b = round_bf16(&det_vec(d_model, 115, 0.1));
    let conv_pw1 = round_bf16(&det_vec(2 * d_model * d_model, 116, 0.1));
    let conv_dw_w = round_bf16(&det_vec(d_model * conv_k, 117, 0.2));
    let conv_dw_b = round_bf16(&det_vec(d_model, 118, 0.1));
    let conv_pw2 = round_bf16(&det_vec(d_model * d_model, 119, 0.1));

    let norm_ff2_w = round_bf16(
        &det_vec(d_model, 120, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>(),
    );
    let norm_ff2_b = round_bf16(&det_vec(d_model, 121, 0.1));
    let ff2_l1 = round_bf16(&det_vec(ff_dim * d_model, 122, 0.12));
    let ff2_l2 = round_bf16(&det_vec(d_model * ff_dim, 123, 0.12));

    let norm_out_w = round_bf16(
        &det_vec(d_model, 124, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>(),
    );
    let norm_out_b = round_bf16(&det_vec(d_model, 125, 0.1));

    let l_cpu = ConformerLayerWeightsCpu {
        d_model,
        n_heads,
        ff_dim,
        conv_k,
        norm_ff1_w: norm_ff1_w.clone(),
        norm_ff1_b: norm_ff1_b.clone(),
        ff1_l1: ff1_l1.clone(),
        ff1_l2: ff1_l2.clone(),
        norm_attn_w: norm_attn_w.clone(),
        norm_attn_b: norm_attn_b.clone(),
        attn_q: attn_q.clone(),
        attn_k: attn_k.clone(),
        attn_v: attn_v.clone(),
        attn_pos: attn_pos.clone(),
        attn_out: attn_out.clone(),
        pos_bias_u: pos_bias_u.clone(),
        pos_bias_v: pos_bias_v.clone(),
        norm_conv_w: norm_conv_w.clone(),
        norm_conv_b: norm_conv_b.clone(),
        conv_pw1: conv_pw1.clone(),
        conv_dw_w: conv_dw_w.clone(),
        conv_dw_b: conv_dw_b.clone(),
        conv_pw2: conv_pw2.clone(),
        norm_ff2_w: norm_ff2_w.clone(),
        norm_ff2_b: norm_ff2_b.clone(),
        ff2_l1: ff2_l1.clone(),
        ff2_l2: ff2_l2.clone(),
        norm_out_w: norm_out_w.clone(),
        norm_out_b: norm_out_b.clone(),
    };
    let want = conformer_layer_cpu(&l_cpu, &x, &pos_emb, seq_len).expect("cpu layer");

    let l_gpu = ConformerLayerWeights {
        norm_ff1_w: upload_bf16(&dev, &norm_ff1_w),
        norm_ff1_b: upload_bf16(&dev, &norm_ff1_b),
        ff1_l1: pw(&dev, &ff1_l1, ff_dim, d_model),
        ff1_l2: pw(&dev, &ff1_l2, d_model, ff_dim),
        norm_attn_w: upload_bf16(&dev, &norm_attn_w),
        norm_attn_b: upload_bf16(&dev, &norm_attn_b),
        attn_q: pw(&dev, &attn_q, d_model, d_model),
        attn_k: pw(&dev, &attn_k, d_model, d_model),
        attn_v: pw(&dev, &attn_v, d_model, d_model),
        attn_pos: pw(&dev, &attn_pos, d_model, d_model),
        attn_out: pw(&dev, &attn_out, d_model, d_model),
        pos_bias_u: upload_bf16(&dev, &pos_bias_u),
        pos_bias_v: upload_bf16(&dev, &pos_bias_v),
        norm_conv_w: upload_bf16(&dev, &norm_conv_w),
        norm_conv_b: upload_bf16(&dev, &norm_conv_b),
        conv_pw1: pw(&dev, &conv_pw1, 2 * d_model, d_model),
        conv_dw_w: upload_bf16(&dev, &conv_dw_w),
        conv_dw_b: upload_bf16(&dev, &conv_dw_b),
        conv_pw2: pw(&dev, &conv_pw2, d_model, d_model),
        norm_ff2_w: upload_bf16(&dev, &norm_ff2_w),
        norm_ff2_b: upload_bf16(&dev, &norm_ff2_b),
        ff2_l1: pw(&dev, &ff2_l1, ff_dim, d_model),
        ff2_l2: pw(&dev, &ff2_l2, d_model, ff_dim),
        norm_out_w: upload_bf16(&dev, &norm_out_w),
        norm_out_b: upload_bf16(&dev, &norm_out_b),
    };

    let mut batch = dev.begin();
    let sc = ConformerScratch::alloc(
        &ops,
        &mut batch,
        seq_len as u32,
        d_model as u32,
        ff_dim as u32,
    )
    .expect("scratch");
    let pos_v = ops
        .scratch(&mut batch, Elem::F32, pos_emb.len() as u64)
        .expect("pos");
    dev.write(&sc.x_a.buf, sc.x_a.offset, &host::encode_f32(Elem::F32, &x))
        .expect("write x");
    dev.write(
        &pos_v.buf,
        pos_v.offset,
        &host::encode_f32(Elem::F32, &pos_emb),
    )
    .expect("write pos");

    conformer_layer_metal(
        &ops,
        &pipes,
        &mut batch,
        &l_gpu,
        &pos_v,
        seq_len as u32,
        d_model as u32,
        n_heads as u32,
        ff_dim as u32,
        conv_k as u32,
        &sc,
    )
    .expect("gpu layer");
    let ticket = dev.commit(batch);
    dev.wait(ticket).expect("wait");

    let mut raw = vec![0u8; want.len() * 4];
    dev.read(&sc.x_a.buf, sc.x_a.offset, &mut raw)
        .expect("read");
    let got = host::decode_f32(Elem::F32, &raw);

    let max_diff = want
        .iter()
        .zip(got.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "Conformer layer (d={d_model}, h={n_heads}, T={seq_len}) CPU vs Metal max_diff = {max_diff}"
    );
}

#[test]
fn synthetic_1layer_conformer_cpu_vs_metal_small_and_128_head_dim() {
    // Tests both head_dim=16 (EPL=1) and head_dim=128 (EPL=4, matching Parakeet-TDT).
    run_conformer_layer_parity(32, 2, 11);
    run_conformer_layer_parity(256, 2, 9);
}

#[test]
fn synthetic_pack_admit_bill_load_and_transcribe() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let vocab: Vec<String> = vec!["<unk>".into(), "▁hello".into(), "▁world".into(), ".".into()];
    let cfg_json = serde_json::json!({
        "sample_rate": 16000,
        "preprocessor": {
            "sample_rate": 16000,
            "normalize": "per_feature",
            "window_size": 0.025,
            "window_stride": 0.01,
            "window": "hann",
            "features": 32,
            "n_fft": 512,
            "log": true
        },
        "encoder": {
            "feat_in": 32,
            "n_layers": 1,
            "d_model": 32,
            "use_bias": false,
            "subsampling": "dw_striding",
            "subsampling_factor": 8,
            "subsampling_conv_channels": 8,
            "ff_expansion_factor": 2,
            "self_attention_model": "rel_pos",
            "n_heads": 2,
            "xscaling": false,
            "untie_biases": true,
            "pos_emb_max_len": 500,
            "conv_kernel_size": 9,
            "conv_norm_type": "batch_norm"
        },
        "decoder": {
            "blank_as_pad": true,
            "prednet": { "pred_hidden": 16, "pred_rnn_layers": 2 },
            "vocab_size": 4
        },
        "joint": {
            "jointnet": {
                "joint_hidden": 16,
                "activation": "relu",
                "encoder_hidden": 32,
                "pred_hidden": 16
            },
            "num_extra_outputs": 5,
            "num_classes": 4,
            "vocabulary": vocab
        },
        "decoding": {
            "strategy": "greedy_batch",
            "model_type": "tdt",
            "durations": [0, 1, 2, 3, 4],
            "greedy": { "max_symbols": 10 }
        }
    });
    std::fs::write(tmp.path().join("config.json"), cfg_json.to_string()).expect("write config");
    let cfg = ParakeetConfig::from_dir(tmp.path()).expect("parse config");

    // Materialize all expected F32 tensors cleanly.
    let specs = expected_tensors(&cfg);
    let mut payloads: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(specs.len());
    for (idx, sp) in specs.iter().enumerate() {
        let elems: usize = sp.shape.iter().product::<u64>() as usize;
        let vals: Vec<f32> = if sp.name.ends_with("running_var")
            || sp.name.ends_with(".weight") && sp.name.contains("norm_")
        {
            vec![1.0_f32; elems]
        } else if sp.name == "joint.joint_net.2.bias" {
            // Bias blank (id=4) and dur=1 (idx=6) high so greedy decode cleanly finishes.
            let mut b = vec![-2.0_f32; elems];
            b[4] = 5.0;
            b[6] = 5.0;
            b
        } else {
            det_vec(elems, (idx as u32) + 1, 0.05)
        };
        payloads.push((
            sp.name.clone(),
            sp.shape.clone(),
            host::encode_f32(Elem::F32, &vals),
        ));
    }
    let shard_specs: Vec<TensorSpec<'_>> = payloads
        .iter()
        .map(|(n, s, b)| (n.as_str(), "F32", s.as_slice(), b.as_slice()))
        .collect();
    write_shard(&tmp.path().join("model.safetensors"), &shard_specs, &[]);

    let report = admit_dir(tmp.path()).expect("admit_dir");
    assert_eq!(
        report.status,
        AdmitStatus::Admitted,
        "reasons: {:?}",
        report.reasons
    );
    assert_eq!(report.tensor_count, 53); // 25 + 28 * 1

    let (_, bill) = bill_dir(tmp.path(), ParakeetBillParams::default()).expect("bill_dir");
    assert!(bill.total_bytes > bill.weights_bytes);

    let dev = Arc::new(gpu_rt::metal().expect("Metal device"));
    let engine = ParakeetTdtEngine::load_bf16(tmp.path(), dev).expect("load_bf16");
    let audio: Vec<f32> = (0..8000)
        .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 300.0 * (i as f32) / 16000.0).sin())
        .collect();
    let res = engine.transcribe_16k(&audio).expect("transcribe_16k");
    assert!(res.enc_frames >= 1);
    assert_eq!(res.token_ids.len(), res.timestamps_sec.len());
}

fn build_synthetic_pack_for_vocab(
    dir: &std::path::Path,
    vocab: Vec<String>,
    emit_token_id: Option<usize>,
) -> ParakeetConfig {
    let vocab_size = vocab.len();
    let cfg_json = serde_json::json!({
        "sample_rate": 16000,
        "preprocessor": {
            "sample_rate": 16000,
            "normalize": "per_feature",
            "window_size": 0.025,
            "window_stride": 0.01,
            "window": "hann",
            "features": 32,
            "n_fft": 512,
            "log": true
        },
        "encoder": {
            "feat_in": 32,
            "n_layers": 1,
            "d_model": 32,
            "use_bias": false,
            "subsampling": "dw_striding",
            "subsampling_factor": 8,
            "subsampling_conv_channels": 8,
            "ff_expansion_factor": 2,
            "self_attention_model": "rel_pos",
            "n_heads": 2,
            "xscaling": false,
            "untie_biases": true,
            "pos_emb_max_len": 500,
            "conv_kernel_size": 9,
            "conv_norm_type": "batch_norm"
        },
        "decoder": {
            "blank_as_pad": true,
            "prednet": { "pred_hidden": 16, "pred_rnn_layers": 2 },
            "vocab_size": vocab_size
        },
        "joint": {
            "jointnet": {
                "joint_hidden": 16,
                "activation": "relu",
                "encoder_hidden": 32,
                "pred_hidden": 16
            },
            "num_extra_outputs": 5,
            "num_classes": vocab_size,
            "vocabulary": vocab
        },
        "decoding": {
            "strategy": "greedy_batch",
            "model_type": "tdt",
            "durations": [0, 1, 2, 3, 4],
            "greedy": { "max_symbols": 10 }
        }
    });
    std::fs::write(dir.join("config.json"), cfg_json.to_string()).expect("write config");
    let cfg = ParakeetConfig::from_dir(dir).expect("parse config");

    let specs = expected_tensors(&cfg);
    let mut payloads: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::with_capacity(specs.len());
    for (idx, sp) in specs.iter().enumerate() {
        let elems: usize = sp.shape.iter().product::<u64>() as usize;
        let vals: Vec<f32> = if sp.name.ends_with("running_var")
            || (sp.name.ends_with(".weight") && sp.name.contains("norm_"))
        {
            vec![1.0_f32; elems]
        } else if sp.name == "joint.joint_net.2.weight" {
            // Keep joint_net.2 linear contribution zero when forcing a deterministic token ID.
            if emit_token_id.is_some() {
                vec![0.0_f32; elems]
            } else {
                det_vec(elems, (idx as u32) + 1, 0.02)
            }
        } else if sp.name == "joint.joint_net.2.bias" {
            let mut b = vec![-2.0_f32; elems];
            let target_tok = emit_token_id.unwrap_or(cfg.blank_id());
            b[target_tok] = 5.0;
            // Duration index 1 -> dur = 1 frame advance.
            b[cfg.blank_id() + 1 + 1] = 5.0;
            b
        } else {
            det_vec(elems, (idx as u32) + 1, 0.05)
        };
        payloads.push((
            sp.name.clone(),
            sp.shape.clone(),
            host::encode_f32(Elem::F32, &vals),
        ));
    }
    let shard_specs: Vec<TensorSpec<'_>> = payloads
        .iter()
        .map(|(n, s, b)| (n.as_str(), "F32", s.as_slice(), b.as_slice()))
        .collect();
    write_shard(&dir.join("model.safetensors"), &shard_specs, &[]);
    cfg
}

#[test]
fn synthetic_v2_and_v3_multi_vocab_admit_bill_and_transcribe() {
    let dev = Arc::new(gpu_rt::metal().expect("Metal device"));
    let audio: Vec<f32> = (0..6400)
        .map(|i| 0.1 * (2.0 * std::f32::consts::PI * 300.0 * (i as f32) / 16000.0).sin())
        .collect();

    let mut bills = Vec::new();
    for (vocab_size, emit_tok) in [(1024usize, 777usize), (8192usize, 7883usize)] {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mut vocab: Vec<String> = (0..vocab_size).map(|i| format!("▁tok{i}")).collect();
        vocab[0] = "<unk>".into();
        vocab[1] = "<|nospeech|>".into();
        vocab[2] = "<pad>".into();
        vocab[3] = "<|en|>".into();
        vocab[emit_tok] = "▁hello".into();

        let cfg = build_synthetic_pack_for_vocab(tmp.path(), vocab, Some(emit_tok));
        assert_eq!(cfg.vocab_size(), vocab_size);
        assert_eq!(cfg.blank_id(), vocab_size);
        assert_eq!(cfg.embed_rows(), vocab_size + 1);
        assert_eq!(cfg.joint_output_dim(), vocab_size + 6);

        let report = admit_dir(tmp.path()).expect("admit_dir");
        assert_eq!(
            report.status,
            AdmitStatus::Admitted,
            "vocab={vocab_size} reasons: {:?}",
            report.reasons
        );
        assert_eq!(report.tensor_count, 53);

        let (_, bill) = bill_dir(tmp.path(), ParakeetBillParams::default()).expect("bill_dir");
        bills.push(bill);

        let engine = ParakeetTdtEngine::load_bf16(tmp.path(), Arc::clone(&dev)).expect("load_bf16");
        let res = engine.transcribe_16k(&audio).expect("transcribe_16k");
        assert!(res.enc_frames >= 1);
        assert_eq!(res.token_ids.len(), res.enc_frames);
        assert!(res.token_ids.iter().all(|&id| id == emit_tok));
        let want_text = vec!["hello"; res.enc_frames].join(" ");
        assert_eq!(res.text, want_text);
    }

    // Device weights depend only on encoder + joint.enc (identical across v2 & v3), while host
    // weights grow by exact BF16 delta of embed + joint_net.2.{weight,bias}.
    let (bill_v2, bill_v3) = (bills[0], bills[1]);
    assert_eq!(bill_v2.device_weights_bytes, bill_v3.device_weights_bytes);
    let dv = 8192u64 - 1024u64;
    let expected_host_delta =
        2 * (dv * 16 /* embed */ + dv * 16 /* joint_net.2.w */ + dv/* bias */);
    assert_eq!(
        bill_v3.host_weights_bytes - bill_v2.host_weights_bytes,
        expected_host_delta
    );
}
