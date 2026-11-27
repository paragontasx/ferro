//! The model at Inkling 2 Mini's real widths, on synthetic weights (GPU only, no twin): hidden 2304,
//! 24 query / 8 key heads of 128, `d_rel` 16, relative extent and window 1,024, gate rank 64, experts of 1,152 at mixed
//! T4/T8 HR-NAX with top 8, attention linears and head at T8. Eight layers with the real loop's shape (a two-block core
//! run three times, a bank of one block, full layers last in their block), so 16 visits. It checks the shape plumbing
//! the tiny fixture cannot (D > 256 per threadgroup, 3 query heads per key head, 32 dynamic taps, 8 routed slots) and
//! the row rules at these widths: rows byte-equal to one at a time, chunks byte-equal, finite logits.

#![cfg(target_os = "macos")]

mod modelkit;

use std::sync::OnceLock;

use gpu_rt::Elem;
use hrnax_format::Tier;
use model_common::source::PlainTensor;
use model_inkling2::moe::Experts;
use model_inkling2::{Model, ModelOpts, TextConfig};
use modelkit::*;
use safetensors_mmap::Dtype;

const D: usize = 2304;
const VOCAB: usize = 1024;
const EXPERTS: usize = 12;

fn cfg() -> TextConfig {
    let mut tc = meta()["config"]["text_config"].clone();
    for (k, v) in [
        ("hidden_size", 2304),
        ("vocab_size", VOCAB as i64),
        ("unpadded_vocab_size", 1000),
        ("num_attention_heads", 24),
        ("num_key_value_heads", 8),
        ("head_dim", 128),
        ("swa_num_attention_heads", 24),
        ("swa_num_key_value_heads", 8),
        ("swa_head_dim", 128),
        ("sliding_window_size", 1024),
        ("d_rel", 16),
        ("rel_extent", 1024),
        ("n_routed_experts", EXPERTS as i64),
        ("num_experts_per_tok", 8),
        ("intermediate_size", 1152),
        ("log_scaling_n_floor", 8192),
    ] {
        tc[k] = serde_json::json!(v);
    }
    for (k, v) in [
        ("qk_l2_clip_threshold", 22.627),
        ("rel_l2_clip_threshold", 8.0),
        ("mlp_gate_softcap", 4.0),
        ("mlp_up_softcap", 25.0),
        ("route_scale", 8.0),
        ("final_logit_softcapping", 30.0),
    ] {
        tc[k] = serde_json::json!(v);
    }
    tc["loop_config"]["gate_rank"] = serde_json::json!(64);
    TextConfig::from_json(&tc).unwrap()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vals(&mut self, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..n).map(|_| offset + scale * self.next()).collect()
    }
}

fn put(src: &mut MapSource, name: &str, dtype: Dtype, shape: &[usize], vals: Vec<f32>) {
    let shape: Vec<u64> = shape.iter().map(|&s| s as u64).collect();
    src.plains
        .insert(name.into(), PlainTensor::from_f32(dtype, &shape, &vals));
}

fn source(c: &TextConfig) -> &'static MapSource {
    static S: OnceLock<MapSource> = OnceLock::new();
    S.get_or_init(|| {
        let mut s = MapSource::default();
        let mut r = Rng(0x1234_5678_9abc_def1);
        let inv = |n: usize| 1.0 / (n as f32).sqrt();
        let bf = Dtype::BF16;
        put(
            &mut s,
            "model.llm.embed.weight",
            bf,
            &[VOCAB, D],
            r.vals(VOCAB * D, 1.0, 0.0),
        );
        put(
            &mut s,
            "model.llm.embed_norm.weight",
            bf,
            &[D],
            r.vals(D, 0.2, 1.0),
        );
        put(
            &mut s,
            "model.llm.norm.weight",
            bf,
            &[D],
            r.vals(D, 0.2, 1.0),
        );
        put(
            &mut s,
            "model.llm.attn_res.output_query",
            Dtype::F32,
            &[D],
            r.vals(D, 0.5, 0.0),
        );
        let nc = c.core_end - c.core_start;
        for n in [
            "middle_cycle_cross_pass_queries",
            "middle_cycle_cross_pass_kv_queries",
        ] {
            put(
                &mut s,
                &format!("model.llm.{n}"),
                Dtype::F32,
                &[2 * nc, D],
                r.vals(2 * nc * D, 0.5, 0.0),
            );
        }
        s.hrnax_linears.insert(
            "model.llm.unembed".into(),
            hrnax_lin(1, D as u32, VOCAB as u32, Tier::T8),
        );
        let mut seed = 100u64;
        // Experts are shared across layers (the bytes do not matter here, only the shapes and T4/T8 tiers).
        let bank_t4 = hrnax_bank(200, EXPERTS as u32, D as u32, 1152, Tier::T4);
        let bank_t8 = hrnax_bank(201, EXPERTS as u32, D as u32, 1152, Tier::T8);
        for l in 0..c.layers {
            let p = format!("model.llm.layers.{l}.");
            let sliding = c.sliding(l);
            for (n, i, o) in [
                ("wq_du", D, 3072),
                ("wk_dv", D, 1024),
                ("wv_dv", D, 1024),
                ("wr_du", D, 384),
                ("wo_ud", 3072, D),
                ("gate_attn", D, 3072),
            ] {
                seed += 1;
                s.hrnax_linears.insert(
                    format!("{p}attn.{n}"),
                    hrnax_lin(seed, i as u32, o as u32, Tier::T8),
                );
            }
            put(
                &mut s,
                &format!("{p}attn.attn_sink_proj.weight"),
                bf,
                &[24, D],
                r.vals(24 * D, inv(D), 0.0),
            );
            put(
                &mut s,
                &format!("{p}attn.q_l2_clip.scale"),
                bf,
                &[24, 128],
                r.vals(24 * 128, 0.5, 1.5),
            );
            put(
                &mut s,
                &format!("{p}attn.rel_l2_clip.scale"),
                bf,
                &[24, 16],
                r.vals(24 * 16, 0.5, 1.5),
            );
            put(
                &mut s,
                &format!("{p}attn.rel_logits_proj.proj"),
                bf,
                &[16, 1024],
                r.vals(16 * 1024, 0.3, 0.0),
            );
            for cn in ["k", "v"] {
                if sliding {
                    put(
                        &mut s,
                        &format!("{p}attn.{cn}_sconv.weight"),
                        bf,
                        &[1024, 1, 4],
                        r.vals(4096, 0.5, 0.0),
                    );
                } else {
                    put(
                        &mut s,
                        &format!("{p}attn.{cn}_sconv.static_w"),
                        bf,
                        &[4, 1024],
                        r.vals(4096, 0.5, 0.0),
                    );
                    put(
                        &mut s,
                        &format!("{p}attn.{cn}_sconv.weight_proj"),
                        bf,
                        &[32, D],
                        r.vals(32 * D, inv(D), 0.0),
                    );
                }
            }
            if sliding {
                put(
                    &mut s,
                    &format!("{p}attn_norm.weight"),
                    bf,
                    &[D],
                    r.vals(D, 0.2, 1.0),
                );
            } else {
                for cn in ["q", "k", "v"] {
                    put(
                        &mut s,
                        &format!("{p}{cn}_input_norm.weight"),
                        bf,
                        &[D],
                        r.vals(D, 0.2, 1.0),
                    );
                }
            }
            for n in ["attn_sconv", "mlp_sconv"] {
                put(
                    &mut s,
                    &format!("{p}{n}.weight"),
                    bf,
                    &[D, 1, 4],
                    r.vals(4 * D, 0.5, 0.0),
                );
            }
            put(
                &mut s,
                &format!("{p}mlp_norm.weight"),
                bf,
                &[D],
                r.vals(D, 0.2, 1.0),
            );
            put(
                &mut s,
                &format!("{p}mlp.gate.weight"),
                bf,
                &[EXPERTS, D],
                r.vals(EXPERTS * D, inv(D), 0.0),
            );
            put(
                &mut s,
                &format!("{p}mlp.gate.bias"),
                Dtype::F32,
                &[EXPERTS],
                r.vals(EXPERTS, 0.1, 0.0),
            );
            s.hrnax_banks.insert(
                format!("{p}mlp.experts"),
                if l % 4 == 3 {
                    bank_t8.clone()
                } else {
                    bank_t4.clone()
                },
            );
            if c.in_core(l) {
                for cn in ["attn", "k", "v", "mlp"] {
                    let q = format!("{p}controllers.{cn}.");
                    put(
                        &mut s,
                        &format!("{q}down_weight"),
                        bf,
                        &[64, 2 * D],
                        r.vals(128 * D, inv(2 * D), 0.0),
                    );
                    put(
                        &mut s,
                        &format!("{q}forget_weight"),
                        bf,
                        &[D, 64],
                        r.vals(64 * D, 0.125, 0.0),
                    );
                    put(
                        &mut s,
                        &format!("{q}gain_weight"),
                        bf,
                        &[D, 64],
                        r.vals(64 * D, 0.125, 0.0),
                    );
                }
            }
            if l > 0 {
                let n = format!("model.llm.attn_res.attn_queries.{}", l - 1);
                if sliding {
                    put(&mut s, &n, Dtype::F32, &[D], r.vals(D, 0.5, 0.0));
                } else {
                    put(&mut s, &n, Dtype::F32, &[3, D], r.vals(3 * D, 0.5, 0.0));
                }
            }
            put(
                &mut s,
                &format!("model.llm.attn_res.mlp_queries.{l}"),
                Dtype::F32,
                &[D],
                r.vals(D, 0.5, 0.0),
            );
        }
        s
    })
}

fn model() -> Model<B> {
    let c = cfg();
    Model::load(c.clone(), source(&c), cx(), ModelOpts::default()).unwrap()
}

#[test]
fn real_widths_rows_chunks_and_finite_logits() {
    let m = model();
    assert!(
        m.layers
            .iter()
            .all(|l| matches!(l.moe.experts, Experts::Hrnax(_)))
    );
    assert!(m.head.is_hrnax());
    let v = m.cfg.unpadded_vocab;
    let prompt = ids(31, 37, v);
    let tail = ids(32, 8, v);

    let mut a = m.new_slot(128).unwrap();
    let pa = prefill_rows(&m, &mut a, &prompt, 37);
    let da = decode_rows(&m, &mut a, &tail, 1);
    for r in pa.iter().chain(&da) {
        let f = gpu_rt::elem::host::decode_f32(Elem::F32, r);
        assert_eq!(f.len(), 1000);
        assert!(f.iter().all(|x| x.is_finite() && x.abs() <= 30.0));
    }

    let mut b = m.new_slot(128).unwrap();
    let pb = prefill_rows(&m, &mut b, &prompt, 16);
    assert!(pb == pa, "chunks of 16 vs one chunk: logits bytes");
    let db = decode_rows(&m, &mut b, &tail, 8);
    assert!(db == da, "a step of 8 rows vs 8 steps: logits bytes");
    assert_eq!(first_diff(&snapshot(&a), &snapshot(&b)), None, "state");
}

/// Launches of one decode row and of its commit at the real widths, per kernel family and per visit (for T21; the
/// handoff lists them). Counts only; asserts the forward stays under a ceiling so a regression is seen.
#[test]
fn launches_per_visit_of_a_decode_row() {
    let c = cfg();
    let cxf = fresh_cx();
    let m = Model::load(c.clone(), source(&c), cxf.clone(), ModelOpts::default()).unwrap();
    let mut s = m.new_slot(64).unwrap();
    prefill_rows(&m, &mut s, &ids(41, 5, 1000), 5);
    let take = |cx: &model_common::Cx<B>| {
        let mut all = cx.hrnax().unwrap().take_launches();
        for (k, v) in cx
            .ops
            .take_launches()
            .into_iter()
            .chain(cx.mk.take_launches())
        {
            *all.entry(k).or_default() += v;
        }
        all
    };
    take(&cxf);
    m.step(&mut s, &model_inkling2::Input::text(&[7]), None)
        .unwrap();
    let fwd = take(&cxf);
    m.commit(&mut s, 1).unwrap();
    let commit = take(&cxf);
    let visits = m.visits.len() as u64;
    let total: u64 = fwd.values().sum();
    let ctotal: u64 = commit.values().sum();
    eprintln!(
        "decode row: {total} launches in the forward ({:.1} per visit over {visits} visits), {ctotal} in the commit",
        total as f64 / visits as f64
    );
    for (k, v) in &fwd {
        eprintln!("  {k}: {v}");
    }
    assert!(total as f64 / (visits as f64) < 80.0, "{total} launches");
}

/// Checkpoint test at the real window (1,024; rings of 1,032 rows): a checkpoint restored after the context went on
/// past it (60 other prompt tokens, then decode rows, overwriting ring rows the checkpoint's window still needs) gives
/// the logits and state bytes of a cold prefill, then the same decode rows; at 16 and at 8 bits.
#[test]
fn a_checkpoint_restored_across_the_1024_window_equals_cold() {
    use gpu_rt::Backend;
    use model_inkling2::ckpt::{Ckpts, Policy};
    let c = cfg();
    for kv in [Elem::BF16, Elem::U8] {
        let m = Model::load(
            c.clone(),
            source(&c),
            cx(),
            ModelOpts {
                kv,
                ..ModelOpts::default()
            },
        )
        .unwrap();
        let v = m.cfg.unpadded_vocab;
        let p = ids(91, 1100, v);
        let other = ids(92, 60, v);
        let tail = ids(93, 6, v);
        let b = m.cx.backend().clone();

        let mut cold = m.new_slot(1200).unwrap();
        let want = prefill_rows(&m, &mut cold, &p, 512);
        let want_dec = decode_rows(&m, &mut cold, &tail, 1);
        let want_state = snapshot(&cold);

        let mut s = m.new_slot(1200).unwrap();
        let mut ck = Ckpts::new(
            b.as_ref(),
            &s.store,
            Policy {
                grid: 1040,
                keep: 2,
            },
        )
        .unwrap();
        prefill_rows(&m, &mut s, &p[..1040], 512);
        let mut batch = b.begin();
        assert!(ck.save(&m.kit, &mut batch, &s.store).unwrap());
        b.wait(b.commit(batch)).unwrap();
        prefill_rows(&m, &mut s, &other, 60);
        decode_rows(&m, &mut s, &tail, 3);
        let mut batch = b.begin();
        ck.at(1040)
            .unwrap()
            .restore(&m.kit, &mut batch, &mut s.store)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let got = prefill_rows(&m, &mut s, &p[1040..], 512);
        assert!(got[..] == want[1040..], "{kv:?}: logits after the restore");
        let got_dec = decode_rows(&m, &mut s, &tail, 1);
        assert!(got_dec == want_dec, "{kv:?}: decode rows after the restore");
        assert_eq!(
            first_diff(&snapshot(&s), &want_state),
            None,
            "{kv:?}: state"
        );
    }
}
