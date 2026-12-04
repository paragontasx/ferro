//! The whole text model on the GPU against the FP64 twin on the tiny fixture, plus the row rules:
//! decode rows byte-equal to one at a time, prefill chunks byte-equal however split, state after N
//! decode steps vs one prefill of N, and tentative rows then commit of `a` = `a` plain steps.

#![cfg(target_os = "macos")]

mod modelkit;

use gpu_rt::Elem;
use model_inkling2::looprun::schedule;
use model_inkling2::{BatchSlotIn, Input, Logits, RowPatch, Taps, TextConfig, VerifyTree};
use modelkit::*;

/// GPU (F32 stream and store) vs the FP64 twin, every recorded module output of every visit: T6's attention bar (1e-5)
/// with room for the 15 visits a late visit carries (measured 9.8e-6 at `v15.self_attn.o_proj`).
const VISIT_BAR: f64 = 3e-5;
/// The logits, plain fixture, F32 store: §11's twin bar.
const LOGITS_BAR: f64 = 1e-4;
/// The served BF16 store against the twin: K/V rounded to BF16 (2^-9 relative) move the stream.
const BF16_BAR: f64 = 2e-2;
/// State after N decode steps vs one prefill of N.
const PHASE_BAR: f64 = 1e-2;

/// An expert choice the GPU makes differently from the twin, on a row no earlier flip reaches, must be a near tie: the
/// twin's margin between its k-th and (k+1)-th selection score under this. Values are compared on the rows before the
/// first flip (a flip legitimately sends the rows from it on elsewhere).
const TIE: f64 = 2e-2;

const NAMES: [&str; 9] = [
    "x",
    "kv.k",
    "kv.v",
    "self_attn.o_proj",
    "post_attention_convolution",
    "r",
    "mlp",
    "post_mlp_convolution",
    "out",
];

/// One GPU run against the twin.
struct Cmp {
    /// Worst relative RMS over every visit key on the compared rows, and where.
    worst: f64,
    at: String,
    /// Logits relative RMS on the compared rows.
    logits: f64,
    /// Rows compared (all, or those before the first expert flip).
    rows: usize,
    flips: usize,
    /// Visits before the first flip, and the worst visit key on every row of those.
    clean_visits: usize,
    clean_worst: f64,
}

/// Every view recorded under `name`, concatenated in order (a prefill records once, decode once per step).
fn gathered(tr: &model_common::Trace<B>, name: &str) -> Vec<u8> {
    tr.views
        .iter()
        .filter(|(n, _)| n == name)
        .flat_map(|(_, v)| read_bytes(v))
        .collect()
}

/// The twin's selection margin at `row` of visit `v` (from its `post_attention_layernorm`).
fn margin(t: &Tiny, tt: &model_inkling2::twin::Trace, v: usize, row: usize) -> f64 {
    let (d, e, k) = (t.cfg.hidden, t.cfg.experts, t.cfg.topk);
    let hn = tt.get(&format!("v{v}.post_attention_layernorm")).unwrap();
    let h: Vec<f64> = hn[row * d..(row + 1) * d]
        .iter()
        .map(|&x| f64::from(x))
        .collect();
    let w = &t.weights.layers[t.cfg.visits()[v]];
    let mut sel: Vec<f64> = (0..e)
        .map(|j| {
            let z: f64 = w.router.row(j).iter().zip(&h).map(|(a, b)| a * b).sum();
            1.0 / (1.0 + (-z).exp()) + w.router_bias[j]
        })
        .collect();
    sel.sort_by(|a, b| b.total_cmp(a));
    sel[k - 1] - sel[k]
}

/// The GPU over `ids` (one prefill chunk, or token by token) with tracing, against the twin run the same way.
fn traced(t: &Tiny, ids: &[u32], kv: Elem, decode: bool) -> Cmp {
    let n = ids.len();
    let cx = fresh_cx();
    let m = t.model(cx.clone(), kv);
    let mut slot = m.new_slot(64).unwrap();
    cx.start_trace();
    let logits: Vec<u8> = if decode {
        decode_rows(&m, &mut slot, ids, 1).concat()
    } else {
        prefill_rows(&m, &mut slot, ids, n).concat()
    };
    let tr = cx.take_trace().unwrap();
    let (tt, tl, _) = t.twin_run(ids, if decode { 1 } else { n });
    let k = t.cfg.topk;
    let visits = t.cfg.visits().len();
    // Expert choices: equal, or a near tie; the first flip's row ends the compared rows.
    let mut rows = n;
    let mut flips = 0;
    let mut clean_visits = visits;
    for v in 0..visits {
        let gi = gpu_rt::elem::host::bytes_u32(&gathered(&tr, &format!("v{v}.mlp.gate.idx")));
        let want = tt.get(&format!("v{v}.mlp.gate.idx")).unwrap();
        for row in 0..n {
            let mut g = gi[row * k..(row + 1) * k].to_vec();
            g.sort_unstable();
            let w: Vec<u32> = want[row * k..(row + 1) * k]
                .iter()
                .map(|&x| x as u32)
                .collect();
            // A row at or after an earlier flip's row is downstream of it (causal rows, ordered visits).
            if g != w && row < rows {
                let mg = margin(t, &tt, v, row);
                eprintln!(
                    "  v{v} row {row}: experts {g:?} vs the twin's {w:?}, twin margin {mg:.3e}"
                );
                assert!(
                    mg <= TIE,
                    "v{v} row {row}: a flip at margin {mg:.3e} is not a tie"
                );
                flips += 1;
                rows = rows.min(row);
                clean_visits = clean_visits.min(v);
            }
        }
    }
    let cut = |v: &[f32], total: usize| -> Vec<f32> { v[..v.len() / total * rows].to_vec() };
    let (mut worst, mut at) = (0.0f64, String::new());
    if rows > 0 {
        for v in 0..visits {
            for name in NAMES {
                let key = format!("v{v}.{name}");
                let got = gpu_rt::elem::host::decode_f32(Elem::F32, &gathered(&tr, &key));
                let want = tt.get(&key).unwrap();
                let r = rel_rms(&cut(&got, n), &cut(want, n));
                if r >= worst {
                    (worst, at) = (r, key);
                }
            }
        }
    }
    let mut clean_worst = 0.0f64;
    for v in 0..clean_visits {
        for name in NAMES {
            let key = format!("v{v}.{name}");
            let got = gpu_rt::elem::host::decode_f32(Elem::F32, &gathered(&tr, &key));
            clean_worst = clean_worst.max(rel_rms(&got, tt.get(&key).unwrap()));
        }
    }
    let got = gpu_rt::elem::host::decode_f32(Elem::F32, &logits);
    let want: Vec<f32> = tl.iter().flatten().map(|&v| v as f32).collect();
    let lr = if rows > 0 {
        rel_rms(&cut(&got, n), &cut(&want, n))
    } else {
        0.0
    };
    Cmp {
        worst,
        at,
        logits: lr,
        rows,
        flips,
        clean_visits,
        clean_worst,
    }
}

fn show(what: &str, c: &Cmp) {
    eprintln!(
        "{what}: {} rows compared, {} near-tie flips; worst visit key {:.3e} at {}; logits {:.3e}; \
         every row of the {} visits before a flip {:.3e}",
        c.rows, c.flips, c.worst, c.at, c.logits, c.clean_visits, c.clean_worst
    );
}

#[test]
fn schedule_of_inkling2_mini_is_48_visits() {
    let text: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/data/inkling2_config.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let cfg = TextConfig::from_json(&text["text_config"]).unwrap();
    let s = schedule(&cfg);
    assert_eq!(s.len(), 48);
    let layers: Vec<usize> = s.iter().map(|v| v.layer).collect();
    let mut want: Vec<usize> = (0..6).collect();
    for _ in 0..3 {
        want.extend(6..18);
    }
    want.extend(18..24);
    assert_eq!(layers, want);
    let full: Vec<usize> = s
        .iter()
        .filter(|v| !cfg.sliding(v.layer))
        .map(|v| v.index)
        .collect();
    assert_eq!(full, vec![5, 11, 17, 23, 29, 35, 41, 47]);
    let msgs: Vec<usize> = s.iter().filter(|v| v.messages()).map(|v| v.index).collect();
    assert_eq!(msgs, (18..42).collect::<Vec<_>>());
}

#[test]
fn plain_fixture_matches_the_twin_per_visit_prefill_and_decode() {
    let t = tiny(Kind::Plain);
    for p in ["a", "b"] {
        for decode in [false, true] {
            let c = traced(t, &t.prompts[p], Elem::F32, decode);
            show(&format!("plain {p} decode={decode}"), &c);
            assert_eq!(c.flips, 0, "{p}: the plain fixture flips no expert");
            assert!(c.worst <= VISIT_BAR, "{p}: {} at {:.3e}", c.at, c.worst);
            assert!(c.logits <= LOGITS_BAR, "{p}: logits {:.3e}", c.logits);
        }
    }
}

/// The served BF16 store. K/V rounded to BF16 move the tiny random model's routing over its near ties within a few
/// visits, so the comparison is on every row of the visits before the first flip (at least one sliding and one full
/// visit), every flip a near tie.
#[test]
fn served_bf16_store_stays_near_the_twin() {
    let t = tiny(Kind::Plain);
    for p in ["a", "b"] {
        for decode in [false, true] {
            let c = traced(t, &t.prompts[p], Elem::BF16, decode);
            show(&format!("bf16 store {p} decode={decode}"), &c);
            assert!(c.clean_visits >= 2, "{p}: a flip in the first two visits");
            assert!(c.clean_worst <= BF16_BAR, "{p}: {:.3e}", c.clean_worst);
        }
    }
}

/// 1–8 decode rows in one step give the bytes of one row at a time: logits and state.
#[test]
fn decode_rows_byte_equal_one_at_a_time() {
    let kind = Kind::Plain;
    let t = tiny(kind);
    let m = t.model(cx(), Elem::BF16);
    let prompt = ids(1, 11, t.cfg.unpadded_vocab);
    let tail = ids(2, 8, t.cfg.unpadded_vocab);
    let mut one = m.new_slot(64).unwrap();
    prefill_rows(&m, &mut one, &prompt, 64);
    let want = decode_rows(&m, &mut one, &tail, 1);
    let want_state = snapshot(&one);
    for n in 2..=8usize {
        let mut s = m.new_slot(64).unwrap();
        prefill_rows(&m, &mut s, &prompt, 64);
        let got = decode_rows(&m, &mut s, &tail, n);
        assert_eq!(got, want, "{kind:?}: steps of {n} rows: logits bytes");
        assert_eq!(
            first_diff(&snapshot(&s), &want_state),
            None,
            "{kind:?}: steps of {n} rows: state"
        );
    }
}

/// A prefill split into chunks of any size gives the bytes of one chunk: logits of every row and state.
#[test]
fn prefill_chunks_byte_equal_however_split() {
    let kind = Kind::Plain;
    let t = tiny(kind);
    let m = t.model(cx(), Elem::BF16);
    let p = ids(3, 40, t.cfg.unpadded_vocab);
    let mut a = m.new_slot(64).unwrap();
    let want = prefill_rows(&m, &mut a, &p, 40);
    let want_state = snapshot(&a);
    // `Logits::Last` is the last row of `All`.
    let mut l = m.new_slot(64).unwrap();
    let last = m
        .prefill(&mut l, &Input::text(&p), Logits::Last, None)
        .unwrap()
        .unwrap();
    assert_eq!(
        &read_bytes(&last),
        want.last().unwrap(),
        "{kind:?}: last row"
    );
    for chunk in [1usize, 5, 16, 33] {
        let mut s = m.new_slot(64).unwrap();
        let got = prefill_rows(&m, &mut s, &p, chunk);
        assert_eq!(got, want, "{kind:?}: chunks of {chunk}: logits bytes");
        assert_eq!(
            first_diff(&snapshot(&s), &want_state),
            None,
            "{kind:?}: chunks of {chunk}: state"
        );
    }
}

/// A 2,048-row chunk and four of 512 give the same logits and state bytes.
#[test]
fn prefill_2048_rows_equals_four_chunks_of_512() {
    let t = tiny(Kind::Plain);
    let m = t.model(cx(), Elem::BF16);
    let p = ids(4, 2048, t.cfg.unpadded_vocab);
    let mut a = m.new_slot(2048).unwrap();
    let want = prefill_rows(&m, &mut a, &p, 2048);
    let mut s = m.new_slot(2048).unwrap();
    let got = prefill_rows(&m, &mut s, &p, 512);
    assert!(got == want, "2,048 vs 4 × 512: logits bytes differ");
    assert_eq!(first_diff(&snapshot(&s), &snapshot(&a)), None, "state");
}

/// State after N decode steps vs one prefill of N: with every linear plain (one kernel in both phases)
/// the bytes are equal.
#[test]
fn decode_steps_vs_one_prefill_within_the_phase_rule() {
    let kind = Kind::Plain;
    let t = tiny(kind);
    let m = t.model(cx(), Elem::F32);
    let p = ids(5, 19, t.cfg.unpadded_vocab);
    let mut a = m.new_slot(64).unwrap();
    let lp = prefill_rows(&m, &mut a, &p, 19);
    let mut b = m.new_slot(64).unwrap();
    let ld = decode_rows(&m, &mut b, &p, 1);
    let (sa, sb) = (snapshot(&a), snapshot(&b));
    let mut worst = (0.0f64, String::new());
    for ((name, x), (_, y)) in sa.iter().zip(&sb) {
        let (x, y) = (
            gpu_rt::elem::host::decode_f32(Elem::F32, x),
            gpu_rt::elem::host::decode_f32(Elem::F32, y),
        );
        let r = if y.iter().all(|v| *v == 0.0) && x == y {
            0.0
        } else {
            rel_rms(&x, &y)
        };
        if r > worst.0 {
            worst = (r, name.clone());
        }
    }
    let f = |rows: &[Vec<u8>]| -> Vec<f32> {
        rows.iter()
            .flat_map(|r| gpu_rt::elem::host::decode_f32(Elem::F32, r))
            .collect()
    };
    let lr = rel_rms(&f(&ld), &f(&lp));
    eprintln!(
        "{kind:?}: decode vs prefill: state worst {:.3e} at {}, logits {lr:.3e}",
        worst.0, worst.1
    );
    assert!(
        worst.0 <= PHASE_BAR,
        "{kind:?}: {} {:.3e}",
        worst.1,
        worst.0
    );
    assert!(lr <= PHASE_BAR, "{kind:?}: logits {lr:.3e}");
    assert_eq!(first_diff(&sa, &sb), None, "plain: state bytes");
}

/// A step of 8 tentative rows then commit of `a` leaves the state of `a` plain steps, for every `a` in 0..=8; the next
/// token's logits are the same bytes too.
#[test]
fn tentative_rows_then_commit_of_a_equal_a_plain_steps() {
    let kind = Kind::Plain;
    let t = tiny(kind);
    let m = t.model(cx(), Elem::BF16);
    let prompt = ids(6, 9, t.cfg.unpadded_vocab);
    let draft = ids(7, 8, t.cfg.unpadded_vocab);
    let next = ids(8, 1, t.cfg.unpadded_vocab);
    for a in 0..=8usize {
        let mut plain = m.new_slot(64).unwrap();
        prefill_rows(&m, &mut plain, &prompt, 64);
        let mut want_rows = decode_rows(&m, &mut plain, &draft[..a], 1);
        let want_state = snapshot(&plain);
        want_rows.extend(decode_rows(&m, &mut plain, &next, 1));

        let mut s = m.new_slot(64).unwrap();
        prefill_rows(&m, &mut s, &prompt, 64);
        let v = m.step(&mut s, &Input::text(&draft), None).unwrap();
        let b = read_bytes(&v);
        let w = b.len() / 8;
        let mut got_rows: Vec<Vec<u8>> = b.chunks(w).take(a).map(<[u8]>::to_vec).collect();
        m.commit(&mut s, a as u32).unwrap();
        assert_eq!(s.len() as usize, prompt.len() + a);
        assert_eq!(
            first_diff(&snapshot(&s), &want_state),
            None,
            "{kind:?}: commit {a}: state"
        );
        got_rows.extend(decode_rows(&m, &mut s, &next, 1));
        assert_eq!(got_rows, want_rows, "{kind:?}: commit {a}: logits bytes");
    }
}

/// The image seam: rows patched in after `embed_norm` are what the twin's `forward_rows` gets.
#[test]
fn row_patches_replace_embedded_rows() {
    let t = tiny(Kind::Plain);
    let m = t.model(cx(), Elem::F32);
    let ids = &t.prompts["b"];
    let d = t.cfg.hidden;
    let tw = t.twin();
    // The twin's embedded rows, with rows 3 and 4 replaced.
    let mut rows: Vec<Vec<f64>> = ids
        .iter()
        .map(|&id| {
            let e = t.weights.embed.row(id as usize);
            let ms = e.iter().map(|v| v * v).sum::<f64>() / d as f64;
            let inv = 1.0 / (ms + t.cfg.eps).sqrt();
            e.iter()
                .zip(&t.weights.embed_norm)
                .map(|(v, w)| v * inv * w)
                .collect()
        })
        .collect();
    let patch: Vec<f32> = (0..2 * d)
        .map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0)
        .collect();
    rows[3] = patch[..d].iter().map(|&v| f64::from(v)).collect();
    rows[4] = patch[d..].iter().map(|&v| f64::from(v)).collect();
    let mut st = model_inkling2::twin::State::new(&t.cfg);
    let want: Vec<f32> = tw
        .forward_rows(&mut st, rows, &mut Default::default())
        .iter()
        .flatten()
        .map(|&v| v as f32)
        .collect();
    let pv = {
        let b = backend();
        let bytes = gpu_rt::elem::host::encode_f32(Elem::F32, &patch);
        let buf = gpu_rt::Backend::alloc(b.as_ref(), bytes.len() as u64, gpu_rt::BufKind::Scratch)
            .unwrap();
        gpu_rt::Backend::write(b.as_ref(), &buf, 0, &bytes).unwrap();
        gpu_rt::View::new(buf, Elem::F32, patch.len() as u64)
    };
    let mut slot = m.new_slot(64).unwrap();
    let patches = [RowPatch { at: 3, rows: &pv }];
    let v = m
        .prefill(
            &mut slot,
            &Input {
                ids,
                patches: &patches,
            },
            Logits::All,
            None,
        )
        .unwrap()
        .unwrap();
    let r = rel_rms(&read_f32(&v), &want);
    eprintln!("row patches: logits {r:.3e}");
    assert!(r <= LOGITS_BAR, "{r:.3e}");
}

/// The taps seam: tap `i < 16` is the stream entering visit `i`, tap 16 (the visit count) the final norm's output.
#[test]
fn taps_read_the_stream_entering_a_visit_and_the_final_norm() {
    let t = tiny(Kind::Plain);
    let m = t.model(cx(), Elem::F32);
    let ids = &t.prompts["a"];
    let n = ids.len();
    let d = t.cfg.hidden;
    let nv = t.cfg.visits().len() as u32;
    let tap_ids = [0u32, 3, 7, nv - 1, nv];
    let out = {
        let b = backend();
        let len = tap_ids.len() * n * d;
        let buf =
            gpu_rt::Backend::alloc(b.as_ref(), (len * 4) as u64, gpu_rt::BufKind::Scratch).unwrap();
        gpu_rt::View::new(buf, Elem::F32, len as u64)
    };
    let mut slot = m.new_slot(64).unwrap();
    m.prefill(
        &mut slot,
        &Input::text(ids),
        Logits::None,
        Some(&Taps::new(&tap_ids, &out)),
    )
    .unwrap();
    let got = read_f32(&out);
    let (tt, _, _) = t.twin_run(ids, n);
    for (j, &id) in tap_ids.iter().enumerate() {
        let key = if id == nv {
            "top.norm".to_string()
        } else {
            format!("v{id}.x")
        };
        let r = rel_rms(&got[j * n * d..(j + 1) * n * d], tt.get(&key).unwrap());
        assert!(r <= VISIT_BAR, "tap {id} ({key}): {r:.3e}");
    }
}

/// The slot refuses use out of order: a second forward over an open step, a commit beyond the step, a failed slot
/// until reset.
#[test]
fn the_slot_refuses_out_of_order_use() {
    let t = tiny(Kind::Plain);
    let m = t.model(cx(), Elem::BF16);
    let mut s = m.new_slot(16).unwrap();
    m.step(&mut s, &Input::text(&[1, 2]), None).unwrap();
    assert!(m.decode(&mut s, &[3]).is_err(), "forward over an open step");
    assert!(m.commit(&mut s, 3).is_err(), "commit beyond the step");
    m.commit(&mut s, 2).unwrap();
    assert!(m.commit(&mut s, 0).is_err(), "commit with no step");
    assert!(
        m.step(&mut s, &Input::text(&[0; 17]), None).is_err(),
        "17 rows"
    );
    assert!(
        m.decode(&mut s, &[100_000]).is_err(),
        "id past the vocabulary"
    );
    // Past capacity: the store refuses, the slot is not left failed by a refused begin.
    let r = m.prefill(&mut s, &Input::text(&[1; 15]), Logits::None, None);
    assert!(r.is_err());
    m.reset(&mut s).unwrap();
    assert_eq!(s.len(), 0);
    m.decode(&mut s, &[5]).unwrap();
}

/// `IK_DECODE_SPLIT_COMMIT=1` vs `0` is strictly 0-ULP bit-identical across plain decode,
/// branching tree verification, and multi-slot batched decode.
#[test]
fn decode_split_commit_one_vs_zero_is_zero_ulp_bit_identical() {
    if let Ok(out_path) = std::env::var("IK_SPLIT_COMMIT_CHILD_OUT") {
        let t = tiny(Kind::Plain);
        let m = t.model(cx(), Elem::BF16);
        let prompt = ids(91, 11, t.cfg.unpadded_vocab);
        let step_toks = ids(92, 4, t.cfg.unpadded_vocab);
        let tree_toks = ids(93, 4, t.cfg.unpadded_vocab);
        let batch_a = ids(94, 2, t.cfg.unpadded_vocab);
        let batch_b = ids(95, 2, t.cfg.unpadded_vocab);

        let mut payload = Vec::new();

        // 1. Plain `decode_with_topk` (M=1 and M=4).
        let mut s1 = m.new_slot(64).unwrap();
        prefill_rows(&m, &mut s1, &prompt, 64);
        let (l1, _, _, _) = m.decode_with_topk(&mut s1, &[step_toks[0]]).unwrap();
        payload.extend_from_slice(&read_bytes(&l1));
        let (l4, _, _, _) = m.decode_with_topk(&mut s1, &step_toks).unwrap();
        payload.extend_from_slice(&read_bytes(&l4));

        // 2. Branching `step_tree_with_topk_stats`.
        let tree = VerifyTree::from_parents(&[u32::MAX, 0, 0, 1]).unwrap();
        let mut s2 = m.new_slot(64).unwrap();
        prefill_rows(&m, &mut s2, &prompt, 64);
        let tout = m
            .step_tree_with_topk_stats(&mut s2, &Input::text(&tree_toks), Some(&tree), None)
            .unwrap();
        payload.extend_from_slice(&read_bytes(&tout.logits));
        m.commit(&mut s2, 2).unwrap();

        // 3. Multi-slot `step_trees_batch_with_topk_stats`.
        let mut sa = m.new_slot(64).unwrap();
        let mut sb = m.new_slot(64).unwrap();
        prefill_rows(&m, &mut sa, &prompt, 64);
        prefill_rows(&m, &mut sb, &prompt, 64);
        let mut items = [
            BatchSlotIn {
                slot: &mut sa,
                ids: &batch_a,
                tree: None,
                taps: None,
            },
            BatchSlotIn {
                slot: &mut sb,
                ids: &batch_b,
                tree: None,
                taps: None,
            },
        ];
        let bouts = m.step_trees_batch_with_topk_stats(&mut items).unwrap();
        for o in &bouts {
            payload.extend_from_slice(&read_bytes(&o.logits));
        }
        std::fs::write(out_path, payload).unwrap();
        return;
    }

    let exe = std::env::current_exe().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let p_on = dir.path().join("split_on.bin");
    let p_off = dir.path().join("split_off.bin");
    for (val, path) in [("1", &p_on), ("0", &p_off)] {
        let st = std::process::Command::new(&exe)
            .arg("--exact")
            .arg("decode_split_commit_one_vs_zero_is_zero_ulp_bit_identical")
            .env("IK_DECODE_SPLIT_COMMIT", val)
            .env("IK_SPLIT_COMMIT_CHILD_OUT", path)
            .status()
            .unwrap();
        assert!(st.success(), "child IK_DECODE_SPLIT_COMMIT={val} failed");
    }
    let bytes_on = std::fs::read(&p_on).unwrap();
    let bytes_off = std::fs::read(&p_off).unwrap();
    assert!(!bytes_on.is_empty());
    assert_eq!(
        bytes_on, bytes_off,
        "IK_DECODE_SPLIT_COMMIT=1 vs 0 must be 0-ULP bit-identical"
    );
}
