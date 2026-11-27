//! The whole model on the 8-bit store (tiny fixture): the row rules hold as on the BF16 store
//! (1–8 decode rows byte-equal to one at a time; a step of 8 tentative rows then a commit of `a` =
//! `a` plain steps; prefill chunks however split), and the drift against the 16-bit store is reported.

#![cfg(target_os = "macos")]

mod modelkit;

use gpu_rt::Elem;
use model_inkling2::Input;
use modelkit::*;

/// The first full visit's attention output (`self_attn.o_proj`), 8-bit store against the BF16 store. Every visit before
/// it is sliding, and the rings are BF16 at both widths, so the stream entering it is the same bytes: the difference is
/// the 8-bit K/V alone. (The whole-model logits are printed too, not asserted: the tiny random model routes on near
/// ties, and its logits move by order one between BF16 and F32 K/V already.)
const DRIFT_BAR: f64 = 2e-2;

#[test]
fn decode_rows_byte_equal_one_at_a_time_8_bit() {
    for kind in [Kind::Plain] {
        let t = tiny(kind);
        let m = t.model(cx(), Elem::U8);
        let prompt = ids(11, 13, t.cfg.unpadded_vocab);
        let tail = ids(12, 8, t.cfg.unpadded_vocab);
        let mut one = m.new_slot(64).unwrap();
        prefill_rows(&m, &mut one, &prompt, 64);
        let want = decode_rows(&m, &mut one, &tail, 1);
        let want_state = snapshot(&one);
        assert!(
            want_state.iter().any(|(n, _)| n.ends_with(".scales")),
            "the snapshot holds the scales"
        );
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
}

#[test]
fn tentative_rows_then_commit_of_a_equal_a_plain_steps_8_bit() {
    for kind in [Kind::Plain] {
        let t = tiny(kind);
        let m = t.model(cx(), Elem::U8);
        let prompt = ids(16, 10, t.cfg.unpadded_vocab);
        let draft = ids(17, 8, t.cfg.unpadded_vocab);
        let next = ids(18, 1, t.cfg.unpadded_vocab);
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
            assert_eq!(
                first_diff(&snapshot(&s), &want_state),
                None,
                "{kind:?}: commit {a}: state"
            );
            got_rows.extend(decode_rows(&m, &mut s, &next, 1));
            assert_eq!(got_rows, want_rows, "{kind:?}: commit {a}: logits bytes");
        }
    }
}

#[test]
fn prefill_chunks_byte_equal_however_split_8_bit() {
    for kind in [Kind::Plain] {
        let t = tiny(kind);
        let m = t.model(cx(), Elem::U8);
        let p = ids(13, 37, t.cfg.unpadded_vocab);
        let mut a = m.new_slot(64).unwrap();
        let want = prefill_rows(&m, &mut a, &p, 37);
        for chunk in [1usize, 6, 16] {
            let mut s = m.new_slot(64).unwrap();
            let got = prefill_rows(&m, &mut s, &p, chunk);
            assert_eq!(got, want, "{kind:?}: chunks of {chunk}: logits bytes");
            assert_eq!(
                first_diff(&snapshot(&s), &snapshot(&a)),
                None,
                "{kind:?}: chunks of {chunk}: state"
            );
        }
    }
}

/// Every view recorded under `name`, concatenated in order.
fn gathered(tr: &model_common::Trace<B>, name: &str) -> Vec<f32> {
    tr.views
        .iter()
        .filter(|(n, _)| n == name)
        .flat_map(|(_, v)| read_f32(v))
        .collect()
}

#[test]
fn drift_of_the_8_bit_store_against_the_16_bit_store() {
    let f = |rows: &[Vec<u8>]| -> Vec<f32> {
        rows.iter()
            .flat_map(|r| gpu_rt::elem::host::decode_f32(Elem::F32, r))
            .collect()
    };
    for kind in [Kind::Plain] {
        let t = tiny(kind);
        let visits = t.cfg.visits();
        let first_full = visits.iter().position(|&l| !t.cfg.sliding(l)).unwrap();
        let key = format!("v{first_full}.self_attn.o_proj");
        let mut names: Vec<&String> = t.prompts.keys().collect();
        names.sort();
        for name in names {
            let p = &t.prompts[name];
            // Prefill of the prompt, then the prompt again token by token (decode rows).
            let run = |kv: Elem| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                let c = fresh_cx();
                let m = t.model(c.clone(), kv);
                let mut s = m.new_slot(64).unwrap();
                c.start_trace();
                let pre = f(&prefill_rows(&m, &mut s, p, 64));
                let dec = f(&decode_rows(&m, &mut s, p, 1));
                let tr = c.take_trace().unwrap();
                (gathered(&tr, &key), pre, dec)
            };
            let (q_a, q_pre, q_dec) = run(Elem::U8);
            let (b_a, b_pre, b_dec) = run(Elem::BF16);
            let (f_a, _, _) = run(Elem::F32);
            let qb = rel_rms(&q_a, &b_a);
            let bf = rel_rms(&b_a, &f_a);
            eprintln!(
                "DRIFT {kind:?} prompt {name} ({} + {} rows), {key}: kv8 vs kv16 {qb:.3e} (kv16 vs f32 {bf:.3e}); \
                 logits kv8 vs kv16 prefill {:.3e} decode {:.3e}",
                p.len(),
                p.len(),
                rel_rms(&q_pre, &b_pre),
                rel_rms(&q_dec, &b_dec)
            );
            assert!(
                qb.is_finite() && qb > 0.0 && qb <= DRIFT_BAR,
                "{kind:?} {name}: {qb:.3e}"
            );
        }
    }
}
