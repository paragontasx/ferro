//! The CPU twin against the tiny mlx-lm fixture: every intermediate at relative RMS ≤ 1e-4,
//! token by token and as one chunk, and one test per formula that shows the comparison fails when that formula
//! is broken. The fixture is `fixtures/inkling2/`, made by hand with `tools/inkling_fixture.py` (random weights).

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

use model_inkling2::twin::{State, TextConfig, Trace, Twin, Variant, Weights};
use safetensors_mmap::{Dtype, Shard};

const BAR: f64 = 1e-4;
/// A broken formula must miss the bar by far, not by noise.
const BROKEN: f64 = 1e-3;

struct Fixture {
    cfg: TextConfig,
    weights: Weights,
    prompts: BTreeMap<String, Vec<u32>>,
    trace: BTreeMap<String, Vec<f32>>,
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/inkling2")
}

fn fixture() -> &'static Fixture {
    static FX: OnceLock<Fixture> = OnceLock::new();
    FX.get_or_init(|| {
        let meta: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir().join("inkling2_tiny.json")).expect("fixture json"),
        )
        .expect("json");
        let cfg = TextConfig::from_json(&meta["config"]["text_config"]).expect("config");
        let wshard =
            Shard::open(&dir().join("inkling2_tiny_weights.safetensors")).expect("weights");
        let weights = Weights::from_shard(&cfg, &wshard).expect("weights load");
        let prompts = meta["prompts"]
            .as_object()
            .expect("prompts")
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    v.as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_u64().unwrap() as u32)
                        .collect(),
                )
            })
            .collect();
        let tshard = Shard::open(&dir().join("inkling2_tiny_trace.safetensors")).expect("trace");
        let trace = tshard
            .tensors()
            .iter()
            .map(|t| {
                let b = tshard.bytes(t);
                let v: Vec<f32> = match t.dtype {
                    Some(Dtype::F32) => b
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect(),
                    Some(Dtype::I32) => b
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| i32::from_le_bytes(*c) as f32)
                        .collect(),
                    other => panic!("{}: dtype {other:?}", t.name),
                };
                (t.name.clone(), v)
            })
            .collect();
        Fixture {
            cfg,
            weights,
            prompts,
            trace,
        }
    })
}

/// The twin on one prompt, as one chunk or token by token; its conv tails recorded at the end.
fn run(prompt: &str, mode: &str, variant: Variant) -> (Trace, State) {
    let fx = fixture();
    let twin = Twin {
        cfg: &fx.cfg,
        w: &fx.weights,
        variant,
    };
    let ids = &fx.prompts[prompt];
    let mut state = State::new(&fx.cfg);
    let mut trace = Trace::default();
    match mode {
        "chunk" => {
            twin.forward(&mut state, ids, &mut trace);
        }
        "token" => {
            for id in ids {
                twin.forward(&mut state, std::slice::from_ref(id), &mut trace);
            }
        }
        _ => unreachable!(),
    }
    state.record_tails(&mut trace);
    (trace, state)
}

fn relative_rms(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut e, mut s) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        e += (x - y) * (x - y);
        s += y * y;
    }
    (e / s.max(1e-300)).sqrt()
}

/// Fixture `(idx, w)` rows sorted by expert id, as the twin writes them.
fn sorted_routing(idx: &[f32], w: &[f32], k: usize) -> (Vec<f32>, Vec<f32>) {
    let (mut si, mut sw) = (Vec::new(), Vec::new());
    for (ri, rw) in idx.chunks(k).zip(w.chunks(k)) {
        let mut p: Vec<(f32, f32)> = ri.iter().copied().zip(rw.iter().copied()).collect();
        p.sort_by(|a, b| a.0.total_cmp(&b.0));
        si.extend(p.iter().map(|x| x.0));
        sw.extend(p.iter().map(|x| x.1));
    }
    (si, sw)
}

/// Relative RMS of every key of `<prompt>.<mode>.`; panics on a missing or extra key, or a routing mismatch.
fn compare(trace: &Trace, prompt: &str, mode: &str) -> BTreeMap<String, f64> {
    let fx = fixture();
    let prefix = format!("{prompt}.{mode}.");
    let want: Vec<&String> = fx.trace.keys().filter(|k| k.starts_with(&prefix)).collect();
    let fixture_names: Vec<String> = want.iter().map(|k| k[prefix.len()..].to_string()).collect();
    let twin_names: Vec<String> = trace.values.keys().cloned().collect();
    assert_eq!(fixture_names, twin_names, "{prefix}: key sets differ");
    let k = fx.cfg.topk;
    let mut out = BTreeMap::new();
    for name in fixture_names {
        let got = trace.get(&name).unwrap();
        let full = format!("{prefix}{name}");
        if name.ends_with(".gate.idx") {
            continue;
        }
        let r = if let Some(base) = name.strip_suffix(".gate.w") {
            let (si, sw) = sorted_routing(
                &fx.trace[&format!("{prefix}{base}.gate.idx")],
                &fx.trace[&full],
                k,
            );
            assert_eq!(
                trace.get(&format!("{base}.gate.idx")).unwrap(),
                si.as_slice(),
                "{full}: expert ids differ"
            );
            relative_rms(got, &sw)
        } else {
            assert_eq!(got.len(), fx.trace[&full].len(), "{full}: length");
            relative_rms(got, &fx.trace[&full])
        };
        out.insert(name, r);
    }
    out
}

fn worst(r: &BTreeMap<String, f64>) -> (String, f64) {
    r.iter()
        .map(|(k, v)| (k.clone(), *v))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap()
}

#[test]
fn twin_matches_the_fixture_chunked_and_token_by_token() {
    let mut keys = 0;
    for prompt in ["a", "b"] {
        for mode in ["chunk", "token"] {
            let (trace, _) = run(prompt, mode, Variant::default());
            let r = compare(&trace, prompt, mode);
            keys += r.len();
            let (at, w) = worst(&r);
            eprintln!(
                "{prompt}.{mode}: {} keys, worst relative RMS {w:.3e} at {at}",
                r.len()
            );
            let over: Vec<_> = r.iter().filter(|(_, v)| **v > BAR).collect();
            assert!(over.is_empty(), "{prompt}.{mode}: over the bar: {over:?}");
        }
    }
    assert!(keys > 2000, "only {keys} keys compared");
}

#[test]
fn state_after_the_prompt_holds_the_window_and_every_full_row() {
    let fx = fixture();
    for mode in ["chunk", "token"] {
        let (_, state) = run("a", mode, Variant::default());
        let n = fx.prompts["a"].len();
        assert_eq!(state.len, n);
        for (v, &l) in fx.cfg.visits().iter().enumerate() {
            let (pos, k, vals) = state.kv(v);
            let held = if fx.cfg.sliding(l) {
                fx.cfg.window.min(n)
            } else {
                n
            };
            assert_eq!(
                pos,
                (n - held..n).collect::<Vec<_>>().as_slice(),
                "v{v} {mode}: positions held"
            );
            let row = k[0].len();
            let want_k = &fx.trace[&format!("a.{mode}.v{v}.kv.k")][(n - held) * row..];
            let want_v = &fx.trace[&format!("a.{mode}.v{v}.kv.v")][(n - held) * row..];
            let got_k: Vec<f32> = k.iter().flatten().map(|&x| x as f32).collect();
            let got_v: Vec<f32> = vals.iter().flatten().map(|&x| x as f32).collect();
            assert!(relative_rms(&got_k, want_k) <= BAR, "v{v} {mode}: K rows");
            assert!(relative_rms(&got_v, want_v) <= BAR, "v{v} {mode}: V rows");
        }
    }
}

/// `key` (in `<prompt>.chunk.`) is within the bar for the reference and misses it by far with `variant`; returns the
/// variant's relative RMS.
fn breaks(variant: Variant, prompt: &str, key: &str) -> f64 {
    let (good, _) = run(prompt, "chunk", Variant::default());
    let (bad, _) = run(prompt, "chunk", variant);
    let want = &fixture().trace[&format!("{prompt}.chunk.{key}")];
    let g = relative_rms(good.get(key).unwrap(), want);
    let b = relative_rms(bad.get(key).unwrap(), want);
    assert!(g <= BAR, "{key}: reference {g:.3e} over the bar");
    assert!(b > BROKEN, "{key}: {variant:?} gives {b:.3e}, not caught");
    let logits = relative_rms(
        bad.get("top.logits").unwrap(),
        &fixture().trace[&format!("{prompt}.chunk.top.logits")],
    );
    assert!(
        logits > BROKEN,
        "{variant:?}: logits {logits:.3e}, not caught at the output"
    );
    b
}

#[test]
fn static_conv_tap_order_is_caught() {
    breaks(
        Variant {
            static_taps_reversed: true,
            ..Variant::default()
        },
        "a",
        "v0.self_attn.k_sconv",
    );
}

#[test]
fn dynamic_conv_lag_order_is_caught() {
    breaks(
        Variant {
            dynamic_lags_reversed: true,
            ..Variant::default()
        },
        "a",
        "v1.self_attn.k_sconv",
    );
}

#[test]
fn capped_gate_in_the_sigmoid_is_caught() {
    breaks(
        Variant {
            capped_gate_in_sigmoid: true,
            ..Variant::default()
        },
        "a",
        "v0.mlp",
    );
}

#[test]
fn relative_bias_beyond_the_extent_is_caught() {
    let v = Variant {
        rel_bias_beyond_extent: true,
        ..Variant::default()
    };
    // Prompt a (14 tokens) reaches distance 10 on full visit v1 at its rows 10..13; prompt b (9 tokens) never does.
    breaks(v, "a", "v1.self_attn.o");
    let (bad, _) = run("b", "chunk", v);
    let r = relative_rms(
        bad.get("top.logits").unwrap(),
        &fixture().trace["b.chunk.top.logits"],
    );
    assert!(
        r <= BAR,
        "prompt b has no distance at the extent, yet logits moved {r:.3e}"
    );
}

#[test]
fn restart_of_the_stream_at_block_boundaries_is_caught() {
    breaks(
        Variant {
            no_restart_at_boundary: true,
            ..Variant::default()
        },
        "a",
        "v0.r",
    );
}

#[test]
fn message_order_q_k_v_mlp_is_caught() {
    breaks(
        Variant {
            message_order_checkpoint: true,
            ..Variant::default()
        },
        "a",
        "v6.k_message_gate",
    );
}

#[test]
fn restart_from_the_prelude_on_passes_two_and_three_is_caught() {
    breaks(
        Variant {
            no_prelude_restart: true,
            ..Variant::default()
        },
        "a",
        "v6.x",
    );
}

#[test]
fn sink_term_is_caught() {
    breaks(
        Variant {
            no_sink: true,
            ..Variant::default()
        },
        "a",
        "v0.self_attn.o",
    );
}

#[test]
#[ignore = "prints how far each variant moves its key; run by hand"]
fn print_variant_distances() {
    let cases: [(&str, Variant, &str); 8] = [
        (
            "static taps",
            Variant {
                static_taps_reversed: true,
                ..Variant::default()
            },
            "v0.self_attn.k_sconv",
        ),
        (
            "dynamic lags",
            Variant {
                dynamic_lags_reversed: true,
                ..Variant::default()
            },
            "v1.self_attn.k_sconv",
        ),
        (
            "capped gate",
            Variant {
                capped_gate_in_sigmoid: true,
                ..Variant::default()
            },
            "v0.mlp",
        ),
        (
            "bias beyond",
            Variant {
                rel_bias_beyond_extent: true,
                ..Variant::default()
            },
            "v1.self_attn.o",
        ),
        (
            "no restart",
            Variant {
                no_restart_at_boundary: true,
                ..Variant::default()
            },
            "v0.r",
        ),
        (
            "message order",
            Variant {
                message_order_checkpoint: true,
                ..Variant::default()
            },
            "v6.k_message_gate",
        ),
        (
            "no prelude restart",
            Variant {
                no_prelude_restart: true,
                ..Variant::default()
            },
            "v6.x",
        ),
        (
            "no sink",
            Variant {
                no_sink: true,
                ..Variant::default()
            },
            "v0.self_attn.o",
        ),
    ];
    for (name, v, key) in cases {
        eprintln!("{name}: {key} {:.3e}", breaks(v, "a", key));
    }
}
