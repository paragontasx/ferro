//! The GPU vision tower against the FP64 twin on the five fixture images (native BF16 plain
//! weights as stored in `hrnax-v1`), plus tile-invariance and bias checks.

#![cfg(target_os = "macos")]

mod vision_common;

use std::sync::{Arc, OnceLock};

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View};
use model_common::{Cx, Uploader};
use model_inkling2::vision::twin::{TowerTrace, TowerW, forward};
use model_inkling2::vision::{GpuTrace, Pixels, Tiles, VisionScratch, VisionTower};
use ops::Ops;
use vision_common::*;

type B = MetalBackend;

fn cx() -> Cx<B> {
    static C: OnceLock<Cx<B>> = OnceLock::new();
    C.get_or_init(|| {
        let b = backend();
        let ops = Arc::new(Ops::new(b, ScratchPool::default()).expect("ops"));
        Cx::new(ops)
    })
    .clone()
}

fn tower(src: &Src) -> VisionTower<B> {
    let b = backend();
    VisionTower::load(&fixture().cfg, src, &Uploader::new(Arc::clone(&b)), &b).expect("tower")
}

struct Run {
    trace: GpuTrace,
    rows: Vec<f32>,
    bytes: Vec<u8>,
}

fn encode(t: &VisionTower<B>, px: &Pixels, tiles: Tiles, out: Elem) -> Run {
    let b = backend();
    let cfg = &fixture().cfg;
    let ws = VisionScratch::new(&b, cfg, px.tokens(), tiles).expect("scratch");
    let len = u64::from(px.tokens()) * u64::from(cfg.text_hidden_size);
    let v = View::new(
        b.alloc(len * out.size() as u64, BufKind::Scratch).unwrap(),
        out,
        len,
    );
    let mut trace = GpuTrace::default();
    t.encode(&cx(), &ws, px, &v, Some(&mut trace))
        .expect("encode");
    let mut bytes = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut bytes).unwrap();
    Run {
        trace,
        rows: host::decode_f32(out, &bytes),
        bytes,
    }
}

fn compare(name: &str, run: &Run, tr: &TowerTrace, bar: f64) -> f64 {
    let mut worst = 0f64;
    let mut check = |stage: &str, got: &[f32], want: Vec<f64>| {
        let r = rel_rms(got, &want);
        worst = worst.max(r);
        assert!(
            r <= bar,
            "{name}.{stage}: GPU vs twin relative RMS {r:.3e} > {bar:e}"
        );
    };
    check("embed", &run.trace.embed, flat(&tr.embed));
    check("ln_pre", &run.trace.ln_pre, flat(&tr.ln_pre));
    for (i, l) in tr.layers.iter().enumerate() {
        check(&format!("layer{i}"), &run.trace.layers[i], flat(l));
    }
    check("proj_in", &run.trace.proj_in, flat(&tr.proj_in));
    check("rows", &run.rows, flat(&tr.rows));
    worst
}

#[test]
fn gpu_matches_the_twin_with_plain_weights() {
    let src = plain_source();
    let t = tower(&src);
    let w = TowerW::load(&fixture().cfg, &src).unwrap();
    let mut worst = 0f64;
    for (name, px) in tower_images() {
        let run = encode(&t, &px, Tiles::default(), Elem::F32);
        let tr = forward(&fixture().cfg, &w, &px);
        worst = worst.max(compare(&name, &run, &tr, 1e-5));
        let r = rel_rms(
            stage(&name, "rows"),
            &run.rows.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
        assert!(r <= 1e-4, "{name}: reference vs GPU {r:.3e}");
    }
    eprintln!("GPU vs twin, plain weights: worst relative RMS {worst:.3e}");
}

#[test]
fn bias_is_added_after_the_dense_kernel() {
    let src = plain_source();
    let mut broken = src.clone();
    let name = "model.visual.backbone.layers.0.self_attn.v_proj.bias";
    let b = broken.plains.get_mut(name).unwrap();
    b.bytes.iter_mut().for_each(|x| *x = 0);
    let (good, bad) = (tower(&src), tower(&broken));
    let px = &tower_images()[1].1;
    let g = encode(&good, px, Tiles::default(), Elem::F32);
    let x = encode(&bad, px, Tiles::default(), Elem::F32);
    let r = rel_rms(
        &x.rows,
        &g.rows.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
    );
    assert!(r > 1e-2, "zeroing a bias moved the rows by only {r:.3e}");
}

#[test]
fn tiles_change_no_byte() {
    let src = plain_source();
    let t = tower(&src);
    for (name, px) in tower_images() {
        if name == "one" {
            continue;
        }
        let base = encode(&t, &px, Tiles::default(), Elem::BF16);
        for tiles in [
            Tiles { rows: 4, keys: 1 },
            Tiles { rows: 12, keys: 7 },
            Tiles {
                rows: 64,
                keys: 128,
            },
        ] {
            let other = encode(&t, &px, tiles, Elem::BF16);
            assert_eq!(
                base.bytes, other.bytes,
                "{name}: rows differ with {tiles:?}"
            );
            for (i, (a, b)) in base
                .trace
                .layers
                .iter()
                .zip(&other.trace.layers)
                .enumerate()
            {
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "{name}: layer {i} differs with {tiles:?}"
                );
            }
        }
    }
}

#[test]
fn bf16_rows_are_the_f32_rows_rounded() {
    let t = tower(&plain_source());
    let px = &tower_images()[2].1;
    let f = encode(&t, px, Tiles::default(), Elem::F32);
    let h = encode(&t, px, Tiles::default(), Elem::BF16);
    for (a, b) in f.rows.iter().zip(&h.rows) {
        assert_eq!(half::bf16::from_f32(*a).to_f32().to_bits(), b.to_bits());
    }
}

#[test]
fn refusals() {
    let b = backend();
    let cfg = &fixture().cfg;
    let t = tower(&plain_source());
    let px = &tower_images()[1].1;
    let small = VisionScratch::new(&b, cfg, 2, Tiles::default()).unwrap();
    let v = View::new(
        b.alloc(4096, BufKind::Scratch).unwrap(),
        Elem::F32,
        4 * u64::from(cfg.text_hidden_size),
    );
    assert!(
        t.encode(&cx(), &small, px, &v, None).is_err(),
        "an image larger than the workspace"
    );
    let ws = VisionScratch::new(&b, cfg, 4, Tiles::default()).unwrap();
    let wrong = View::new(b.alloc(4096, BufKind::Scratch).unwrap(), Elem::F32, 3);
    assert!(
        t.encode(&cx(), &ws, px, &wrong, None).is_err(),
        "a wrong-sized output"
    );
    assert!(
        VisionScratch::new(&b, cfg, 4, Tiles { rows: 6, keys: 8 }).is_err(),
        "rows not a multiple of 4"
    );
    let mut missing = plain_source();
    missing
        .plains
        .remove("model.visual.backbone.layers.1.mlp.c_fc.bias");
    let up = Uploader::new(Arc::clone(&b));
    match VisionTower::load(cfg, &missing, &up, &b) {
        Err(model_common::ModelError::MissingWeight(n)) => {
            assert_eq!(n, "model.visual.backbone.layers.1.mlp.c_fc.bias")
        }
        Err(e) => panic!("{e}"),
        Ok(_) => panic!("loaded without a bias"),
    }
}
