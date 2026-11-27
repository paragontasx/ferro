//! The vision twin against the mlx-lm reference: every stage of the tiny random tower on the
//! five fixture images (1 x 1, 41 x 79, 80 x 120, a PNG with transparency, 40 x 4096) at relative RMS ≤ 1e-4.

mod vision_common;

use model_inkling2::vision::twin::{TowerW, forward, patches};
use vision_common::*;

const BAR: f64 = 1e-4;

#[test]
fn twin_matches_the_reference_on_every_stage() {
    let fx = fixture();
    let w = TowerW::load(&fx.cfg, &plain_source()).expect("weights");
    let mut worst = (0f64, String::new());
    for (name, px) in tower_images() {
        let tr = forward(&fx.cfg, &w, &px);
        let mut check = |stage: &str, got: Vec<f64>| {
            let want = vision_common::stage(&name, stage);
            // The fixture is the reference's F32; the twin is the f64 truth: measure the reference against it.
            let r = rel_rms(want, &got);
            if r > worst.0 {
                worst = (r, format!("{name}.{stage}"));
            }
            assert!(r <= BAR, "{name}.{stage}: relative RMS {r:.3e} > {BAR:e}");
        };
        if name != "wide" {
            check("patches", flat(&tr.patches));
        }
        check("pos", flat(&tr.pos));
        check("embed", flat(&tr.embed));
        check("ln_pre", flat(&tr.ln_pre));
        for (i, l) in tr.layers.iter().enumerate() {
            check(&format!("layer{i}"), flat(l));
        }
        check("proj_in", flat(&tr.proj_in));
        check("rows", flat(&tr.rows));
        assert_eq!(tr.rows.len() as u32, px.tokens());
    }
    eprintln!(
        "twin vs reference: worst relative RMS {:.3e} at {}",
        worst.0, worst.1
    );
}

#[test]
fn patch_order_is_exact() {
    // The patches are a reordering of the pixels: equal, not just close.
    for (name, px) in tower_images() {
        if name == "wide" {
            continue;
        }
        let p = &fixture().cfg;
        let got: Vec<f32> = patches(&px, p.native_patch_size, p.adapter_merge_size)
            .into_iter()
            .flatten()
            .collect();
        assert_eq!(
            got.as_slice(),
            vision_common::stage(&name, "patches"),
            "{name}"
        );
    }
}
