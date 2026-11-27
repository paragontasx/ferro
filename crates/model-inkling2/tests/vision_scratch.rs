//! The largest image: a 4096 x 4096 picture (10,609 tokens, 42,437 tower rows) through the
//! tiny tower in the default tiles. Measures the scratch (the workspace plus the pools' growth)
//! and checks it against the workspace formula.

#![cfg(target_os = "macos")]

mod vision_common;

use std::sync::Arc;
use std::time::Instant;

use gpu_rt::{Backend, BufKind, Elem, ScratchPool, View};
use model_common::{Cx, Uploader};
use model_inkling2::vision::{
    MAX_SIDE, Rgb, Tiles, VisionScratch, VisionTower, image_tokens, preprocess, tower_rows,
};
use ops::Ops;
use vision_common::*;

#[test]
fn largest_image_fits_the_workspace() {
    let b = backend();
    let ops = Arc::new(Ops::new(Arc::clone(&b), ScratchPool::default()).unwrap());
    let cx = Cx::new(Arc::clone(&ops));
    let cfg = &fixture().cfg;
    let tower =
        VisionTower::load(cfg, &plain_source(), &Uploader::new(Arc::clone(&b)), &b).unwrap();

    let side = MAX_SIDE;
    let data: Vec<u8> = (0..side * side)
        .flat_map(|i| {
            let (y, x) = (i / side, i % side);
            [(x % 256) as u8, (y % 256) as u8, ((x ^ y) % 251) as u8]
        })
        .collect();
    let px = preprocess(&Rgb {
        height: side,
        width: side,
        data,
    });
    assert_eq!(px.tokens(), 10_609);
    assert_eq!(tower_rows(px.tokens(), 2), 42_437);

    let tiles = Tiles::default();
    let ws = VisionScratch::for_max_image(&b, cfg, tiles).unwrap();
    assert_eq!(ws.max_rows, 42_437);
    assert_eq!(
        ws.bytes(),
        VisionScratch::<gpu_rt::MetalBackend>::workspace_bytes(
            cfg,
            image_tokens(side, side),
            tiles
        )
        .unwrap()
    );
    let len = u64::from(px.tokens()) * u64::from(cfg.text_hidden_size);
    let out = View::new(b.alloc(len * 2, BufKind::Scratch).unwrap(), Elem::BF16, len);
    let o0 = ops.pool().stats().allocated_bytes;
    let t0 = Instant::now();
    tower.encode(&cx, &ws, &px, &out, None).unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let o1 = ops.pool().stats().allocated_bytes;
    let pools = o1 - o0;
    let mut bytes = vec![0u8; out.bytes() as usize];
    b.read(&out.buf, out.offset, &mut bytes).unwrap();
    let rows = gpu_rt::elem::host::decode_f32(Elem::BF16, &bytes);
    assert!(rows.iter().all(|v| v.is_finite()));
    eprintln!(
        "largest image, tiny tower (hidden {}, {} layers): workspace {} B, ops pool +{} B, {:.1} s",
        cfg.hidden_size,
        cfg.num_hidden_layers,
        ws.bytes(),
        pools,
        secs
    );
    // One tile's leases only: far below the workspace.
    assert!(pools < ws.bytes() / 4, "pools grew {pools} B");
}

#[test]
fn real_tower_workspace_for_the_largest_image() {
    // The published tower (config.json vision_config, PLAN §3.2): the workspace in the default tiles.
    let real = model_inkling2::config::VisionConfig {
        text_hidden_size: 2304,
        temporal_patch_size: 2,
        native_patch_size: 20,
        adapter_merge_size: 2,
        projection_hidden_dim: 4096,
        projector_bias: false,
        hidden_size: 1024,
        num_hidden_layers: 23,
        num_attention_heads: 16,
        mlp_ratio: 4.0,
        posemb_grid_size: 32,
        layer_norm_eps: 1e-5,
    };
    let bytes = VisionScratch::<gpu_rt::MetalBackend>::workspace_bytes(
        &real,
        image_tokens(MAX_SIDE, MAX_SIDE),
        Tiles::default(),
    )
    .unwrap();
    // h, K, V: 3 x 42,437 x 1024 x 4 = 521,465,856; one tile: patches 9,830,400, three hidden-wide 25,165,824,
    // MLP middle 33,554,432; one token tile: projector 8,388,608, output 4,718,592.
    assert_eq!(bytes, 603_123_712);
}
