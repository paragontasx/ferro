//! Unit and Metal round-trip tests for default-on `MTLBinaryArchive` pipeline caching.

#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};

use gpu_rt::metal::{
    PipelineCacheMode, default_pipeline_archive_path, metal_with_pipeline_cache,
    resolve_pipeline_archive_path, sanitize_cache_component,
};
use gpu_rt::{Arg, Backend, BufKind, Elem, Instance, KernelDef, Lang, Launch, View};

#[test]
fn sanitize_cache_component_normalizes_names() {
    assert_eq!(sanitize_cache_component("Apple M5 Max"), "apple-m5-max");
    assert_eq!(sanitize_cache_component("27.2.1_26B131"), "27.2.1_26b131");
    assert_eq!(sanitize_cache_component("  ///a  b//  "), "a-b");
    assert_eq!(sanitize_cache_component("   "), "unknown");
}

#[test]
fn resolve_pipeline_archive_path_auto_off_explicit_and_env() {
    let home = Path::new("/Users/tester");

    // Default `auto` with no env override derives `~/Library/Caches/ferro/pso-<gpu>-<os>-<fp>.bin`.
    let auto_path = resolve_pipeline_archive_path(
        &PipelineCacheMode::Auto,
        None,
        Some(home),
        "Apple M5 Max",
        "27.2.1_26B131",
        "469407c",
    )
    .expect("auto mode with HOME must resolve");
    assert_eq!(
        auto_path,
        PathBuf::from(
            "/Users/tester/Library/Caches/ferro/pso-apple-m5-max-27.2.1_26b131-469407c.bin"
        )
    );
    assert_eq!(
        auto_path,
        default_pipeline_archive_path(home, "Apple M5 Max", "27.2.1_26B131", "469407c")
    );

    // `FERRO_PIPELINE_CACHE` overrides `auto` when non-empty.
    let env_path = resolve_pipeline_archive_path(
        &PipelineCacheMode::Auto,
        Some("/tmp/custom-ferro.bin"),
        Some(home),
        "Apple M5 Max",
        "27.2.1_26B131",
        "469407c",
    );
    assert_eq!(env_path, Some(PathBuf::from("/tmp/custom-ferro.bin")));

    // `FERRO_PIPELINE_CACHE=off` or `0` disables `auto`.
    assert_eq!(
        resolve_pipeline_archive_path(
            &PipelineCacheMode::Auto,
            Some("off"),
            Some(home),
            "Apple M5 Max",
            "27.2.1_26B131",
            "469407c",
        ),
        None
    );
    assert_eq!(
        resolve_pipeline_archive_path(
            &PipelineCacheMode::Auto,
            Some("0"),
            Some(home),
            "Apple M5 Max",
            "27.2.1_26B131",
            "469407c",
        ),
        None
    );

    // `--pipeline-cache off` disables even if `FERRO_PIPELINE_CACHE` is set.
    assert_eq!(
        resolve_pipeline_archive_path(
            &PipelineCacheMode::Off,
            Some("/tmp/custom-ferro.bin"),
            Some(home),
            "Apple M5 Max",
            "27.2.1_26B131",
            "469407c",
        ),
        None
    );

    // Explicit `--pipeline-cache <PATH>` overrides `auto` and env.
    assert_eq!(
        resolve_pipeline_archive_path(
            &PipelineCacheMode::Path(PathBuf::from("/var/tmp/explicit.bin")),
            Some("/tmp/env-ignored.bin"),
            Some(home),
            "Apple M5 Max",
            "27.2.1_26B131",
            "469407c",
        ),
        Some(PathBuf::from("/var/tmp/explicit.bin"))
    );
}

#[test]
fn resolve_pipeline_archive_path_separates_fingerprints() {
    let home = Path::new("/Users/tester");
    let base = default_pipeline_archive_path(home, "Apple M5 Max", "27.2.1_26B131", "469407c");
    let diff_gpu = default_pipeline_archive_path(home, "Apple M4 Max", "27.2.1_26B131", "469407c");
    let diff_os = default_pipeline_archive_path(home, "Apple M5 Max", "27.3.0_26C10", "469407c");
    let diff_fp = default_pipeline_archive_path(
        home,
        "Apple M5 Max",
        "27.2.1_26B131",
        "469407c-dirty-a1b2c3",
    );

    assert_ne!(base, diff_gpu);
    assert_ne!(base, diff_os);
    assert_ne!(base, diff_fp);
    assert_ne!(diff_gpu, diff_os);
    assert_ne!(diff_gpu, diff_fp);
    assert_ne!(diff_os, diff_fp);
}

#[test]
fn metal_binary_archive_round_trip_create_flush_reopen() {
    let dir = std::env::temp_dir().join(format!("gpu-rt-archive-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let archive_path = dir.join("pso-roundtrip.bin");

    // `Off` disables the archive completely.
    let off_backend = metal_with_pipeline_cache(PipelineCacheMode::Off).unwrap();
    assert_eq!(off_backend.pipeline_archive_path(), None);
    drop(off_backend);

    let def = KernelDef {
        name: "add_one_test",
        lang: Lang::Msl,
        header: String::new(),
        body: "uint i = thread_position_in_grid.x; if (i < 4) out[i] = inp[i] + 1.0f;".to_owned(),
        inputs: vec!["inp"],
        outputs: vec!["out"],
    };
    let inst = Instance {
        templates: &[],
        inputs: &[(Elem::F32, false)],
        outputs: &[Elem::F32],
    };

    // First boot: compile kernel, flush archive, verify non-empty file on disk.
    {
        let b1 = metal_with_pipeline_cache(PipelineCacheMode::Path(archive_path.clone())).unwrap();
        assert_eq!(b1.pipeline_archive_path(), Some(archive_path.as_path()));
        let p1 = b1.pipeline(&def, &inst).unwrap();
        let inp = View::new(b1.alloc(16, BufKind::Scratch).unwrap(), Elem::F32, 4);
        let out = View::new(b1.alloc(16, BufKind::Scratch).unwrap(), Elem::F32, 4);
        let in_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        b1.write(&inp.buf, 0, &in_bytes).unwrap();
        let mut batch = b1.begin();
        b1.dispatch(
            &mut batch,
            &Launch {
                pipeline: &p1,
                inputs: &[Arg::Buf(&inp)],
                outputs: &[&out],
                grid: [4, 1, 1],
                group: [4, 1, 1],
            },
        )
        .unwrap();
        let ticket = b1.commit(batch);
        b1.wait(ticket).unwrap();
        b1.flush_pipeline_archive();
    }

    let meta = std::fs::metadata(&archive_path).expect("flushed MTLBinaryArchive must exist");
    assert!(meta.len() > 0, "flushed MTLBinaryArchive must be non-empty");

    // Second boot: reopen the same archive path and execute the same kernel.
    {
        let b2 = metal_with_pipeline_cache(PipelineCacheMode::Path(archive_path.clone())).unwrap();
        assert_eq!(b2.pipeline_archive_path(), Some(archive_path.as_path()));
        let p2 = b2.pipeline(&def, &inst).unwrap();
        let inp = View::new(b2.alloc(16, BufKind::Scratch).unwrap(), Elem::F32, 4);
        let out = View::new(b2.alloc(16, BufKind::Scratch).unwrap(), Elem::F32, 4);
        let in_bytes: Vec<u8> = [10.0f32, 20.0, 30.0, 40.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        b2.write(&inp.buf, 0, &in_bytes).unwrap();
        let mut batch = b2.begin();
        b2.dispatch(
            &mut batch,
            &Launch {
                pipeline: &p2,
                inputs: &[Arg::Buf(&inp)],
                outputs: &[&out],
                grid: [4, 1, 1],
                group: [4, 1, 1],
            },
        )
        .unwrap();
        let ticket = b2.commit(batch);
        b2.wait(ticket).unwrap();
        let mut got = [0u8; 16];
        b2.read(&out.buf, 0, &mut got).unwrap();
        let got_f32: Vec<f32> = got
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert_eq!(got_f32, vec![11.0, 21.0, 31.0, 41.0]);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
