#![cfg(target_os = "macos")]
//! Track T1 (`bl5-t1-multislot-attn`) Metal GPU verification:
//! 1. Strict 0-ULP byte-exact (`u32` bit-equality) parity of `attend_multi::decode_multi` and
//!    `attend_multi::decode_with_hfull_multi` vs looping single-slot `attend::decode` /
//!    `attend::decode_tree` / `attend::decode_with_hfull` across:
//!    - `C ∈ {2, 3, 4, 5, 6, 8, 12}` concurrent slots;
//!    - BF16 & F16 sliding (`window = 1024`) AND Q8 full (`QG = 128`, `window = 0`);
//!    - `q` in both `F16` and `F32`, `HAS_G = true/false`, `out` in `F32` and `BF16`;
//!    - Heterogeneous `pos0_i` (all `nch = 1` `SINGLE = true`, mixed `nch = 1` + `nch > 1`,
//!      ring wrap-around `pos0 > cap`, non-zero `origin`, AND mixed T3 adaptive chunk tiers
//!      `<= 32K / 48K / 96K / 192K` + mixed `nch < 64` / `nch >= 64` combine fold orders);
//!    - Heterogeneous `rows_i ∈ {1, 4, 6, 8, 12, 16}` (exercising both narrow and wide occupancy
//!      partitioning);
//!    - Mixed plain chain + branching `VerifyTree` (`IK_TREE = true`) in the same launch, plus
//!      non-contiguous `row_off` holes;
//!    - Fused `combine_hfull_multi` HR-NAX `(x_rot, c_out)` 0-ULP parity.
//! 2. End-to-end multi-slot Inkling 2 `hd = 128` toy `Model::step_trees_batch_with_topk_stats`
//!    parity across `C = 4` and `C = 8` slots for both `Elem::BF16` and `Elem::U8` (Q8) KV.
//! 3. `HwClass::Simd` (`HIVE_HRNAX_HW=simd`) guard: `is_slot_eligible == false` and clean
//!    0-ULP fallback.

mod modelkit;

use std::process::Command;
use std::sync::Arc;

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, MetalBackend, ScratchPool, View, metal};
use hrnax_format::Tier;
use model_common::source::PlainTensor;
use model_inkling2::attend::{
    self, AttnIn, Geometry, KvSrc, Q8Scales, can_combine_hfull_for_store, decode_chunk_for_store,
    decode_nch_for_store,
};
use model_inkling2::attend_multi::{
    MultiSlotIn, decode_multi, decode_with_hfull_multi, is_slot_eligible,
};
use model_inkling2::gpu::Kit;
use model_inkling2::tree::{TreeRun, VerifyTree};
use model_inkling2::{BatchSlotIn, Input, Logits, Model, ModelOpts, TextConfig};
use ops::Ops;
use safetensors_mmap::Dtype;

fn fresh_kit() -> (
    Arc<MetalBackend>,
    ScratchPool<MetalBackend>,
    Kit<MetalBackend>,
) {
    let b = Arc::new(metal().expect("Metal device"));
    let pool = ScratchPool::fine();
    let ops = Arc::new(Ops::new(Arc::clone(&b), pool.clone()).expect("Ops"));
    (b, pool, Kit::new(ops))
}

fn upload_f32(b: &MetalBackend, elem: Elem, vals: &[f32]) -> View<MetalBackend> {
    let raw = host::encode_f32(elem, vals);
    let buf = b.alloc(raw.len().max(4) as u64, BufKind::Scratch).unwrap();
    b.write(&buf, 0, &raw).unwrap();
    View::new(buf, elem, vals.len() as u64)
}

fn upload_u8(b: &MetalBackend, raw: &[u8]) -> View<MetalBackend> {
    let buf = b.alloc(raw.len().max(4) as u64, BufKind::Scratch).unwrap();
    b.write(&buf, 0, raw).unwrap();
    View::new(buf, Elem::U8, raw.len() as u64)
}

fn upload_u32(b: &MetalBackend, vals: &[u32]) -> View<MetalBackend> {
    let raw = host::u32_bytes(vals);
    let buf = b.alloc(raw.len().max(4) as u64, BufKind::Scratch).unwrap();
    b.write(&buf, 0, &raw).unwrap();
    View::new(buf, Elem::U32, vals.len() as u64)
}

fn alloc_out(b: &MetalBackend, elem: Elem, elems: u64) -> View<MetalBackend> {
    let bytes = elems * elem.size() as u64;
    let buf = b.alloc(bytes.max(4), BufKind::Scratch).unwrap();
    View::new(buf, elem, elems)
}

fn read_bytes(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<u8> {
    let mut raw = vec![0u8; v.bytes() as usize];
    b.read(&v.buf, v.offset, &mut raw).unwrap();
    raw
}

fn read_f32(b: &MetalBackend, v: &View<MetalBackend>) -> Vec<f32> {
    host::decode_f32(v.elem, &read_bytes(b, v))
}

fn seed_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let u = ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
            u * scale
        })
        .collect()
}

fn seed_su_inv(b: &MetalBackend, k_dim: u32, seed: u64) -> View<MetalBackend> {
    let mut x = seed | 1;
    let vals: Vec<f32> = (0..k_dim)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            let sign = if (x & 1) == 0 { -1.0f32 } else { 1.0f32 };
            let mag = 0.75 + 0.5 * (((x >> 40) as f32) / (1u64 << 24) as f32);
            sign * mag
        })
        .collect();
    upload_f32(b, Elem::F16, &vals)
}

fn build_float_kv(
    b: &MetalBackend,
    g: &Geometry,
    elem: Elem,
    cap: u32,
    origin: u32,
    seed: u64,
) -> KvSrc<MetalBackend> {
    let total_elems = cap as usize * (g.hkv * g.hd) as usize;
    let k_vals = seed_f32(seed ^ 0x1111, total_elems, 0.35);
    let v_vals = seed_f32(seed ^ 0x2222, total_elems, 0.35);
    KvSrc {
        k: upload_f32(b, elem, &k_vals),
        v: upload_f32(b, elem, &v_vals),
        cap,
        origin,
        scales: None,
    }
}

fn build_q8_kv(
    b: &MetalBackend,
    g: &Geometry,
    cap: u32,
    origin: u32,
    qg: u32,
    seed: u64,
) -> KvSrc<MetalBackend> {
    let row_elems = (g.hkv * g.hd) as usize;
    let total_elems = cap as usize * row_elems;
    let total_groups = total_elems / qg as usize;
    let mut k_codes = vec![0u8; total_elems];
    let mut v_codes = vec![0u8; total_elems];
    let mut x = seed | 1;
    for (kc, vc) in k_codes.iter_mut().zip(v_codes.iter_mut()) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let a = (((x >> 48) & 0xff) as i32 - 128).clamp(-127, 127) as i8;
        let c = (((x >> 40) & 0xff) as i32 - 128).clamp(-127, 127) as i8;
        *kc = a as u8;
        *vc = c as u8;
    }
    let mut k_scales = vec![0.0f32; total_groups];
    let mut v_scales = vec![0.0f32; total_groups];
    for (ks, vs) in k_scales.iter_mut().zip(v_scales.iter_mut()) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let u1 = ((x >> 48) & 0xffff) as f32 / 65536.0;
        let u2 = ((x >> 32) & 0xffff) as f32 / 65536.0;
        *ks = 0.002 + 0.004 * u1;
        *vs = 0.002 + 0.004 * u2;
    }
    KvSrc {
        k: upload_u8(b, &k_codes),
        v: upload_u8(b, &v_codes),
        cap,
        origin,
        scales: Some(Q8Scales {
            k: upload_f32(b, Elem::F32, &k_scales),
            v: upload_f32(b, Elem::F32, &v_scales),
            group: qg,
        }),
    }
}

struct UploadedTree {
    max_depth: u32,
    n_paths: u32,
    depths: View<MetalBackend>,
    conv_src: View<MetalBackend>,
    leaf_masks: View<MetalBackend>,
    path_nodes: View<MetalBackend>,
    path_max_depth: View<MetalBackend>,
}

impl UploadedTree {
    fn from_tree(b: &MetalBackend, tree: &VerifyTree) -> Self {
        Self {
            max_depth: tree.max_depth,
            n_paths: tree.n_paths,
            depths: upload_u32(b, &tree.depths),
            conv_src: upload_u32(b, &vec![0u32; tree.conv_src.len()]),
            leaf_masks: upload_u32(b, &tree.leaf_masks),
            path_nodes: upload_u32(b, &tree.path_nodes),
            path_max_depth: upload_u32(b, &tree.path_max_depth),
        }
    }

    fn as_run(&self) -> TreeRun<'_, MetalBackend> {
        TreeRun {
            max_depth: self.max_depth,
            n_paths: self.n_paths,
            depths: &self.depths,
            conv_src: &self.conv_src,
            leaf_masks: &self.leaf_masks,
            path_nodes: &self.path_nodes,
            path_max_depth: &self.path_max_depth,
        }
    }
}

fn assert_bytes_exact(got: &[u8], want: &[u8], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: byte length mismatch");
    if got != want {
        let mut first_diff = None;
        for (i, (&a, &b)) in got
            .as_chunks::<4>()
            .0
            .iter()
            .zip(want.as_chunks::<4>().0.iter())
            .enumerate()
        {
            if a != b {
                let fa = f32::from_le_bytes(a);
                let fb = f32::from_le_bytes(b);
                first_diff = Some((i, fa, fa.to_bits(), fb, fb.to_bits()));
                break;
            }
        }
        panic!("{ctx}: 0-ULP mismatch; first diff word = {first_diff:?}");
    }
}

/// Runs `decode_multi` (and optionally `decode_with_hfull_multi`) vs looping single-slot
/// `attend::decode*` and asserts strict 0-ULP byte equality on every active slot's output slice.
#[allow(clippy::too_many_arguments)]
fn verify_multislot_case(
    b: &MetalBackend,
    kit: &Kit<MetalBackend>,
    g: &Geometry,
    q_elem: Elem,
    out_elem: Elem,
    has_gate: bool,
    test_hfull: bool,
    srcs: &[KvSrc<MetalBackend>],
    row_offs: &[u32],
    rows_list: &[u32],
    pos0_list: &[u32],
    trees: &[Option<UploadedTree>],
    seed: u64,
    label: &str,
) {
    let c = srcs.len();
    assert_eq!(row_offs.len(), c);
    assert_eq!(rows_list.len(), c);
    assert_eq!(pos0_list.len(), c);
    assert_eq!(trees.len(), c);

    let span_rows = row_offs
        .iter()
        .zip(rows_list.iter())
        .map(|(&o, &r)| o + r)
        .max()
        .unwrap_or(0);
    let q_stride = u64::from(g.hq) * u64::from(g.hd);
    let r_stride = u64::from(g.hq) * u64::from(g.dr);
    let s_stride = u64::from(g.hq);

    let q = upload_f32(
        b,
        q_elem,
        &seed_f32(
            seed ^ 0xa001,
            (u64::from(span_rows) * q_stride) as usize,
            0.35,
        ),
    );
    let r = upload_f32(
        b,
        Elem::F32,
        &seed_f32(
            seed ^ 0xa002,
            (u64::from(span_rows) * r_stride) as usize,
            0.3,
        ),
    );
    let relp = upload_f32(
        b,
        Elem::F32,
        &seed_f32(seed ^ 0xa003, (g.dr * g.rel_len) as usize, 0.2),
    );
    let sink = upload_f32(
        b,
        Elem::F32,
        &seed_f32(
            seed ^ 0xa004,
            (u64::from(span_rows) * s_stride) as usize,
            0.5,
        ),
    );
    let gate_view = has_gate.then(|| {
        upload_f32(
            b,
            Elem::F32,
            &seed_f32(
                seed ^ 0xa005,
                (u64::from(span_rows) * q_stride) as usize,
                0.4,
            ),
        )
    });
    let inp_all = AttnIn {
        q: &q,
        r: &r,
        relp: &relp,
        sink: &sink,
        gate: gate_view.as_ref(),
    };

    let ms_slots: Vec<MultiSlotIn<'_, MetalBackend>> = (0..c)
        .map(|i| MultiSlotIn {
            src: &srcs[i],
            row_off: row_offs[i],
            rows: rows_list[i],
            pos0: pos0_list[i],
            tree: trees[i].as_ref().map(UploadedTree::as_run),
        })
        .collect();

    let out_multi = alloc_out(b, out_elem, u64::from(span_rows) * q_stride);
    let out_ref = alloc_out(b, out_elem, u64::from(span_rows) * q_stride);

    let mut batch = b.begin();
    decode_multi(kit, &mut batch, g, &inp_all, &ms_slots, &out_multi).unwrap();
    for i in 0..c {
        let ro = u64::from(row_offs[i]);
        let ru = u64::from(rows_list[i]);
        let q_s = q.slice(ro * q_stride, ru * q_stride);
        let r_s = r.slice(ro * r_stride, ru * r_stride);
        let s_s = sink.slice(ro * s_stride, ru * s_stride);
        let g_s = gate_view
            .as_ref()
            .map(|gv| gv.slice(ro * q_stride, ru * q_stride));
        let sub_in = AttnIn {
            q: &q_s,
            r: &r_s,
            relp: &relp,
            sink: &s_s,
            gate: g_s.as_ref(),
        };
        let out_s = out_ref.slice(ro * q_stride, ru * q_stride);
        match &ms_slots[i].tree {
            Some(tr) => attend::decode_tree(
                kit,
                &mut batch,
                g,
                &srcs[i],
                &sub_in,
                pos0_list[i],
                rows_list[i],
                tr,
                &out_s,
            )
            .unwrap(),
            None => attend::decode(
                kit,
                &mut batch,
                g,
                &srcs[i],
                &sub_in,
                pos0_list[i],
                rows_list[i],
                &out_s,
            )
            .unwrap(),
        }
    }
    b.wait(b.commit(batch)).unwrap();

    let got_all = read_bytes(b, &out_multi);
    let ref_all = read_bytes(b, &out_ref);
    let row_bytes = (q_stride * out_elem.size() as u64) as usize;
    for i in 0..c {
        let s0 = row_offs[i] as usize * row_bytes;
        let s1 = (row_offs[i] + rows_list[i]) as usize * row_bytes;
        assert_bytes_exact(
            &got_all[s0..s1],
            &ref_all[s0..s1],
            &format!(
                "{label} decode_multi slot={i} rows={} pos0={} tree={}",
                rows_list[i],
                pos0_list[i],
                trees[i].is_some()
            ),
        );
    }

    if test_hfull {
        let all_can_hfull = (0..c).all(|i| {
            can_combine_hfull_for_store(
                g,
                pos0_list[i],
                rows_list[i],
                trees[i].as_ref().map(|t| t.max_depth),
                srcs[i].scales.is_some(),
            )
        });
        assert!(
            all_can_hfull,
            "{label}: test_hfull requested but slot cannot combine_hfull"
        );
        let k_dim = g.hq * g.hd;
        let su_inv = seed_su_inv(b, k_dim, seed ^ 0xb001);
        let x_rot_multi = alloc_out(b, Elem::F16, u64::from(span_rows) * u64::from(k_dim));
        let c_out_multi = alloc_out(b, Elem::F32, u64::from(span_rows));
        let x_rot_ref = alloc_out(b, Elem::F16, u64::from(span_rows) * u64::from(k_dim));
        let c_out_ref = alloc_out(b, Elem::F32, u64::from(span_rows));

        let mut batch = b.begin();
        decode_with_hfull_multi(
            kit,
            &mut batch,
            g,
            &inp_all,
            &ms_slots,
            &su_inv,
            &x_rot_multi,
            &c_out_multi,
        )
        .unwrap();
        for i in 0..c {
            let ro = u64::from(row_offs[i]);
            let ru = u64::from(rows_list[i]);
            let q_s = q.slice(ro * q_stride, ru * q_stride);
            let r_s = r.slice(ro * r_stride, ru * r_stride);
            let s_s = sink.slice(ro * s_stride, ru * s_stride);
            let g_s = gate_view
                .as_ref()
                .map(|gv| gv.slice(ro * q_stride, ru * q_stride));
            let sub_in = AttnIn {
                q: &q_s,
                r: &r_s,
                relp: &relp,
                sink: &s_s,
                gate: g_s.as_ref(),
            };
            let xr_s = x_rot_ref.slice(ro * q_stride, ru * q_stride);
            let co_s = c_out_ref.slice(ro, ru);
            attend::decode_with_hfull(
                kit,
                &mut batch,
                g,
                &srcs[i],
                &sub_in,
                pos0_list[i],
                rows_list[i],
                ms_slots[i].tree.as_ref(),
                &su_inv,
                &xr_s,
                &co_s,
            )
            .unwrap();
        }
        b.wait(b.commit(batch)).unwrap();

        let xr_got = read_bytes(b, &x_rot_multi);
        let xr_want = read_bytes(b, &x_rot_ref);
        let co_got = read_bytes(b, &c_out_multi);
        let co_want = read_bytes(b, &c_out_ref);
        let xr_row_bytes = (q_stride * 2) as usize;
        for i in 0..c {
            let x0 = row_offs[i] as usize * xr_row_bytes;
            let x1 = (row_offs[i] + rows_list[i]) as usize * xr_row_bytes;
            let c0 = row_offs[i] as usize * 4;
            let c1 = (row_offs[i] + rows_list[i]) as usize * 4;
            assert_bytes_exact(
                &xr_got[x0..x1],
                &xr_want[x0..x1],
                &format!("{label} hfull x_rot slot={i}"),
            );
            assert_bytes_exact(
                &co_got[c0..c1],
                &co_want[c0..c1],
                &format!("{label} hfull c_out slot={i}"),
            );
        }
    }
}

fn packed_row_offs(rows_list: &[u32]) -> Vec<u32> {
    let mut off = 0u32;
    rows_list
        .iter()
        .map(|&r| {
            let cur = off;
            off += r;
            cur
        })
        .collect()
}

#[test]
fn bf16_and_f16_sliding_multislot_zero_ulp_parity() {
    let (b, _pool, kit) = fresh_kit();
    assert!(kit.has_nax(), "Track T1 tests expect Apple M5 NAX hardware");
    let g = Geometry::inkling2_mini(true); // hq=24, hkv=8, hd=128, dr=16, rel_len=1024, window=1024
    let ring_cap = 1040u32; // window (1024) + spare (16)

    // Pre-build 12 distinct BF16 rings + 4 F16 rings.
    let bf16_srcs: Vec<KvSrc<MetalBackend>> = (0..12)
        .map(|i| build_float_kv(&b, &g, Elem::BF16, ring_cap, 0, 0x1000 + i as u64 * 97))
        .collect();
    let f16_srcs: Vec<KvSrc<MetalBackend>> = (0..4)
        .map(|i| build_float_kv(&b, &g, Elem::F16, ring_cap, 0, 0x2000 + i as u64 * 97))
        .collect();
    assert!(is_slot_eligible(&kit, &g, &bf16_srcs[0], 6));
    assert!(is_slot_eligible(&kit, &g, &f16_srcs[0], 8));

    // 1. C ∈ {2, 3, 4, 5, 6, 8, 12} with heterogeneous rows (1..=16) and heterogeneous pos0
    //    (including nch=1, nch>1, chunk boundaries, and ring wrap-around pos0 > cap).
    let rows_pattern = [1u32, 4, 6, 8, 12, 16, 4, 8, 6, 1, 12, 16];
    let pos0_pattern = [
        40u32, // nch=1 (within 0..128)
        125,   // crosses 128 boundary (nch=2)
        500,   // nch=4
        1020,  // crosses window=1024 boundary (nch=9)
        1500,  // ring wrap-around pos0 > cap=1040
        2500,  // deep ring wrap-around
        80,    // nch=1
        350,   // nch=3
        1040,  // exact ring_cap wrap
        2048,  // 2x window wrap
        110,   // crosses 128 with 12 rows -> nch=2
        1777,  // arbitrary wrap
    ];

    for c in [2usize, 3, 4, 5, 6, 8, 12] {
        let rows_list = &rows_pattern[..c];
        let pos0_list = &pos0_pattern[..c];
        let offs = packed_row_offs(rows_list);
        let trees: Vec<Option<UploadedTree>> = (0..c).map(|_| None).collect();
        verify_multislot_case(
            &b,
            &kit,
            &g,
            Elem::F16,
            Elem::F32,
            true,
            true,
            &bf16_srcs[..c],
            &offs,
            rows_list,
            pos0_list,
            &trees,
            0x3000 + c as u64,
            &format!("bf16_sliding_C{c}_f16q_gated"),
        );
    }

    // 2. All-nch == 1 batch (exercises SINGLE = true direct write, zero attn_combine_multi)
    //    with both HAS_G=false, out=BF16, and F32 Q.
    {
        let rows_list = [1u32, 4, 6, 8, 4, 6, 8, 1];
        let pos0_list = [10u32, 20, 50, 90, 110, 60, 0, 120];
        let offs = packed_row_offs(&rows_list);
        let trees: Vec<Option<UploadedTree>> = (0..8).map(|_| None).collect();
        verify_multislot_case(
            &b,
            &kit,
            &g,
            Elem::F32,
            Elem::BF16,
            false,
            true,
            &bf16_srcs[..8],
            &offs,
            &rows_list,
            &pos0_list,
            &trees,
            0x3100,
            "bf16_sliding_C8_all_nch1_nogate_bf16out",
        );
    }

    // 3. F16 store + non-zero origin + non-contiguous row_off holes (simulating 2-region slots in between).
    {
        let mut f16_with_origin = Vec::new();
        for i in 0..4 {
            f16_with_origin.push(build_float_kv(
                &b,
                &g,
                Elem::F16,
                ring_cap,
                512 * i as u32,
                0x3200 + i as u64 * 53,
            ));
        }
        let rows_list = [4u32, 8, 6, 12];
        let pos0_list = [600u32, 1600, 2200, 2700];
        let offs = [0u32, 8, 20, 30]; // deliberate holes at 4..8, 16..20, 26..30
        let trees: Vec<Option<UploadedTree>> = (0..4).map(|_| None).collect();
        verify_multislot_case(
            &b,
            &kit,
            &g,
            Elem::F16,
            Elem::F32,
            true,
            true,
            &f16_with_origin,
            &offs,
            &rows_list,
            &pos0_list,
            &trees,
            0x3300,
            "f16_sliding_C4_origin_holes",
        );
    }
}

#[test]
fn q8_full_multislot_zero_ulp_parity() {
    let (b, _pool, kit) = fresh_kit();
    assert!(kit.has_nax());
    let g = Geometry::inkling2_mini(false); // full visit: window = 0
    let cap = 2600u32;

    let q8_srcs: Vec<KvSrc<MetalBackend>> = (0..12)
        .map(|i| build_q8_kv(&b, &g, cap, 0, 128, 0x4000 + i as u64 * 73))
        .collect();
    assert!(is_slot_eligible(&kit, &g, &q8_srcs[0], 6));

    // 1. C ∈ {2, 3, 4, 5, 6, 8, 12} mixing nch == 1 and nch > 1, heterogeneous rows ∈ {1,4,6,8,12,16}
    //    and both F16 Q (Q_SPLIT=false) and F32 Q (Q_SPLIT=true).
    let rows_pattern = [1u32, 4, 6, 8, 12, 16, 6, 8, 4, 1, 12, 16];
    let pos0_pattern = [
        200u32, // nch=1 (exercises Q8 exp2 sink in combine_multi!)
        600,    // nch=2
        1200,   // nch=3
        2400,   // nch=5
        508,    // crosses chunk=512 boundary with 12 rows -> nch=2
        1800,   // nch=4
        100,    // nch=1
        2500,   // nch=5
        1024,   // exact chunk boundary
        450,    // nch=1
        1536,   // nch=4
        2048,   // nch=5
    ];

    for (ci, &c) in [2usize, 3, 4, 5, 6, 8, 12].iter().enumerate() {
        let q_elem = if ci % 2 == 0 { Elem::F16 } else { Elem::F32 };
        let has_gate = ci % 3 != 1;
        let rows_list = &rows_pattern[..c];
        let pos0_list = &pos0_pattern[..c];
        let offs = packed_row_offs(rows_list);
        let trees: Vec<Option<UploadedTree>> = (0..c).map(|_| None).collect();
        verify_multislot_case(
            &b,
            &kit,
            &g,
            q_elem,
            Elem::F32,
            has_gate,
            true,
            &q8_srcs[..c],
            &offs,
            rows_list,
            pos0_list,
            &trees,
            0x4100 + c as u64,
            &format!("q8_full_C{c}_{q_elem:?}_g{has_gate}"),
        );
    }

    // 2. All-nch == 1 Q8 batch (exercises Q8_COOP SINGLE = true direct write!) in both F16 and F32 Q.
    for q_elem in [Elem::F16, Elem::F32] {
        let rows_list = [1u32, 4, 6, 8, 6];
        let pos0_list = [16u32, 128, 300, 490, 500];
        let offs = packed_row_offs(&rows_list);
        let trees: Vec<Option<UploadedTree>> = (0..5).map(|_| None).collect();
        verify_multislot_case(
            &b,
            &kit,
            &g,
            q_elem,
            Elem::F32,
            true,
            true,
            &q8_srcs[..5],
            &offs,
            &rows_list,
            &pos0_list,
            &trees,
            0x4200 + u64::from(q_elem == Elem::F32),
            &format!("q8_full_C5_all_nch1_{q_elem:?}"),
        );
    }
}

#[test]
fn mixed_t3_adaptive_chunk_tiers_and_deep_combine_zero_ulp() {
    let (b, _pool, kit) = fresh_kit();
    assert!(kit.has_nax());
    // Exact Inkling 2 Mini GQA group (G=3), HD=128, DR=16, rel_len=1024, window=0, with hkv=1
    // so a 192K+ Q8 KV buffer stays ~25 MiB (two distinct sources ~50 MiB total).
    let g = Geometry {
        hq: 3,
        hkv: 1,
        hd: 128,
        dr: 16,
        rel_len: 1024,
        window: 0,
        scale: (1.0 / 128f64.sqrt()) as f32,
    };
    let cap = 196_640u32;
    let q8_a = build_q8_kv(&b, &g, cap, 0, 128, 0x5001);
    let q8_b = build_q8_kv(&b, &g, cap, 0, 128, 0x5002);

    // 5 slots in ONE single Q8 multi-slot launch spanning ALL 4 T3 adaptive chunk tiers AND
    // mixing nch == 1 (exp2 sink), nch < 64 (NSG=1), and nch == 64 (NSG=8)!
    let srcs = [q8_a.clone(), q8_b.clone(), q8_a.clone(), q8_b.clone(), q8_a];
    let rows_list = [4u32, 6, 8, 4, 8];
    let pos0_list = [
        300u32,  // chunk = 512,  nch = 1  (exp2 sink)
        16_000,  // chunk = 512,  nch = 32 (NSG = 1)
        32_752,  // chunk = 512,  nch = 64 (NSG = 8!)
        49_152,  // chunk = 1024, nch = 49 (1024 tier, NSG = 1)
        196_608, // chunk = 4096, nch = 49 (4096 tier, NSG = 1)
    ];
    let expected_chunks = [512u32, 512, 512, 1024, 4096];
    let expected_nchs = [1u32, 32, 64, 49, 49];
    for i in 0..5 {
        assert_eq!(
            decode_chunk_for_store(&g, pos0_list[i], rows_list[i], None, true),
            expected_chunks[i]
        );
        assert_eq!(
            decode_nch_for_store(&g, pos0_list[i], rows_list[i], None, true),
            expected_nchs[i]
        );
    }

    let offs = packed_row_offs(&rows_list);
    let trees: Vec<Option<UploadedTree>> = (0..5).map(|_| None).collect();
    for q_elem in [Elem::F16, Elem::F32] {
        verify_multislot_case(
            &b,
            &kit,
            &g,
            q_elem,
            Elem::F32,
            true,
            false, // pos0 > 16K exceeds MAX_COMBINE_HFULL_NCH
            &srcs,
            &offs,
            &rows_list,
            &pos0_list,
            &trees,
            0x5100 + u64::from(q_elem == Elem::F32),
            &format!("q8_mixed_t3_tiers_{q_elem:?}"),
        );
    }
    drop(srcs);

    // Also test BF16 full mixed T3 tiers (chunk = 512, 1024, 2048 + nch = 1, 64, 49) in ONE launch!
    let cap_bf16 = 98_350u32; // ~25 MiB at hkv=1
    let bf_a = build_float_kv(&b, &g, Elem::BF16, cap_bf16, 0, 0x5201);
    let bf_srcs = [bf_a.clone(), bf_a.clone(), bf_a.clone(), bf_a];
    let bf_rows = [1u32, 8, 6, 4];
    let bf_pos0 = [100u32, 32_752, 49_152, 98_304]; // chunks: 512(nch=1), 512(nch=64), 1024(nch=49), 2048(nch=49)
    let bf_offs = packed_row_offs(&bf_rows);
    let bf_trees: Vec<Option<UploadedTree>> = (0..4).map(|_| None).collect();
    verify_multislot_case(
        &b,
        &kit,
        &g,
        Elem::F16,
        Elem::F32,
        true,
        false,
        &bf_srcs,
        &bf_offs,
        &bf_rows,
        &bf_pos0,
        &bf_trees,
        0x5300,
        "bf16_full_mixed_t3_tiers",
    );
}

#[test]
fn mixed_chain_and_branching_verify_tree_zero_ulp_parity() {
    let (b, _pool, kit) = fresh_kit();
    assert!(kit.has_nax());

    // Diverse branching tree topologies across narrow (<=8) and wide (9..=16) rows.
    let tree4 = VerifyTree::from_parents(&[u32::MAX, 0, 0, 1]).unwrap();
    let tree8 = VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 0, 4, 1, 4]).unwrap();
    let tree12 = VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 3, 0, 5, 6, 1, 8, 5, 2]).unwrap();
    let tree16 =
        VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 3, 4, 0, 6, 7, 8, 1, 10, 2, 12, 6, 7])
            .unwrap();

    // 1. BF16 sliding C=8 mixing chains (`None`) and branching trees (`tree4/8/12/16`) across
    //    chunk edges, window edges, and ring wrap-around.
    {
        let g = Geometry::inkling2_mini(true);
        let cap = 1040u32;
        let srcs: Vec<KvSrc<MetalBackend>> = (0..8)
            .map(|i| build_float_kv(&b, &g, Elem::BF16, cap, 0, 0x6000 + i as u64 * 41))
            .collect();
        let rows_list = [4u32, 8, 6, 12, 16, 1, 8, 12];
        let pos0_list = [126u32, 250, 1022, 1400, 2200, 60, 125, 1900];
        let offs = packed_row_offs(&rows_list);
        let trees = vec![
            Some(UploadedTree::from_tree(&b, &tree4)),
            Some(UploadedTree::from_tree(&b, &tree8)),
            None, // chain lane mixed into IK_TREE launch
            Some(UploadedTree::from_tree(&b, &tree12)),
            Some(UploadedTree::from_tree(&b, &tree16)),
            None, // 1-row chain lane
            Some(UploadedTree::from_tree(&b, &tree8)),
            None, // 12-row wide chain lane mixed with wide trees
        ];
        verify_multislot_case(
            &b,
            &kit,
            &g,
            Elem::F16,
            Elem::F32,
            true,
            true,
            &srcs,
            &offs,
            &rows_list,
            &pos0_list,
            &trees,
            0x6100,
            "bf16_sliding_C8_mixed_chain_tree",
        );
    }

    // 2. Q8 full C=8 mixing chains and branching trees across chunk=512 boundaries, nch=1 + nch>1,
    //    and both F16 Q and F32 Q.
    {
        let g = Geometry::inkling2_mini(false);
        let cap = 2200u32;
        let srcs: Vec<KvSrc<MetalBackend>> = (0..8)
            .map(|i| build_q8_kv(&b, &g, cap, 0, 128, 0x6200 + i as u64 * 43))
            .collect();
        let rows_list = [4u32, 8, 6, 12, 16, 1, 8, 12];
        let pos0_list = [200u32, 510, 900, 1020, 1532, 120, 511, 2000];
        let offs = packed_row_offs(&rows_list);
        for q_elem in [Elem::F16, Elem::F32] {
            let trees = vec![
                Some(UploadedTree::from_tree(&b, &tree4)),
                Some(UploadedTree::from_tree(&b, &tree8)),
                None,
                Some(UploadedTree::from_tree(&b, &tree12)),
                Some(UploadedTree::from_tree(&b, &tree16)),
                None,
                Some(UploadedTree::from_tree(&b, &tree8)),
                None,
            ];
            verify_multislot_case(
                &b,
                &kit,
                &g,
                q_elem,
                Elem::F32,
                true,
                true,
                &srcs,
                &offs,
                &rows_list,
                &pos0_list,
                &trees,
                0x6300 + u64::from(q_elem == Elem::F32),
                &format!("q8_full_C8_mixed_chain_tree_{q_elem:?}"),
            );
        }
    }
}

// ---- End-to-end hd=128 Inkling 2 toy model multi-slot parity ----

struct ToyRng(u64);
impl ToyRng {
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

fn build_hd128_toy_model(kv: Elem) -> (Arc<MetalBackend>, Model<MetalBackend>) {
    const D: usize = 256;
    const VOCAB: usize = 256;
    const HQ: usize = 6;
    const HKV: usize = 2;
    const HD: usize = 128;
    const EXPERTS: usize = 4;
    const INTER: usize = 128;
    const WIN: usize = 128;

    let mut tc_json = modelkit::meta()["config"]["text_config"].clone();
    for (k, v) in [
        ("hidden_size", D as i64),
        ("num_hidden_layers", 4),
        ("vocab_size", VOCAB as i64),
        ("unpadded_vocab_size", 240),
        ("num_attention_heads", HQ as i64),
        ("num_key_value_heads", HKV as i64),
        ("head_dim", HD as i64),
        ("swa_num_attention_heads", HQ as i64),
        ("swa_num_key_value_heads", HKV as i64),
        ("swa_head_dim", HD as i64),
        ("sliding_window_size", WIN as i64),
        ("d_rel", 16),
        ("rel_extent", WIN as i64),
        ("n_routed_experts", EXPERTS as i64),
        ("num_experts_per_tok", 2),
        ("intermediate_size", INTER as i64),
        ("n_layers_per_attn_res_block", 2),
        ("log_scaling_n_floor", 32),
    ] {
        tc_json[k] = serde_json::json!(v);
    }
    tc_json["local_layer_ids"] = serde_json::json!([0, 1, 2]);
    tc_json["loop_config"] = serde_json::json!({
        "core_start": 1,
        "core_end": 3,
        "num_passes": 2,
        "gate_rank": 16,
        "is_varloop": false
    });
    let cfg = TextConfig::from_json(&tc_json).unwrap();

    let mut s = modelkit::MapSource::default();
    let mut r = ToyRng(0x7711_2233_4455_6677);
    let inv = |n: usize| 1.0 / (n as f32).sqrt();
    let bf = Dtype::BF16;
    let put = |s: &mut modelkit::MapSource, name: &str, dt: Dtype, sh: &[usize], vals: Vec<f32>| {
        let shape: Vec<u64> = sh.iter().map(|&x| x as u64).collect();
        s.plains
            .insert(name.into(), PlainTensor::from_f32(dt, &shape, &vals));
    };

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
    let nc = cfg.core_end - cfg.core_start;
    for name in [
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
    ] {
        put(
            &mut s,
            &format!("model.llm.{name}"),
            Dtype::F32,
            &[2 * nc, D],
            r.vals(2 * nc * D, 0.5, 0.0),
        );
    }
    s.hrnax_linears.insert(
        "model.llm.unembed".into(),
        modelkit::hrnax_lin(1, D as u32, VOCAB as u32, Tier::T8),
    );
    let bank_t4 = modelkit::hrnax_bank(200, EXPERTS as u32, D as u32, INTER as u32, Tier::T4);
    let mut seed = 100u64;
    let q_w = HQ * HD;
    let kv_w = HKV * HD;
    let r_w = HQ * 16;
    for l in 0..cfg.layers {
        let p = format!("model.llm.layers.{l}.");
        let sliding = cfg.sliding(l);
        for (name, in_f, out_f) in [
            ("wq_du", D, q_w),
            ("wk_dv", D, kv_w),
            ("wv_dv", D, kv_w),
            ("wr_du", D, r_w),
            ("wo_ud", q_w, D),
            ("gate_attn", D, q_w),
        ] {
            seed += 1;
            s.hrnax_linears.insert(
                format!("{p}attn.{name}"),
                modelkit::hrnax_lin(seed, in_f as u32, out_f as u32, Tier::T8),
            );
        }
        put(
            &mut s,
            &format!("{p}attn.attn_sink_proj.weight"),
            bf,
            &[HQ, D],
            r.vals(HQ * D, inv(D), 0.0),
        );
        put(
            &mut s,
            &format!("{p}attn.q_l2_clip.scale"),
            bf,
            &[HQ, HD],
            r.vals(HQ * HD, 0.5, 1.5),
        );
        put(
            &mut s,
            &format!("{p}attn.rel_l2_clip.scale"),
            bf,
            &[HQ, 16],
            r.vals(HQ * 16, 0.5, 1.5),
        );
        put(
            &mut s,
            &format!("{p}attn.rel_logits_proj.proj"),
            bf,
            &[16, WIN],
            r.vals(16 * WIN, 0.3, 0.0),
        );
        for cn in ["k", "v"] {
            if sliding {
                put(
                    &mut s,
                    &format!("{p}attn.{cn}_sconv.weight"),
                    bf,
                    &[kv_w, 1, 4],
                    r.vals(kv_w * 4, 0.5, 0.0),
                );
            } else {
                put(
                    &mut s,
                    &format!("{p}attn.{cn}_sconv.static_w"),
                    bf,
                    &[4, kv_w],
                    r.vals(kv_w * 4, 0.5, 0.0),
                );
                put(
                    &mut s,
                    &format!("{p}attn.{cn}_sconv.weight_proj"),
                    bf,
                    &[HKV * 4, D],
                    r.vals(HKV * 4 * D, inv(D), 0.0),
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
        for name in ["attn_sconv", "mlp_sconv"] {
            put(
                &mut s,
                &format!("{p}{name}.weight"),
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
            vec![-3.0, -1.0, 1.0, 3.0],
        );
        s.hrnax_banks
            .insert(format!("{p}mlp.experts"), bank_t4.clone());
        if cfg.in_core(l) {
            for cn in ["attn", "k", "v", "mlp"] {
                let q = format!("{p}controllers.{cn}.");
                put(
                    &mut s,
                    &format!("{q}down_weight"),
                    bf,
                    &[16, 2 * D],
                    r.vals(32 * D, inv(2 * D), 0.0),
                );
                put(
                    &mut s,
                    &format!("{q}forget_weight"),
                    bf,
                    &[D, 16],
                    r.vals(16 * D, 0.125, 0.0),
                );
                put(
                    &mut s,
                    &format!("{q}gain_weight"),
                    bf,
                    &[D, 16],
                    r.vals(16 * D, 0.125, 0.0),
                );
            }
        }
        if l > 0 {
            let name = format!("model.llm.attn_res.attn_queries.{}", l - 1);
            if sliding {
                put(&mut s, &name, Dtype::F32, &[D], r.vals(D, 0.5, 0.0));
            } else {
                put(&mut s, &name, Dtype::F32, &[3, D], r.vals(3 * D, 0.5, 0.0));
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

    let cx = modelkit::fresh_cx();
    let bk = Arc::clone(cx.backend());
    let opts = ModelOpts { kv, act: Elem::F16 };
    let model = Model::load(cfg, &s, cx, opts).unwrap();
    (bk, model)
}

fn det_tokens(seed: u64, len: usize, vocab: usize) -> Vec<u32> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            x = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
            ((x >> 32) as u32) % (vocab as u32)
        })
        .collect()
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e2, mut s2) = (0.0f64, 0.0f64);
    for (&x, &y) in got.iter().zip(want.iter()) {
        assert!(x.is_finite() && y.is_finite());
        let d = f64::from(x) - f64::from(y);
        e2 += d * d;
        s2 += f64::from(y) * f64::from(y);
    }
    (e2 / s2.max(1e-300)).sqrt()
}

#[test]
fn end_to_end_inkling2_hd128_model_multislot_batch_parity() {
    let tree4 = VerifyTree::from_parents(&[u32::MAX, 0, 0, 1]).unwrap();
    let tree6 = VerifyTree::from_parents(&[u32::MAX, 0, 1, 2, 0, 4]).unwrap();

    for kv in [Elem::BF16, Elem::U8] {
        let (bk, model) = build_hd128_toy_model(kv);
        let vocab = model.cfg.unpadded_vocab;

        // Test 1: C = 4 slots with mixed chain + branching tree, heterogeneous prompt lengths
        //         (including ring wrap-around > window=128!), total M = 15 <= 16 -> STRICT 0-ULP!
        {
            let prompt_lens = [15usize, 140, 64, 210];
            let step_rows = [4usize, 6, 4, 1];
            let use_trees = [Some(&tree4), Some(&tree6), None, None];
            let prompts: Vec<Vec<u32>> = (0..4)
                .map(|i| det_tokens(0x8000 + i as u64 * 17, prompt_lens[i], vocab))
                .collect();
            let drafts: Vec<Vec<u32>> = (0..4)
                .map(|i| det_tokens(0x8100 + i as u64 * 29, step_rows[i], vocab))
                .collect();

            // Solo reference (C = 1, never enters multi-slot attention).
            let mut ref_logits = Vec::new();
            let mut ref_argmax = Vec::new();
            for i in 0..4 {
                let mut sl = model.new_slot(300).unwrap();
                let _ = model
                    .prefill(&mut sl, &Input::text(&prompts[i]), Logits::None, None)
                    .unwrap();
                let out = model
                    .step_tree_with_topk_stats(
                        &mut sl,
                        &Input::text(&drafts[i]),
                        use_trees[i],
                        None,
                    )
                    .unwrap();
                ref_logits.push(read_bytes(&bk, &out.logits));
                ref_argmax.push(out.argmax);
            }

            // Batched multi-slot execution (C = 4 -> multi-slot attention across all 6 visits!).
            let mut slots: Vec<_> = (0..4).map(|_| model.new_slot(300).unwrap()).collect();
            for i in 0..4 {
                let _ = model
                    .prefill(&mut slots[i], &Input::text(&prompts[i]), Logits::None, None)
                    .unwrap();
            }
            let mut batch_in: Vec<BatchSlotIn<'_, '_, MetalBackend>> = slots
                .iter_mut()
                .enumerate()
                .map(|(i, slot)| BatchSlotIn {
                    slot,
                    ids: &drafts[i],
                    tree: use_trees[i],
                    taps: None,
                })
                .collect();
            let got = model
                .step_trees_batch_with_topk_stats(&mut batch_in)
                .unwrap();
            for i in 0..4 {
                assert_eq!(
                    got[i].argmax, ref_argmax[i],
                    "kv={kv:?} C=4 slot={i} argmax"
                );
                assert_bytes_exact(
                    &read_bytes(&bk, &got[i].logits),
                    &ref_logits[i],
                    &format!("e2e kv={kv:?} C=4 M=15 slot={i}"),
                );
            }
        }

        // Test 2: C = 8 slots x 2 rows (M = 16 <= 16) -> STRICT 0-ULP across 8-lane sliding & 4+4 Q8!
        {
            let prompt_lens = [12usize, 145, 70, 220, 35, 160, 95, 185];
            let prompts: Vec<Vec<u32>> = (0..8)
                .map(|i| det_tokens(0x8200 + i as u64 * 23, prompt_lens[i], vocab))
                .collect();
            let drafts: Vec<Vec<u32>> = (0..8)
                .map(|i| det_tokens(0x8300 + i as u64 * 31, 2, vocab))
                .collect();

            let mut ref_logits = Vec::new();
            let mut ref_argmax = Vec::new();
            for i in 0..8 {
                let mut sl = model.new_slot(300).unwrap();
                let _ = model
                    .prefill(&mut sl, &Input::text(&prompts[i]), Logits::None, None)
                    .unwrap();
                let out = model
                    .step_tree_with_topk_stats(&mut sl, &Input::text(&drafts[i]), None, None)
                    .unwrap();
                ref_logits.push(read_bytes(&bk, &out.logits));
                ref_argmax.push(out.argmax);
            }

            let mut slots: Vec<_> = (0..8).map(|_| model.new_slot(300).unwrap()).collect();
            for i in 0..8 {
                let _ = model
                    .prefill(&mut slots[i], &Input::text(&prompts[i]), Logits::None, None)
                    .unwrap();
            }
            let mut batch_in: Vec<BatchSlotIn<'_, '_, MetalBackend>> = slots
                .iter_mut()
                .enumerate()
                .map(|(i, slot)| BatchSlotIn {
                    slot,
                    ids: &drafts[i],
                    tree: None,
                    taps: None,
                })
                .collect();
            let got = model
                .step_trees_batch_with_topk_stats(&mut batch_in)
                .unwrap();
            for i in 0..8 {
                assert_eq!(
                    got[i].argmax, ref_argmax[i],
                    "kv={kv:?} C=8 M=16 slot={i} argmax"
                );
                assert_bytes_exact(
                    &read_bytes(&bk, &got[i].logits),
                    &ref_logits[i],
                    &format!("e2e kv={kv:?} C=8 M=16 slot={i}"),
                );
            }
        }

        // Test 3: C = 8 slots x 6-row branching trees (M = 48 > 16) -> compare per-row RMS.
        {
            let prompt_lens = [20usize, 150, 80, 200, 45, 175, 130, 240];
            let prompts: Vec<Vec<u32>> = (0..8)
                .map(|i| det_tokens(0x8400 + i as u64 * 37, prompt_lens[i], vocab))
                .collect();
            let drafts: Vec<Vec<u32>> = (0..8)
                .map(|i| det_tokens(0x8500 + i as u64 * 41, 6, vocab))
                .collect();

            let mut ref_logits = Vec::new();
            let mut ref_argmax = Vec::new();
            for i in 0..8 {
                let mut sl = model.new_slot(300).unwrap();
                let _ = model
                    .prefill(&mut sl, &Input::text(&prompts[i]), Logits::None, None)
                    .unwrap();
                let out = model
                    .step_tree_with_topk_stats(
                        &mut sl,
                        &Input::text(&drafts[i]),
                        Some(&tree6),
                        None,
                    )
                    .unwrap();
                ref_logits.push(read_f32(&bk, &out.logits));
                ref_argmax.push(out.argmax);
            }

            let mut slots: Vec<_> = (0..8).map(|_| model.new_slot(300).unwrap()).collect();
            for i in 0..8 {
                let _ = model
                    .prefill(&mut slots[i], &Input::text(&prompts[i]), Logits::None, None)
                    .unwrap();
            }
            let mut batch_in: Vec<BatchSlotIn<'_, '_, MetalBackend>> = slots
                .iter_mut()
                .enumerate()
                .map(|(i, slot)| BatchSlotIn {
                    slot,
                    ids: &drafts[i],
                    tree: Some(&tree6),
                    taps: None,
                })
                .collect();
            let got = model
                .step_trees_batch_with_topk_stats(&mut batch_in)
                .unwrap();
            for i in 0..8 {
                let g_f = read_f32(&bk, &got[i].logits);
                let rms = rel_rms(&g_f, &ref_logits[i]);
                assert_eq!(
                    got[i].argmax, ref_argmax[i],
                    "kv={kv:?} C=8 M=48 slot={i} argmax"
                );
                assert!(rms <= 5e-3, "kv={kv:?} C=8 M=48 slot={i}: rel_rms={rms:e}");
            }
        }
    }
}

#[test]
fn dispatch_count_reduction_verified_for_c8_sliding_and_q8_full() {
    let (b, _pool, kit) = fresh_kit();
    assert!(kit.has_nax());

    // 1. C = 8 BF16 sliding (window = 1024, rows = 6):
    //    Per-slot: 8 * (1 part + 1 combine_hfull) = 16 dispatches.
    //    Multi-slot: 1 part_multi + 1 combine_hfull_multi = 2 dispatches (8x reduction!).
    {
        let g = Geometry::inkling2_mini(true);
        let cap = 1040u32;
        let srcs: Vec<KvSrc<MetalBackend>> = (0..8)
            .map(|i| build_float_kv(&b, &g, Elem::BF16, cap, 0, 0xa100 + i as u64))
            .collect();
        let rows_list = [6u32; 8];
        let pos0_list = [200u32, 400, 600, 800, 1020, 1200, 1400, 1600];
        let offs = packed_row_offs(&rows_list);
        let span = 48u64;
        let q_stride = u64::from(g.hq) * u64::from(g.hd);
        let r_stride = u64::from(g.hq) * u64::from(g.dr);
        let q = upload_f32(&b, Elem::F16, &seed_f32(1, (span * q_stride) as usize, 0.3));
        let r = upload_f32(&b, Elem::F32, &seed_f32(2, (span * r_stride) as usize, 0.3));
        let relp = upload_f32(
            &b,
            Elem::F32,
            &seed_f32(3, (g.dr * g.rel_len) as usize, 0.2),
        );
        let sink = upload_f32(
            &b,
            Elem::F32,
            &seed_f32(4, (span * u64::from(g.hq)) as usize, 0.5),
        );
        let gate = upload_f32(&b, Elem::F32, &seed_f32(5, (span * q_stride) as usize, 0.4));
        let su_inv = seed_su_inv(&b, g.hq * g.hd, 6);
        let x_rot = alloc_out(&b, Elem::F16, span * q_stride);
        let c_out = alloc_out(&b, Elem::F32, span);
        let inp = AttnIn {
            q: &q,
            r: &r,
            relp: &relp,
            sink: &sink,
            gate: Some(&gate),
        };
        let ms: Vec<MultiSlotIn<'_, MetalBackend>> = (0..8)
            .map(|i| MultiSlotIn {
                src: &srcs[i],
                row_off: offs[i],
                rows: rows_list[i],
                pos0: pos0_list[i],
                tree: None,
            })
            .collect();
        let mut batch = b.begin();
        decode_with_hfull_multi(&kit, &mut batch, &g, &inp, &ms, &su_inv, &x_rot, &c_out).unwrap();
        let stats = b.wait(b.commit(batch)).unwrap();
        assert_eq!(
            stats.dispatches, 2,
            "C=8 BF16 sliding hfull expected 2 dispatches (1 part + 1 combine_hfull), got {}",
            stats.dispatches
        );
    }

    // 2. C = 8 Q8 full (window = 0, QG = 128, rows = 6):
    //    Per-slot: 8 * (1 qpack + 1 part + 1 combine) = 24 dispatches.
    //    Multi-slot (balanced 4 + 4): 2 qpack_multi + 2 part_multi + 1 combine_multi = 5 dispatches!
    {
        let g = Geometry::inkling2_mini(false);
        let cap = 2048u32;
        let srcs: Vec<KvSrc<MetalBackend>> = (0..8)
            .map(|i| build_q8_kv(&b, &g, cap, 0, 128, 0xa200 + i as u64))
            .collect();
        let rows_list = [6u32; 8];
        let pos0_list = [600u32, 800, 1000, 1200, 1400, 1600, 1800, 2000];
        let offs = packed_row_offs(&rows_list);
        let span = 48u64;
        let q_stride = u64::from(g.hq) * u64::from(g.hd);
        let r_stride = u64::from(g.hq) * u64::from(g.dr);
        let q = upload_f32(
            &b,
            Elem::F16,
            &seed_f32(11, (span * q_stride) as usize, 0.3),
        );
        let r = upload_f32(
            &b,
            Elem::F32,
            &seed_f32(12, (span * r_stride) as usize, 0.3),
        );
        let relp = upload_f32(
            &b,
            Elem::F32,
            &seed_f32(13, (g.dr * g.rel_len) as usize, 0.2),
        );
        let sink = upload_f32(
            &b,
            Elem::F32,
            &seed_f32(14, (span * u64::from(g.hq)) as usize, 0.5),
        );
        let gate = upload_f32(
            &b,
            Elem::F32,
            &seed_f32(15, (span * q_stride) as usize, 0.4),
        );
        let out = alloc_out(&b, Elem::F32, span * q_stride);
        let inp = AttnIn {
            q: &q,
            r: &r,
            relp: &relp,
            sink: &sink,
            gate: Some(&gate),
        };
        let ms: Vec<MultiSlotIn<'_, MetalBackend>> = (0..8)
            .map(|i| MultiSlotIn {
                src: &srcs[i],
                row_off: offs[i],
                rows: rows_list[i],
                pos0: pos0_list[i],
                tree: None,
            })
            .collect();
        let mut batch = b.begin();
        decode_multi(&kit, &mut batch, &g, &inp, &ms, &out).unwrap();
        let stats = b.wait(b.commit(batch)).unwrap();
        assert_eq!(
            stats.dispatches, 5,
            "C=8 Q8 full expected 5 dispatches (2 qpack + 2 part + 1 combine), got {}",
            stats.dispatches
        );
    }
}

#[test]
fn simd_hw_guard_falls_back_cleanly_zero_ulp() {
    let exe = std::env::current_exe().expect("test executable");
    let status = Command::new(&exe)
        .arg("--exact")
        .arg("simd_hw_guard_probe")
        .arg("--ignored")
        .env("HIVE_HRNAX_HW", "simd")
        .status()
        .expect("spawn simd_hw_guard_probe");
    assert!(status.success(), "simd_hw_guard_probe failed: {status}");
}

#[test]
#[ignore]
fn simd_hw_guard_probe() {
    let (b, _pool, kit) = fresh_kit();
    assert!(!kit.has_nax(), "HIVE_HRNAX_HW=simd must disable NAX");
    let g = Geometry::inkling2_mini(true);
    let srcs: Vec<KvSrc<MetalBackend>> = (0..4)
        .map(|i| build_float_kv(&b, &g, Elem::BF16, 1040, 0, 0x9000 + i as u64))
        .collect();
    assert!(!is_slot_eligible(&kit, &g, &srcs[0], 4));
    let rows_list = [1u32, 4, 6, 8];
    let pos0_list = [20u32, 200, 600, 1200];
    let offs = packed_row_offs(&rows_list);
    let trees: Vec<Option<UploadedTree>> = (0..4).map(|_| None).collect();
    verify_multislot_case(
        &b,
        &kit,
        &g,
        Elem::F16,
        Elem::F32,
        true,
        true,
        &srcs,
        &offs,
        &rows_list,
        &pos0_list,
        &trees,
        0x9100,
        "simd_fallback_C4",
    );
}
