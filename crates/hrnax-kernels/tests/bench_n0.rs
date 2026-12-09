//! Gate N0 (Plan N) silicon microbench: native NVFP4 / MXFP8 expert kernels and exact BF16
//! attention kernels vs same-run `T4`/`T8` baselines, Inkling 2 Mini shapes, synthetic weights only.
//!
//! Timing as `bench_shapes.rs`: batched reps per command buffer cycling disjoint weights larger
//! than the SLC, warm-up, then the median of 30 command buffers (GPU time per rep).
//!
//! A quiet guard runs first (brief §6): device, OS, commit, available memory, AC power; it refuses
//! to time if `rustc`, `cargo`, `clang` or `metal` runs (basename match, this process's own
//! ancestors excepted: the `cargo test` that launched it is waiting, not compiling) or any other
//! process holds more than 2 GiB. `N0_ALLOW_CONTENDED=1` times anyway and marks every line.
//!
//! Run: `cargo test -p hrnax-kernels --release --test bench_n0 -- --ignored --nocapture`
//! Guard only (no timing): `... --test bench_n0 n0_quiet_guard_only -- --ignored --nocapture`
//! Smoke (every kernel and configuration runs once; no figures printed, nothing timed):
//! `N0_SMOKE=1 ... --test bench_n0 bench_n0_gate -- --ignored --nocapture`

mod common;

use std::collections::{BTreeSet, HashMap};
use std::process::Command;
use std::time::Instant;

use common::n0::{NativeHost, fast_tw_bytes, fill_random, rand_native};
use gpu_rt::{Backend, Elem, MetalBackend, View};
use hrnax_format::Tier;
use hrnax_kernels::n0::n0_max_tiles;
use hrnax_kernels::routed::choose_prefill_nax_tile;
use hrnax_kernels::{
    Bf16DenseLinear, Bf16Proj, HfullGroup, HrnaxDenseLinear, HrnaxExpertBank, HrnaxKernels,
    N0Buckets, N0PrefillCfg, N0Tiles, NativeExpertMat, NativeFmt, Phase, RotatedInput, WaveProj,
    sort_slots,
};
use hrnax_ref::SplitMix64;

const WARMUP: usize = 5;
const ITERS: usize = 30;
const EXPERTS: u32 = 128;
const TOPK: u32 = 8;
const H: u32 = 2304;
const I: u32 = 1152;
const GIB: f64 = (1u64 << 30) as f64;

// =================================================================== quiet guard

#[derive(Clone, Debug, PartialEq)]
struct Proc {
    pid: u32,
    ppid: u32,
    rss_kb: u64,
    comm: String,
}

/// `ps -axo pid=,ppid=,rss=,comm=` lines.
fn parse_ps(text: &str) -> Vec<Proc> {
    let mut out = Vec::new();
    for l in text.lines() {
        let mut it = l.split_whitespace();
        let (Some(pid), Some(ppid), Some(rss)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        let comm = it.collect::<Vec<_>>().join(" ");
        let (Ok(pid), Ok(ppid), Ok(rss_kb)) = (pid.parse(), ppid.parse(), rss.parse()) else {
            continue;
        };
        out.push(Proc {
            pid,
            ppid,
            rss_kb,
            comm,
        });
    }
    out
}

fn basename(comm: &str) -> &str {
    comm.rsplit('/').next().unwrap_or(comm)
}

const COMPILERS: [&str; 4] = ["rustc", "cargo", "clang", "metal"];

fn ancestors(procs: &[Proc], me: u32) -> BTreeSet<u32> {
    let parent: HashMap<u32, u32> = procs.iter().map(|p| (p.pid, p.ppid)).collect();
    let mut out = BTreeSet::new();
    let mut cur = me;
    while let Some(&pp) = parent.get(&cur) {
        if pp == 0 || !out.insert(pp) {
            break;
        }
        cur = pp;
    }
    out
}

/// (compilers running outside `me` and its ancestors, ancestors that are compilers, processes
/// other than `me` above `limit_kb`).
fn classify(procs: &[Proc], me: u32, limit_kb: u64) -> (Vec<String>, Vec<String>, Vec<String>) {
    let anc = ancestors(procs, me);
    let mut comp = Vec::new();
    let mut anc_comp = Vec::new();
    let mut big = Vec::new();
    for p in procs {
        if p.pid == me {
            continue;
        }
        let base = basename(&p.comm);
        let desc = format!(
            "{base} (pid {}, {:.2} GiB)",
            p.pid,
            p.rss_kb as f64 / 1048576.0
        );
        if COMPILERS.contains(&base) {
            if anc.contains(&p.pid) {
                anc_comp.push(desc.clone());
            } else {
                comp.push(desc.clone());
            }
        }
        if p.rss_kb > limit_kb {
            big.push(desc);
        }
    }
    (comp, anc_comp, big)
}

/// Process list through libproc (used when `/bin/ps` is unavailable, e.g. inside a sandbox):
/// `(readable processes, pids that could not be read)`. Other users' and system processes may be
/// unreadable without privileges; the count is reported.
fn libproc_list() -> (Vec<Proc>, usize) {
    let mut pids = vec![0i32; 8192];
    // SAFETY: the buffer is valid for its full byte length.
    let n = unsafe {
        libc::proc_listallpids(
            pids.as_mut_ptr().cast(),
            (pids.len() * std::mem::size_of::<i32>()) as i32,
        )
    };
    if n <= 0 {
        return (Vec::new(), 0);
    }
    let mut out = Vec::new();
    let mut unreadable = 0usize;
    for &pid in &pids[..(n as usize).min(pids.len())] {
        if pid <= 0 {
            continue;
        }
        // SAFETY: zeroed plain-old-data structs, sizes passed exactly.
        let mut bsd: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let mut task: libc::proc_taskinfo = unsafe { std::mem::zeroed() };
        let rb = unsafe {
            libc::proc_pidinfo(
                pid,
                libc::PROC_PIDTBSDINFO,
                0,
                (&raw mut bsd).cast(),
                std::mem::size_of::<libc::proc_bsdinfo>() as i32,
            )
        };
        let rt = unsafe {
            libc::proc_pidinfo(
                pid,
                libc::PROC_PIDTASKINFO,
                0,
                (&raw mut task).cast(),
                std::mem::size_of::<libc::proc_taskinfo>() as i32,
            )
        };
        if rb <= 0 || rt <= 0 {
            unreadable += 1;
            continue;
        }
        let mut path = vec![0u8; 4096];
        // SAFETY: the buffer is valid for its full length.
        let lp = unsafe { libc::proc_pidpath(pid, path.as_mut_ptr().cast(), path.len() as u32) };
        let comm = if lp > 0 {
            String::from_utf8_lossy(&path[..lp as usize]).into_owned()
        } else {
            let raw: Vec<u8> = bsd
                .pbi_comm
                .iter()
                .take_while(|&&c| c != 0)
                .map(|&c| c as u8)
                .collect();
            String::from_utf8_lossy(&raw).into_owned()
        };
        out.push(Proc {
            pid: pid as u32,
            ppid: bsd.pbi_ppid,
            rss_kb: task.pti_resident_size / 1024,
            comm,
        });
    }
    (out, unreadable)
}

fn run_cmd(cmd: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd).args(args).output().ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Reclaimable memory from `vm_stat` text (`free − speculative + file-backed + purgeable` pages),
/// capped by physical RAM outside wired + compressor (the H0b gate's formula).
fn available_from_vm_stat(physical: u64, text: &str) -> Option<u64> {
    let page: u64 = text
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let mut free = None;
    let mut external = None;
    let (mut spec, mut purg, mut wired, mut comp) = (0u64, 0u64, 0u64, 0u64);
    for l in text.lines() {
        let parse = |prefix: &str| -> Option<u64> {
            l.strip_prefix(prefix)?
                .trim()
                .trim_end_matches('.')
                .parse()
                .ok()
        };
        if let Some(v) = parse("Pages free:") {
            free = Some(v);
        } else if let Some(v) = parse("Pages speculative:") {
            spec = v;
        } else if let Some(v) = parse("File-backed pages:") {
            external = Some(v);
        } else if let Some(v) = parse("Pages purgeable:") {
            purg = v;
        } else if let Some(v) = parse("Pages wired down:") {
            wired = v;
        } else if let Some(v) = parse("Pages occupied by compressor:") {
            comp = v;
        }
    }
    let reclaim = free?
        .saturating_sub(spec)
        .saturating_add(external?)
        .saturating_add(purg);
    let outside = physical.saturating_sub(wired.saturating_add(comp).saturating_mul(page));
    Some(reclaim.saturating_mul(page).min(outside))
}

struct Guard {
    quiet: bool,
    line: String,
    details: Vec<String>,
}

fn commit() -> String {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../..");
    let c = run_cmd("git", &["-C", dir, "rev-parse", "--short=12", "HEAD"])
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    let dirty = run_cmd("git", &["-C", dir, "status", "--porcelain"])
        .map(|s| !s.trim().is_empty())
        .unwrap_or(true);
    if dirty { format!("{c}+dirty") } else { c }
}

fn guard(b: &MetalBackend) -> Guard {
    let caps = b.caps();
    let phys: u64 = run_cmd("/usr/sbin/sysctl", &["-n", "hw.memsize"])
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0);
    let avail = run_cmd("/usr/bin/vm_stat", &[])
        .and_then(|t| available_from_vm_stat(phys, &t))
        .unwrap_or(0);
    let ac = run_cmd("/usr/bin/pmset", &["-g", "batt"]).map(|s| s.contains("'AC Power'"));
    let (procs, source) = match run_cmd("/bin/ps", &["-axo", "pid=,ppid=,rss=,comm="]) {
        Some(t) => (parse_ps(&t), "ps".to_string()),
        None => {
            let (p, unreadable) = libproc_list();
            let src = format!("libproc ({} readable, {unreadable} unreadable)", p.len());
            (p, src)
        }
    };
    let (comp, anc_comp, big) = classify(&procs, std::process::id(), 2 * 1024 * 1024);
    let quiet = !procs.is_empty() && comp.is_empty() && big.is_empty() && ac == Some(true);
    let (maj, min, pat) = caps.os_version;
    let line = format!(
        "guard: {} ({}), macOS {maj}.{min}.{pat}, commit {}, available {:.1} of {:.1} GiB, AC power {}, compilers {}, >2 GiB {} -> {}",
        caps.device_name,
        caps.arch_name,
        commit(),
        avail as f64 / GIB,
        phys as f64 / GIB,
        match ac {
            Some(true) => "yes",
            Some(false) => "NO",
            None => "unknown",
        },
        if comp.is_empty() {
            "none".to_string()
        } else {
            comp.join(", ")
        },
        if big.is_empty() {
            "none".to_string()
        } else {
            big.join(", ")
        },
        if quiet { "QUIET" } else { "CONTENDED" }
    );
    let mut details = vec![format!("  process list via {source}")];
    if !anc_comp.is_empty() {
        details.push(format!(
            "  (own ancestors, waiting on this test, not compiling: {})",
            anc_comp.join(", ")
        ));
    }
    if procs.is_empty() {
        details.push("  could not read the process list".into());
    }
    Guard {
        quiet,
        line,
        details,
    }
}

// =================================================================== timing + log

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(|a, b| a.total_cmp(b));
    let mid = xs.len() / 2;
    if xs.len().is_multiple_of(2) {
        0.5 * (xs[mid - 1] + xs[mid])
    } else {
        xs[mid]
    }
}

fn smoke() -> bool {
    std::env::var("N0_SMOKE").is_ok_and(|v| v == "1")
}

/// Median GPU µs per rep over `ITERS` command buffers of `reps` reps each (after `WARMUP`).
/// In smoke mode: one command buffer, result 1.0 (not a measurement).
fn time_us<F>(b: &MetalBackend, reps: usize, mut encode_rep: F) -> f64
where
    F: FnMut(&mut <MetalBackend as Backend>::Batch, usize),
{
    if smoke() {
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        b.wait(b.commit(batch)).unwrap();
        return 1.0;
    }
    for _ in 0..WARMUP {
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        b.wait(b.commit(batch)).unwrap();
    }
    let mut gpu = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let mut batch = b.begin();
        for r in 0..reps {
            encode_rep(&mut batch, r);
        }
        let st = b.wait(b.commit(batch)).unwrap();
        gpu.push(st.gpu_seconds * 1e6 / reps as f64);
    }
    median(gpu)
}

struct Log {
    mark: &'static str,
    bars: Vec<(String, String, String, bool)>,
}

impl Log {
    fn line(&self, s: impl AsRef<str>) {
        if smoke() {
            return;
        }
        println!("{}{}", s.as_ref(), self.mark);
    }
    fn bar(&mut self, case: String, value: String, bar: String, pass: bool) {
        self.bars.push((case, value, bar, pass));
    }
}

// =================================================================== fixtures

fn fast_bank(b: &MetalBackend, rng: &mut SplitMix64, tier: Tier) -> HrnaxExpertBank<MetalBackend> {
    let (e, h, i) = (EXPERTS as usize, H as usize, I as usize);
    let mut gu = vec![0u8; e * 2 * i * tier.row_bytes(H) as usize];
    let mut dn = vec![0u8; e * h * tier.row_bytes(I) as usize];
    fill_random(rng, &mut gu);
    fill_random(rng, &mut dn);
    let f16c = |len: usize, v: f32| -> Vec<u8> {
        let b2 = half::f16::from_f32(v).to_le_bytes();
        (0..len).flat_map(|_| b2).collect()
    };
    let bank = HrnaxExpertBank {
        experts: EXPERTS,
        hidden: H,
        inter: I,
        tier,
        codec: hrnax_format::BaseExpertCodec::T4,
        dl1_lut: None,
        gate_up_w: common::upload_bytes(b, Elem::U8, &gu),
        gate_up_s: common::upload_bytes(b, Elem::F16, &f16c(e * 2 * i, 0.005)),
        gate_up_su: common::upload_bytes(b, Elem::F16, &f16c(h, 1.0)),
        down_w: common::upload_bytes(b, Elem::U8, &dn),
        down_s: common::upload_bytes(b, Elem::F16, &f16c(e * h, 0.005)),
        down_su: common::upload_bytes(b, Elem::F16, &f16c(e * i, 1.0)),
    };
    bank.check().unwrap();
    bank
}

fn fast_dense(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    tier: Tier,
    k: u32,
    n: u32,
) -> HrnaxDenseLinear<MetalBackend> {
    let mut w = vec![0u8; n as usize * tier.row_bytes(k) as usize];
    fill_random(rng, &mut w);
    let s: Vec<u8> = (0..n)
        .flat_map(|i| half::f16::from_f32(0.004 + 0.0001 * (i % 16) as f32).to_le_bytes())
        .collect();
    let su: Vec<u8> = (0..k)
        .flat_map(|i| half::f16::from_f32(if i % 2 == 0 { 1.0 } else { -1.0 }).to_le_bytes())
        .collect();
    let lin = HrnaxDenseLinear {
        w: common::upload_bytes(b, Elem::U8, &w),
        s: common::upload_bytes(b, Elem::F16, &s),
        su: common::upload_bytes(b, Elem::F16, &su),
        in_features: k,
        out_features: n,
        tier,
    };
    lin.check().unwrap();
    lin
}

/// `rows` rows of `topk` ids covering exactly `distinct` experts, starting at `offset`.
fn ids_with_distinct(rows: u32, topk: u32, distinct: u32, offset: u32) -> Vec<u32> {
    let span = distinct - topk;
    let mut ids = Vec::new();
    for r in 0..rows {
        let base = if rows == 1 {
            0
        } else {
            (r * span) / (rows - 1)
        };
        for k in 0..topk {
            ids.push((offset + base + k) % EXPERTS);
        }
    }
    let mut u = ids.clone();
    u.sort_unstable();
    u.dedup();
    assert_eq!(u.len() as u32, distinct);
    ids
}

/// Zipf-like routing as `bench_prefill.rs` (`p ~ 1/(rank+4)^0.95`, shuffled ranks, distinct per row).
fn zipf_routing(rng: &mut SplitMix64, rows: u32) -> Vec<u32> {
    let e = EXPERTS as usize;
    let mut perm: Vec<u32> = (0..EXPERTS).collect();
    for i in (1..e).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    let mut cdf = Vec::with_capacity(e);
    let mut acc = 0.0f64;
    for r in 0..e {
        acc += 1.0 / ((r as f64) + 4.0).powf(0.95);
        cdf.push(acc);
    }
    for v in &mut cdf {
        *v /= acc;
    }
    let mut ids = Vec::new();
    let mut seen = vec![false; e];
    for _ in 0..rows {
        let mut chosen = Vec::new();
        while chosen.len() < TOPK as usize {
            let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
            let mut ex = perm[cdf.partition_point(|&c| c < u).min(e - 1)];
            while seen[ex as usize] {
                ex = (ex + 1) % EXPERTS;
            }
            seen[ex as usize] = true;
            chosen.push(ex);
        }
        for &ex in &chosen {
            seen[ex as usize] = false;
        }
        ids.extend(chosen);
    }
    ids
}

fn buckets_owned(b: &MetalBackend, nslots: u32, cap: u32) -> N0Buckets<MetalBackend> {
    let ns = nslots as usize;
    N0Buckets {
        b_exp: common::alloc_out(b, Elem::U32, ns),
        b_cnt: common::alloc_out(b, Elem::U32, ns),
        b_rows: common::alloc_out(b, Elem::U32, ns * cap as usize),
        b_slots: common::alloc_out(b, Elem::U32, ns * cap as usize),
        cap,
        nslots,
    }
}

fn tiles_owned(b: &MetalBackend, nslots: u32, tm: u32) -> N0Tiles<MetalBackend> {
    let mt = n0_max_tiles(nslots, EXPERTS, tm) as usize;
    N0Tiles {
        tile_exp: common::alloc_out(b, Elem::U32, mt),
        tile_off: common::alloc_out(b, Elem::U32, mt),
        tile_len: common::alloc_out(b, Elem::U32, mt),
        inv_ord: common::alloc_out(b, Elem::U32, nslots as usize),
        max_tiles: mt as u32,
        tm,
    }
}

fn rand_view(b: &MetalBackend, rng: &mut SplitMix64, elem: Elem, len: usize) -> View<MetalBackend> {
    let raw = common::rand_normal_f32(rng, len, 0.7);
    common::upload_f32(b, elem, &raw)
}

// =================================================================== sections

/// (label, gate_up µs, down µs, both µs, (gate_up bytes, down bytes) per expert).
type DecodeRow = (String, f64, f64, f64, (f64, f64));
type MatPair<'a> = (
    &'a NativeExpertMat<MetalBackend>,
    &'a NativeExpertMat<MetalBackend>,
);

struct Banks {
    nv_gu: NativeExpertMat<MetalBackend>,
    nv_dn: NativeExpertMat<MetalBackend>,
    mx_gu: NativeExpertMat<MetalBackend>,
    mx_dn: NativeExpertMat<MetalBackend>,
    t4: HrnaxExpertBank<MetalBackend>,
    t8: HrnaxExpertBank<MetalBackend>,
}

fn t_expert_bytes(tier: Tier) -> (f64, f64) {
    let gu = f64::from(2 * I) * (tier.row_bytes(H) as f64 + 2.0);
    let dn = f64::from(H) * (tier.row_bytes(I) as f64 + 2.0);
    (gu, dn)
}

/// Section 1: expert decode M=1 gathered D=8 and verify M=8 bucketed D=32/48/64.
fn section_decode(
    b: &MetalBackend,
    kr: &HrnaxKernels<MetalBackend>,
    rng: &mut SplitMix64,
    bk: &Banks,
    log: &mut Log,
) {
    log.line("\n--- 1. Expert decode / verify (E=128, topk=8, gate_up 2304->2304, down 1152->2304; bytes = codes + scales actually read) ---");
    let x_gu = rand_view(b, rng, Elem::F16, 8 * H as usize);
    let x_dn = rand_view(b, rng, Elem::F16, 64 * I as usize);
    let c = common::alloc_out(b, Elem::F32, 64);
    let o_gu = common::alloc_out(b, Elem::F32, 64 * 2 * I as usize);
    let o_dn = common::alloc_out(b, Elem::F32, 64 * H as usize);
    let nv_bytes = (
        bk.nv_gu.expert_bytes() as f64,
        bk.nv_dn.expert_bytes() as f64,
    );
    let mx_bytes = (
        bk.mx_gu.expert_bytes() as f64,
        bk.mx_dn.expert_bytes() as f64,
    );
    let t4_bytes = t_expert_bytes(Tier::T4);
    let t8_bytes = t_expert_bytes(Tier::T8);
    log.line(format!(
        "  bytes/expert (gate_up + down): NVFP4 {:.0} + {:.0} | MXFP8 {:.0} + {:.0} | T4 {:.0} + {:.0} | T8 {:.0} + {:.0}",
        nv_bytes.0, nv_bytes.1, mx_bytes.0, mx_bytes.1, t4_bytes.0, t4_bytes.1, t8_bytes.0, t8_bytes.1
    ));
    log.line(format!(
        "  {:<22} {:>9} {:>9} {:>9} {:>9} {:>8}",
        "case / kernel", "gu us", "dn us", "both us", "GB/s", "Gw/s"
    ));

    // In-run 0-ULP spot check on the full banks: M=1 gathered row 0 == M=8 bucketed row 0.
    for (name, gu) in [("NVFP4", &bk.nv_gu), ("MXFP8", &bk.mx_gu)] {
        let ids_h = ids_with_distinct(8, TOPK, 32, 5);
        let ids = common::upload_u32(b, &ids_h);
        let o1 = common::alloc_out(b, Elem::F32, (TOPK * 2 * I) as usize);
        let o8 = common::alloc_out(b, Elem::F32, (8 * TOPK * 2 * I) as usize);
        let mut batch = b.begin();
        let bks = kr
            .n0_bucket_plan(&mut batch, &ids, 8, TOPK, EXPERTS, 8)
            .unwrap();
        kr.n0_expert_bucket(&mut batch, gu, &x_gu, &bks, false, false, &o8)
            .unwrap();
        kr.n0_expert_m1(
            &mut batch,
            gu,
            &x_gu.slice(0, u64::from(H)),
            &ids.slice(0, u64::from(TOPK)),
            TOPK,
            false,
            false,
            &o1,
        )
        .unwrap();
        b.wait(b.commit(batch)).unwrap();
        let same =
            common::read_raw(b, &o1) == common::read_raw(b, &o8)[..(TOPK * 2 * I) as usize * 4];
        log.line(format!(
            "  in-run 0-ULP {name} gate_up M=1 row 0 == M=8 D=32 row 0: {same}"
        ));
        log.bar(
            format!("{name} 0-ULP M=1 == M=8 (in-run spot check)"),
            same.to_string(),
            "byte-identical".into(),
            same,
        );
    }

    for &(m, d, reps) in &[(1u32, 8u32, 16usize), (8, 32, 8), (8, 48, 8), (8, 64, 8)] {
        let nslots = m * TOPK;
        let id_sets: Vec<View<MetalBackend>> = (0..reps)
            .map(|r| {
                common::upload_u32(b, &ids_with_distinct(m, TOPK, d, (r as u32 * d) % EXPERTS))
            })
            .collect();
        let cap = m.next_power_of_two().clamp(2, 16);
        let mut bucket_sets: Vec<N0Buckets<MetalBackend>> = Vec::new();
        let mut bucket16: Vec<N0Buckets<MetalBackend>> = Vec::new();
        if m > 1 {
            let mut batch = b.begin();
            for ids in &id_sets {
                let bk8 = buckets_owned(b, nslots, cap);
                kr.n0_bucket_plan_into(&mut batch, ids, TOPK, EXPERTS, &bk8)
                    .unwrap();
                bucket_sets.push(bk8);
                let bk16 = buckets_owned(b, nslots, 16);
                kr.n0_bucket_plan_into(&mut batch, ids, TOPK, EXPERTS, &bk16)
                    .unwrap();
                bucket16.push(bk16);
            }
            b.wait(b.commit(batch)).unwrap();
        }
        let xg = if m == 1 {
            x_gu.slice(0, u64::from(H))
        } else {
            x_gu.slice(0, u64::from(m * H))
        };
        let xd = x_dn.slice(0, u64::from(nslots * I));
        let og = o_gu.slice(0, u64::from(nslots * 2 * I));
        let od = o_dn.slice(0, u64::from(nslots * H));
        let cs = c.slice(0, u64::from(nslots));
        let logical = f64::from(nslots) * 3.0 * f64::from(H) * f64::from(I);

        // (label, kind) kinds: 0 NV, 1 NV half-inner, 2 MX, 3 T4, 4 T8, 5 NV CAP16
        let mut results: Vec<DecodeRow> = Vec::new();
        let kinds: Vec<(&str, u32)> = if m == 1 {
            vec![
                ("NVFP4", 0),
                ("NVFP4 half-inner", 1),
                ("MXFP8", 2),
                ("T4 (baseline)", 3),
                ("T8 (baseline)", 4),
            ]
        } else {
            vec![
                ("NVFP4", 0),
                ("NVFP4 half-inner", 1),
                ("NVFP4 CAP=16", 5),
                ("MXFP8", 2),
                ("T4 (baseline)", 3),
                ("T8 (baseline)", 4),
            ]
        };
        for (label, kind) in kinds {
            let enc = |batch: &mut <MetalBackend as Backend>::Batch, rep: usize, which: u8| {
                let ids = &id_sets[rep];
                let (native, hi): (Option<MatPair>, bool) = match kind {
                    0 | 5 => (Some((&bk.nv_gu, &bk.nv_dn)), false),
                    1 => (Some((&bk.nv_gu, &bk.nv_dn)), true),
                    2 => (Some((&bk.mx_gu, &bk.mx_dn)), false),
                    _ => (None, false),
                };
                let tier = if kind == 4 { Tier::T8 } else { Tier::T4 };
                let tb = if kind == 4 { &bk.t8 } else { &bk.t4 };
                if m == 1 {
                    if which & 1 != 0 {
                        match native {
                            Some((gu, _)) => kr
                                .n0_expert_m1(batch, gu, &xg, ids, TOPK, false, hi, &og)
                                .unwrap(),
                            None => kr
                                .n0_baseline_m1(
                                    batch,
                                    tier,
                                    &xg,
                                    &cs.slice(0, 1),
                                    &tb.gate_up_w,
                                    &tb.gate_up_s,
                                    ids,
                                    TOPK,
                                    H,
                                    2 * I,
                                    false,
                                    &og,
                                )
                                .unwrap(),
                        }
                    }
                    if which & 2 != 0 {
                        match native {
                            Some((_, dn)) => kr
                                .n0_expert_m1(batch, dn, &xd, ids, TOPK, true, hi, &od)
                                .unwrap(),
                            None => kr
                                .n0_baseline_m1(
                                    batch, tier, &xd, &cs, &tb.down_w, &tb.down_s, ids, TOPK, I, H,
                                    true, &od,
                                )
                                .unwrap(),
                        }
                    }
                } else {
                    let bks = if kind == 5 {
                        &bucket16[rep]
                    } else {
                        &bucket_sets[rep]
                    };
                    if which & 1 != 0 {
                        match native {
                            Some((gu, _)) => kr
                                .n0_expert_bucket(batch, gu, &xg, bks, false, hi, &og)
                                .unwrap(),
                            None => kr
                                .n0_baseline_bucket(
                                    batch,
                                    tier,
                                    &xg,
                                    &cs.slice(0, u64::from(m)),
                                    &tb.gate_up_w,
                                    &tb.gate_up_s,
                                    bks,
                                    false,
                                    H,
                                    2 * I,
                                    &og,
                                )
                                .unwrap(),
                        }
                    }
                    if which & 2 != 0 {
                        match native {
                            Some((_, dn)) => kr
                                .n0_expert_bucket(batch, dn, &xd, bks, true, hi, &od)
                                .unwrap(),
                            None => kr
                                .n0_baseline_bucket(
                                    batch, tier, &xd, &cs, &tb.down_w, &tb.down_s, bks, true, I, H,
                                    &od,
                                )
                                .unwrap(),
                        }
                    }
                }
            };
            let t_gu = time_us(b, reps, |batch, rep| enc(batch, rep, 1));
            let t_dn = time_us(b, reps, |batch, rep| enc(batch, rep, 2));
            let t_both = time_us(b, reps, |batch, rep| enc(batch, rep, 3));
            let bytes = match kind {
                0 | 1 | 5 => nv_bytes,
                2 => mx_bytes,
                3 => t4_bytes,
                _ => t8_bytes,
            };
            results.push((label.to_string(), t_gu, t_dn, t_both, bytes));
        }
        let gbs = |t: f64, by: f64| f64::from(d) * by / (t * 1e3);
        let mut t4_gbs = 0.0;
        let mut t8_gbs = 0.0;
        for (label, t_gu, t_dn, t_both, by) in &results {
            let g = gbs(*t_both, by.0 + by.1);
            if label.starts_with("T4") {
                t4_gbs = g;
            }
            if label.starts_with("T8") {
                t8_gbs = g;
            }
            log.line(format!(
                "  M={m} D={d:<2} {label:<17} {t_gu:9.1} {t_dn:9.1} {t_both:9.1} {g:9.1} {:8.0}   (gu {:.1} / dn {:.1} GB/s)",
                logical / (t_both * 1e3),
                gbs(*t_gu, by.0),
                gbs(*t_dn, by.1),
            ));
        }
        for (label, _, _, t_both, by) in &results {
            let g = gbs(*t_both, by.0 + by.1);
            let case = if m == 1 {
                format!("decode M=1 D={d}")
            } else {
                format!("verify M=8 D={d}")
            };
            match label.as_str() {
                "NVFP4" => log.bar(
                    format!("NVFP4 {case} (gate_up+down)"),
                    format!(
                        "{g:.1} GB/s (same-run T4 {t4_gbs:.1}, {:.1}%)",
                        100.0 * g / t4_gbs
                    ),
                    ">= 535 GB/s".into(),
                    g >= 535.0,
                ),
                "MXFP8" => log.bar(
                    format!("MXFP8 {case} (gate_up+down)"),
                    format!(
                        "{g:.1} GB/s ({:.1}% of same-run T8 {t8_gbs:.1})",
                        100.0 * g / t8_gbs
                    ),
                    format!(">= 95% of T8 = {:.1} GB/s", 0.95 * t8_gbs),
                    g >= 0.95 * t8_gbs,
                ),
                _ => {}
            }
        }
    }
}

/// Section 2: dense BF16 attention decode vs same-run T8 dense row.
fn section_dense_decode(
    b: &MetalBackend,
    kr: &HrnaxKernels<MetalBackend>,
    rng: &mut SplitMix64,
    log: &mut Log,
) {
    log.line("\n--- 2. Dense attention decode: BF16 row kernel (x half / bfloat) vs T8 row (same run), FP32 sums ---");
    let shapes: [(&str, u32, u32, u32); 4] = [
        ("q/gate 2304->3072", H, 3072, 2),
        ("k/v    2304->1024", H, 1024, 2),
        ("r      2304->384 ", H, 384, 1),
        ("o      3072->2304", 3072, H, 1),
    ];
    // Per (M, act) accumulated visit time and bytes.
    let mut agg: HashMap<(u32, &str), (f64, f64, f64)> = HashMap::new();
    for &(name, k, n, count) in &shapes {
        let bf_bytes = f64::from(n) * f64::from(k) * 2.0;
        let t8_bytes = f64::from(n) * (f64::from(k) + 2.0);
        let copies = ((256e6 / bf_bytes).ceil() as usize).max(4);
        let t8_copies = ((256e6 / t8_bytes).ceil() as usize).max(4);
        let reps = 32usize;
        let ws: Vec<View<MetalBackend>> = (0..copies)
            .map(|_| {
                common::upload_bytes(
                    b,
                    Elem::U8,
                    &fast_tw_bytes(rng, Elem::BF16, (n * k) as usize),
                )
            })
            .collect();
        let t8s: Vec<HrnaxDenseLinear<MetalBackend>> = (0..t8_copies)
            .map(|_| fast_dense(b, rng, Tier::T8, k, n))
            .collect();
        let xh = rand_view(b, rng, Elem::F16, 8 * k as usize);
        let xb = rand_view(b, rng, Elem::BF16, 8 * k as usize);
        let c = common::alloc_out(b, Elem::F32, 8);
        let out = common::alloc_out(b, Elem::F32, 8 * n as usize);
        for m in [1u32, 8] {
            let xh_m = xh.slice(0, u64::from(m * k));
            let xb_m = xb.slice(0, u64::from(m * k));
            let o = out.slice(0, u64::from(m * n));
            let t_h = time_us(b, reps, |batch, rep| {
                kr.n0_bf16_decode(batch, &ws[rep % copies], n, k, &xh_m, m, &o)
                    .unwrap();
            });
            let t_b = time_us(b, reps, |batch, rep| {
                kr.n0_bf16_decode(batch, &ws[rep % copies], n, k, &xb_m, m, &o)
                    .unwrap();
            });
            let cm = c.slice(0, u64::from(m));
            let t_8 = time_us(b, reps, |batch, rep| {
                kr.project_prerotated(
                    batch,
                    &t8s[rep % t8_copies],
                    RotatedInput {
                        x_rot: &xh_m,
                        c: &cm,
                    },
                    m,
                    Phase::Decode,
                    &o,
                )
                .unwrap();
            });
            let g = |t: f64, by: f64| by / (t * 1e3);
            log.line(format!(
                "  {name} M={m}: BF16 x=half {t_h:6.1} us {:6.1} GB/s | x=bf16 {t_b:6.1} us {:6.1} GB/s | T8 {t_8:6.1} us {:6.1} GB/s  ({copies} copies, {:.0} MB)",
                g(t_h, bf_bytes),
                g(t_b, bf_bytes),
                g(t_8, t8_bytes),
                copies as f64 * bf_bytes / 1e6
            ));
            for (act, t, by) in [
                ("half", t_h, bf_bytes),
                ("bfloat", t_b, bf_bytes),
                ("T8", t_8, t8_bytes),
            ] {
                let e = agg.entry((m, act)).or_insert((0.0, 0.0, 0.0));
                e.0 += f64::from(count) * t;
                e.1 += f64::from(count) * by;
                if act != "T8" {
                    log.bar(
                        format!("BF16 attn decode {} M={m} x={act}", name.trim()),
                        format!("{:.1} GB/s", g(t, by)),
                        ">= 500 GB/s".into(),
                        g(t, by) >= 500.0,
                    );
                }
            }
        }
    }
    for m in [1u32, 8] {
        let t8 = agg[&(m, "T8")];
        for act in ["half", "bfloat"] {
            let (t, by, _) = agg[&(m, act)];
            let g = by / (t * 1e3);
            log.line(format!(
                "  visit set (2 q/gate + 2 k/v + r + o = 26.84 M weights) M={m} x={act}: {t:.1} us, {g:.1} GB/s | T8 {:.1} us, {:.1} GB/s",
                t8.0,
                t8.1 / (t8.0 * 1e3)
            ));
            log.bar(
                format!("BF16 attn decode visit set M={m} x={act}"),
                format!("{g:.1} GB/s ({t:.1} us/visit; T8 {:.1} us)", t8.0),
                ">= 500 GB/s".into(),
                g >= 500.0,
            );
        }
    }
}

/// q, r, gate (input 0), k (input 1), v (input 2): out widths at K = 2304; o is 3072 -> 2304.
const WAVE: [(&str, u32, usize); 5] = [
    ("q", 3072, 0),
    ("r", 384, 0),
    ("gate", 3072, 0),
    ("k", 1024, 1),
    ("v", 1024, 2),
];

struct VisitCopy {
    wave: Vec<Bf16DenseLinear<MetalBackend>>,
    o: Bf16DenseLinear<MetalBackend>,
    t8: Vec<HrnaxDenseLinear<MetalBackend>>,
    t8_o: HrnaxDenseLinear<MetalBackend>,
}

fn bf16_lin(
    b: &MetalBackend,
    rng: &mut SplitMix64,
    n: u32,
    k: u32,
) -> Bf16DenseLinear<MetalBackend> {
    let l = Bf16DenseLinear {
        w: common::upload_bytes(
            b,
            Elem::U8,
            &fast_tw_bytes(rng, Elem::BF16, (n * k) as usize),
        ),
        in_features: k,
        out_features: n,
    };
    l.check().unwrap();
    l
}

fn section_dense_fused(
    b: &MetalBackend,
    kr: &HrnaxKernels<MetalBackend>,
    rng: &mut SplitMix64,
    log: &mut Log,
) {
    // One visit = 2304*8576 + 3072*2304 = 26.84 M weights (53.7 MB BF16, 26.9 MB T8); 10 copies > SLC.
    let copies = 10usize;
    let visits: Vec<VisitCopy> = (0..copies)
        .map(|_| VisitCopy {
            wave: WAVE
                .iter()
                .map(|&(_, n, _)| bf16_lin(b, rng, n, H))
                .collect(),
            o: bf16_lin(b, rng, H, 3072),
            t8: WAVE
                .iter()
                .map(|&(_, n, _)| fast_dense(b, rng, Tier::T8, H, n))
                .collect(),
            t8_o: fast_dense(b, rng, Tier::T8, 3072, H),
        })
        .collect();
    let bf_bytes = (8576.0 * 2304.0 + 3072.0 * 2304.0) * 2.0;
    let t8_bytes = (8576.0 * 2304.0 + 3072.0 * 2304.0) + 2.0 * (8576.0 + 2304.0);
    log.line(format!(
        "\n--- 2b. Attention visit, single vs fused BF16 launches (q/r/gate/k/v + o, 26.84 M weights; {copies} copies = {:.0} MB BF16) ---",
        copies as f64 * bf_bytes / 1e6
    ));
    let reps = 20usize;
    for m in [1u32, 8] {
        let mk = |elem: Elem| -> Vec<View<MetalBackend>> {
            (0..3)
                .map(|_| common::alloc_out(b, elem, (m * H) as usize))
                .collect()
        };
        let outs: Vec<View<MetalBackend>> = WAVE
            .iter()
            .map(|&(_, n, _)| common::alloc_out(b, Elem::F32, (m * n) as usize))
            .collect();
        let o_out = common::alloc_out(b, Elem::F32, (m * H) as usize);
        for act in [Elem::BF16, Elem::F16, Elem::F32] {
            let xs = mk(act);
            for x in &xs {
                b.write(
                    &x.buf,
                    0,
                    &gpu_rt::elem::host::encode_f32(
                        act,
                        &common::rand_normal_f32(rng, (m * H) as usize, 0.7),
                    ),
                )
                .unwrap();
            }
            let xo = rand_view(b, rng, act, (m * 3072) as usize);
            let t_single = time_us(b, reps, |batch, rep| {
                let v = &visits[rep % copies];
                for (i, &(_, _, xi)) in WAVE.iter().enumerate() {
                    kr.bf16_project(batch, &v.wave[i], &xs[xi], m, &outs[i])
                        .unwrap();
                }
                kr.bf16_project(batch, &v.o, &xo, m, &o_out).unwrap();
            });
            let t_fused = time_us(b, reps, |batch, rep| {
                let v = &visits[rep % copies];
                let projs: Vec<_> = WAVE
                    .iter()
                    .enumerate()
                    .map(|(i, &(_, _, xi))| Bf16Proj {
                        lin: &v.wave[i],
                        x: &xs[xi],
                        out: &outs[i],
                    })
                    .collect();
                kr.bf16_project_multi(batch, &projs, m).unwrap();
                kr.bf16_project(batch, &v.o, &xo, m, &o_out).unwrap();
            });
            let g = |t: f64| bf_bytes / (t * 1e3);
            log.line(format!(
                "  M={m} x={act:?}: single {t_single:6.1} us ({:5.1} GB/s) | fused {t_fused:6.1} us ({:5.1} GB/s)",
                g(t_single),
                g(t_fused)
            ));
            log.bar(
                format!("BF16 attn decode visit set M={m} x={act:?} (fused q/r/gate/k/v)"),
                format!(
                    "{:.1} GB/s ({t_fused:.1} us; single {t_single:.1} us)",
                    g(t_fused)
                ),
                ">= 500 GB/s".into(),
                g(t_fused) >= 500.0,
            );
        }
        // Same-run T8: rotations + fused T8 wave + o, as the engine's HR-NAX path.
        let xr: Vec<View<MetalBackend>> = (0..3)
            .map(|_| rand_view(b, rng, Elem::F16, (m * H) as usize))
            .collect();
        let cs: Vec<View<MetalBackend>> = (0..3)
            .map(|_| common::alloc_out(b, Elem::F32, m as usize))
            .collect();
        let xro = rand_view(b, rng, Elem::F16, (m * 3072) as usize);
        let co = common::alloc_out(b, Elem::F32, m as usize);
        let xin: Vec<View<MetalBackend>> = (0..3)
            .map(|_| rand_view(b, rng, Elem::F32, (m * H) as usize))
            .collect();
        let t_t8 = time_us(b, reps, |batch, rep| {
            let v = &visits[rep % copies];
            let gs: Vec<_> = (0..3)
                .map(|j| HfullGroup {
                    x: &xin[j],
                    su_inv: &v.t8[[0, 3, 4][j]].su,
                    x_rot_out: &xr[j],
                    c_out: &cs[j],
                })
                .collect();
            kr.hfull_only_batch(batch, &gs, m, H).unwrap();
            let projs: Vec<_> = WAVE
                .iter()
                .enumerate()
                .map(|(i, &(_, _, xi))| WaveProj {
                    lin: &v.t8[i],
                    rot: RotatedInput {
                        x_rot: &xr[xi],
                        c: &cs[xi],
                    },
                    out: &outs[i],
                })
                .collect();
            kr.project_wave_prerotated(batch, &projs, m, Phase::Decode)
                .unwrap();
            kr.project_prerotated(
                batch,
                &v.t8_o,
                RotatedInput {
                    x_rot: &xro,
                    c: &co,
                },
                m,
                Phase::Decode,
                &o_out,
            )
            .unwrap();
        });
        log.line(format!(
            "  M={m} T8 baseline (hfull x3 + fused wave + o): {t_t8:6.1} us ({:5.1} GB/s)",
            t8_bytes / (t_t8 * 1e3)
        ));
    }
}

/// Section 3: routed expert prefill M=2048 Zipf (sorted).
fn section_moe_prefill(
    b: &MetalBackend,
    kr: &HrnaxKernels<MetalBackend>,
    rng: &mut SplitMix64,
    bk: &Banks,
    log: &mut Log,
) {
    let m = 2048u32;
    let nslots = m * TOPK;
    let ids = zipf_routing(rng, m);
    let mut cnt = vec![0u32; EXPERTS as usize];
    for &e in &ids {
        cnt[e as usize] += 1;
    }
    cnt.sort_unstable();
    log.line(format!(
        "\n--- 3. Routed expert prefill M=2048 (16,384 slots, Zipf: active {}, p50 {}, p90 {}, max {} rows/expert); TF = 2*slots*N*K/t ---",
        cnt.iter().filter(|&&c| c > 0).count(),
        cnt[64],
        cnt[115],
        cnt[127]
    ));
    let (sids_h, ord_h) = sort_slots(&ids);
    let sids = common::upload_u32(b, &sids_h);
    let ord = common::upload_i32(b, &ord_h);
    let mut tiles: HashMap<u32, N0Tiles<MetalBackend>> = HashMap::new();
    {
        let mut batch = b.begin();
        for tm in [16u32, 32, 64, 128] {
            let t = tiles_owned(b, nslots, tm);
            kr.n0_tile_plan_into(&mut batch, &sids, &ord, nslots, EXPERTS, &t)
                .unwrap();
            tiles.insert(tm, t);
        }
        b.wait(b.commit(batch)).unwrap();
    }
    let ns = nslots as usize;
    let xs: HashMap<(Elem, u32), View<MetalBackend>> = [
        (
            (Elem::F16, H),
            rand_view(b, rng, Elem::F16, ns * H as usize),
        ),
        (
            (Elem::BF16, H),
            rand_view(b, rng, Elem::BF16, ns * H as usize),
        ),
        (
            (Elem::F16, I),
            rand_view(b, rng, Elem::F16, ns * I as usize),
        ),
        (
            (Elem::BF16, I),
            rand_view(b, rng, Elem::BF16, ns * I as usize),
        ),
    ]
    .into_iter()
    .collect();
    let c = common::alloc_out(b, Elem::F32, ns);
    let out = common::alloc_out(b, Elem::F32, ns * H as usize);
    let reps = 2usize;
    let tf = |n: u32, k: u32, t: f64| {
        2.0 * f64::from(nslots) * f64::from(n) * f64::from(k) / (t * 1e-6) / 1e12
    };
    // (name, n, k)
    let mats = [("gate_up", 2 * I, H), ("down", H, I)];

    // Baselines.
    let mut base: HashMap<(Tier, &str), f64> = HashMap::new();
    for tier in [Tier::T4, Tier::T8] {
        let tb = if tier == Tier::T4 { &bk.t4 } else { &bk.t8 };
        let tile = choose_prefill_nax_tile(tier, nslots, EXPERTS);
        for (name, n, k) in mats {
            let (w, s) = if name == "gate_up" {
                (&tb.gate_up_w, &tb.gate_up_s)
            } else {
                (&tb.down_w, &tb.down_s)
            };
            let x = &xs[&(Elem::F16, k)];
            let t = time_us(b, reps, |batch, _| {
                kr.n0_baseline_prefill(
                    batch,
                    tier,
                    x,
                    &c,
                    w,
                    s,
                    &sids,
                    &tiles[&tile.0],
                    nslots,
                    tile,
                    k,
                    n,
                    &out,
                )
                .unwrap();
            });
            base.insert((tier, name), tf(n, k, t));
            log.line(format!(
                "  {tier} NAX {name:<7} (baseline, tile {}x{}S{}): {t:8.1} us  {:6.2} TF",
                tile.0,
                tile.1,
                tile.2,
                tf(n, k, t)
            ));
        }
    }

    let cfgs = [
        N0PrefillCfg {
            tm: 64,
            tn: 64,
            tk: 64,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 64,
            tk: 128,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 32,
            tn: 64,
            tk: 64,
            nsg: 2,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 128,
            tk: 64,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 32,
            tk: 128,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 32,
            tk: 256,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 32,
            tk: 64,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 32,
            tk: 128,
            nsg: 2,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 16,
            tk: 256,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 32,
            tk: 32,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 16,
            tk: 64,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 16,
            tk: 128,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 32,
            tk: 64,
            nsg: 2,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 128,
            tn: 32,
            tk: 64,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 128,
            tn: 32,
            tk: 64,
            nsg: 8,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 128,
            tn: 64,
            tk: 64,
            nsg: 8,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 128,
            tn: 32,
            tk: 32,
            nsg: 4,
            db: true,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 32,
            tk: 64,
            nsg: 4,
            db: false,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 64,
            tk: 64,
            nsg: 4,
            db: false,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 128,
            tn: 32,
            tk: 64,
            nsg: 4,
            db: false,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 128,
            tn: 64,
            tk: 64,
            nsg: 8,
            db: false,
            seg: 32,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 32,
            tk: 64,
            nsg: 4,
            db: true,
            seg: 16,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 32,
            tk: 64,
            nsg: 4,
            db: true,
            seg: 16,
            tiny: true,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 64,
            tk: 64,
            nsg: 4,
            db: true,
            seg: 16,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 64,
            tk: 64,
            nsg: 4,
            db: false,
            seg: 16,
            tiny: false,
        },
        N0PrefillCfg {
            tm: 64,
            tn: 32,
            tk: 32,
            nsg: 4,
            db: true,
            seg: 16,
            tiny: false,
        },
    ];
    let cfg_s = |c: &N0PrefillCfg| {
        format!(
            "{}x{}x{}S{}{}{}{}",
            c.tm,
            c.tn,
            c.tk,
            c.nsg,
            if c.db { "" } else { "/1buf" },
            if c.seg == 16 { "/s16" } else { "" },
            if c.tiny { "/tiny" } else { "" }
        )
    };

    // Native formats.
    let mut best: HashMap<(&str, &str), (f64, String)> = HashMap::new();
    for (fname, gu, dn) in [
        ("NVFP4", &bk.nv_gu, &bk.nv_dn),
        ("MXFP8", &bk.mx_gu, &bk.mx_dn),
    ] {
        for (name, n, k) in mats {
            let mat = if name == "gate_up" { gu } else { dn };
            for tw in [Elem::F16, Elem::BF16] {
                let x = &xs[&(tw, k)];
                let mut row = format!(
                    "  {fname} {name:<7} TW={:<4}",
                    if tw == Elem::F16 { "half" } else { "bf16" }
                );
                for cfg in &cfgs {
                    if !k.is_multiple_of(cfg.tk) || (cfg.tiny && mat.fmt != NativeFmt::NvFp4) {
                        row.push_str(&format!(" | {} n/a", cfg_s(cfg)));
                        continue;
                    }
                    let t = time_us(b, reps, |batch, _| {
                        kr.n0_expert_prefill(batch, mat, x, &tiles[&cfg.tm], nslots, *cfg, &out)
                            .unwrap();
                    });
                    let v = tf(n, k, t);
                    row.push_str(&format!(" | {} {v:5.2}", cfg_s(cfg)));
                    let e = best.entry((fname, name)).or_insert((0.0, String::new()));
                    if v > e.0 {
                        *e = (
                            v,
                            format!(
                                "TW={} {}",
                                if tw == Elem::F16 { "half" } else { "bf16" },
                                cfg_s(cfg)
                            ),
                        );
                    }
                }
                log.line(row + " TF");
            }
        }
    }

    // Ceilings: plain half / bfloat weights, staged through threadgroup memory and direct.
    for (name, n, k) in mats {
        for tw in [Elem::F16, Elem::BF16] {
            let wb = fast_tw_bytes(rng, tw, (EXPERTS * n * k) as usize);
            let w = common::upload_bytes(b, Elem::U8, &wb);
            drop(wb);
            let x = &xs[&(tw, k)];
            let mut row = format!(
                "  ceiling {name:<7} {}",
                if tw == Elem::F16 { "half" } else { "bf16" }
            );
            let noload = N0PrefillCfg {
                tm: 64,
                tn: 32,
                tk: 64,
                nsg: 4,
                db: true,
                seg: 32,
                tiny: true,
            };
            let t = time_us(b, reps, |batch, _| {
                kr.n0_copy_prefill(
                    batch,
                    &w,
                    EXPERTS,
                    n,
                    k,
                    x,
                    &tiles[&64],
                    nslots,
                    noload,
                    false,
                    &out,
                )
                .unwrap();
            });
            row.push_str(&format!(" | 64x32x64S4 no-load {:5.2}", tf(n, k, t)));
            for cfg in &cfgs[..3] {
                for direct in [false, true] {
                    let t = time_us(b, reps, |batch, _| {
                        kr.n0_copy_prefill(
                            batch,
                            &w,
                            EXPERTS,
                            n,
                            k,
                            x,
                            &tiles[&cfg.tm],
                            nslots,
                            *cfg,
                            direct,
                            &out,
                        )
                        .unwrap();
                    });
                    row.push_str(&format!(
                        " | {} {} {:5.2}",
                        cfg_s(cfg),
                        if direct { "direct" } else { "tg" },
                        tf(n, k, t)
                    ));
                }
            }
            log.line(row + " TF");
        }
    }

    for fname in ["NVFP4", "MXFP8"] {
        for (name, _, _) in mats {
            let (v, how) = &best[&(fname, name)];
            let t4 = base[&(Tier::T4, name)];
            let h0b = if name == "gate_up" { 37.5 } else { 47.7 };
            log.line(format!(
                "  best {fname} {name}: {v:.2} TF ({how}) vs same-run T4 {t4:.2} TF ({:+.1}%), H0b T4 {h0b} TF",
                100.0 * (v / t4 - 1.0)
            ));
            log.bar(
                format!("{fname} prefill {name} M=2048 Zipf"),
                format!("{v:.2} TF ({how}); H0b ref {h0b} TF"),
                format!(">= same-run T4 {t4:.2} TF"),
                *v >= t4,
            );
        }
    }
}

/// Section 4: dense BF16 attention prefill M=2048 vs same-run T8 / T4 NAX.
fn section_dense_prefill(
    b: &MetalBackend,
    kr: &HrnaxKernels<MetalBackend>,
    rng: &mut SplitMix64,
    log: &mut Log,
) {
    log.line("\n--- 4. Dense attention prefill M=2048: matmul2d(bfloat, bfloat) vs same-run T8 / T4 NAX ---");
    let m = 2048u32;
    let shapes = [
        ("q/gate 2304->3072", H, 3072u32),
        ("k/v    2304->1024", H, 1024),
        ("r      2304->384 ", H, 384),
        ("o      3072->2304", 3072, H),
    ];
    let reps = 4usize;
    for (name, k, n) in shapes {
        let ws: Vec<View<MetalBackend>> = (0..2)
            .map(|_| {
                common::upload_bytes(
                    b,
                    Elem::U8,
                    &fast_tw_bytes(rng, Elem::BF16, (n * k) as usize),
                )
            })
            .collect();
        let x = rand_view(b, rng, Elem::BF16, (m * k) as usize);
        let out = common::alloc_out(b, Elem::F32, (m * n) as usize);
        let flops = 2.0 * f64::from(m) * f64::from(n) * f64::from(k);
        let mut row = format!("  {name}: BF16");
        let mut best = (0.0f64, String::new());
        for tile in [(64u32, 64u32, 4u32), (32, 64, 2), (64, 128, 4)] {
            let t = time_us(b, reps, |batch, rep| {
                kr.n0_bf16_prefill(batch, &ws[rep % 2], n, k, &x, m, tile, &out)
                    .unwrap();
            });
            let v = flops / (t * 1e-6) / 1e12;
            row.push_str(&format!(" | {}x{}S{} {v:5.2}", tile.0, tile.1, tile.2));
            if v > best.0 {
                best = (v, format!("{}x{}S{}", tile.0, tile.1, tile.2));
            }
        }
        // Exact-activation prefill: F16 input as 2 bfloat planes, F32 input as 3 (bf16_prefill_planes).
        let lin_p = Bf16DenseLinear {
            w: ws[0].clone(),
            in_features: k,
            out_features: n,
        };
        for (act, passes) in [(Elem::F16, 2u32), (Elem::F32, 3)] {
            let xa = rand_view(b, rng, act, (m * k) as usize);
            let t = time_us(b, reps, |batch, _| {
                kr.bf16_prefill_planes(batch, &lin_p, &xa, m, passes, &out)
                    .unwrap();
            });
            row.push_str(&format!(
                " | x={act:?} {passes} planes {:5.2} (eff.)",
                flops / (t * 1e-6) / 1e12
            ));
        }
        let xr = rand_view(b, rng, Elem::F16, (m * k) as usize);
        let c = common::alloc_out(b, Elem::F32, m as usize);
        for tier in [Tier::T8, Tier::T4] {
            let lins: Vec<_> = (0..2).map(|_| fast_dense(b, rng, tier, k, n)).collect();
            let t = time_us(b, reps, |batch, rep| {
                kr.project_prerotated(
                    batch,
                    &lins[rep % 2],
                    RotatedInput { x_rot: &xr, c: &c },
                    m,
                    Phase::Prefill,
                    &out,
                )
                .unwrap();
            });
            row.push_str(&format!(" || {tier} NAX {:5.2}", flops / (t * 1e-6) / 1e12));
        }
        log.line(row + " TF");
        log.bar(
            format!("BF16 attn prefill {} M=2048", name.trim()),
            format!("{:.2} TF ({})", best.0, best.1),
            ">= 55 TF".into(),
            best.0 >= 55.0,
        );
    }
}

fn build_banks(b: &MetalBackend, rng: &mut SplitMix64) -> Banks {
    let up = |h: NativeHost| h.upload(b);
    Banks {
        nv_gu: up(rand_native(rng, NativeFmt::NvFp4, EXPERTS, 2 * I, H)),
        nv_dn: up(rand_native(rng, NativeFmt::NvFp4, EXPERTS, H, I)),
        mx_gu: up(rand_native(rng, NativeFmt::MxFp8, EXPERTS, 2 * I, H)),
        mx_dn: up(rand_native(rng, NativeFmt::MxFp8, EXPERTS, H, I)),
        t4: fast_bank(b, rng, Tier::T4),
        t8: fast_bank(b, rng, Tier::T8),
    }
}

#[test]
#[ignore = "Gate N0 quiet guard only (no timing); run with --ignored --nocapture"]
fn n0_quiet_guard_only() {
    let b = common::backend();
    let g = guard(&b);
    println!("{}", g.line);
    for d in &g.details {
        println!("{d}");
    }
}

#[test]
#[ignore = "Plan N Option A microbench (F32 vs F16 native expert decode & multi-plane prefill); run with --release -- --ignored --nocapture in a quiet window"]
fn bench_n0_f32_experts() {
    use hrnax_kernels::{NATIVE_PREFILL_CFG, NativeExpertBank, native_prefill_planes};

    let b = common::backend();
    let g = guard(&b);
    println!(
        "\n=== Plan N Option A microbench (F32 native experts), {WARMUP} warm-up / median of {ITERS} ==="
    );
    println!("{}", g.line);
    for d in &g.details {
        println!("{d}");
    }
    let allow = std::env::var("N0_ALLOW_CONTENDED").is_ok_and(|v| v == "1");
    if cfg!(debug_assertions) {
        println!("refused: not a release build");
        return;
    }
    if !g.quiet && !allow && !smoke() {
        println!("refused: the machine is not quiet (see the guard line); nothing timed");
        return;
    }
    let log = Log {
        mark: if g.quiet { "" } else { "  [CONTENDED]" },
        bars: Vec::new(),
    };
    let kr = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x0046_3332);
    let t0 = Instant::now();
    let nv_gu = rand_native(&mut rng, NativeFmt::NvFp4, EXPERTS, 2 * I, H).upload(&b);
    let nv_dn = rand_native(&mut rng, NativeFmt::NvFp4, EXPERTS, H, I).upload(&b);
    let mx_gu = rand_native(&mut rng, NativeFmt::MxFp8, EXPERTS, 2 * I, H).upload(&b);
    let mx_dn = rand_native(&mut rng, NativeFmt::MxFp8, EXPERTS, H, I).upload(&b);

    // 1. Decode / verify: F16 vs F32 input.
    log.line("\n--- 1. Native expert decode / verify: F16 vs F32 input ---");
    let x_gu_16 = rand_view(&b, &mut rng, Elem::F16, 8 * H as usize);
    let x_dn_16 = rand_view(&b, &mut rng, Elem::F16, 64 * I as usize);
    let x_gu_32 = rand_view(&b, &mut rng, Elem::F32, 8 * H as usize);
    let x_dn_32 = rand_view(&b, &mut rng, Elem::F32, 64 * I as usize);
    let o_gu = common::alloc_out(&b, Elem::F32, 64 * 2 * I as usize);
    let o_dn = common::alloc_out(&b, Elem::F32, 64 * H as usize);
    for &(m, d, reps) in &[(1u32, 8u32, 16usize), (8, 32, 8), (8, 48, 8), (8, 64, 8)] {
        let nslots = m * TOPK;
        let id_sets: Vec<View<MetalBackend>> = (0..reps)
            .map(|r| {
                common::upload_u32(&b, &ids_with_distinct(m, TOPK, d, (r as u32 * d) % EXPERTS))
            })
            .collect();
        let cap = m.next_power_of_two().clamp(2, 16);
        let mut bucket_sets = Vec::new();
        if m > 1 {
            let mut batch = b.begin();
            for ids in &id_sets {
                let bk8 = buckets_owned(&b, nslots, cap);
                kr.n0_bucket_plan_into(&mut batch, ids, TOPK, EXPERTS, &bk8)
                    .unwrap();
                bucket_sets.push(bk8);
            }
            b.wait(b.commit(batch)).unwrap();
        }
        let og = o_gu.slice(0, u64::from(nslots * 2 * I));
        let od = o_dn.slice(0, u64::from(nslots * H));
        for (fname, gu, dn) in [("NVFP4", &nv_gu, &nv_dn), ("MXFP8", &mx_gu, &mx_dn)] {
            let mut t_pair = [0.0f64; 2];
            for (idx, (tag, xg_all, xd_all)) in
                [("F16", &x_gu_16, &x_dn_16), ("F32", &x_gu_32, &x_dn_32)]
                    .into_iter()
                    .enumerate()
            {
                let xg = xg_all.slice(0, u64::from(m * H));
                let xd = xd_all.slice(0, u64::from(nslots * I));
                let t_both = time_us(&b, reps, |batch, rep| {
                    if m == 1 {
                        kr.n0_expert_m1(batch, gu, &xg, &id_sets[rep], TOPK, false, false, &og)
                            .unwrap();
                        kr.n0_expert_m1(batch, dn, &xd, &id_sets[rep], TOPK, true, false, &od)
                            .unwrap();
                    } else {
                        let bks = &bucket_sets[rep];
                        kr.n0_expert_bucket(batch, gu, &xg, bks, false, false, &og)
                            .unwrap();
                        kr.n0_expert_bucket(batch, dn, &xd, bks, true, false, &od)
                            .unwrap();
                    }
                });
                t_pair[idx] = t_both;
                let gbs =
                    f64::from(d) * (gu.expert_bytes() + dn.expert_bytes()) as f64 / (t_both * 1e3);
                log.line(format!(
                    "  M={m} D={d:<2} {fname} {tag}: {t_both:7.1} us ({gbs:6.1} GB/s)"
                ));
            }
            log.line(format!(
                "  M={m} D={d:<2} {fname} F32 vs F16: {:+.1}%",
                100.0 * (t_pair[1] / t_pair[0] - 1.0)
            ));
        }
    }

    // 2. Prefill M=2048 Zipf: 1-plane F16 vs 2-plane half (F32) vs 3-plane bfloat (F32).
    log.line("\n--- 2. Native expert prefill M=2048 Zipf (64x32x64S4): 1-plane F16 vs 2-plane half vs 3-plane bf16 ---");
    let rows = 2048u32;
    let nslots = rows * TOPK;
    let ids_h = zipf_routing(&mut rng, rows);
    let (sids_h, ord_h) = sort_slots(&ids_h);
    let sids = common::upload_u32(&b, &sids_h);
    let ord = common::upload_i32(&b, &ord_h);
    let ids = common::upload_u32(&b, &ids_h);
    let wts = rand_view(&b, &mut rng, Elem::F32, nslots as usize);
    let cfg = NATIVE_PREFILL_CFG;
    let tiles = tiles_owned(&b, nslots, cfg.tm);
    {
        let mut batch = b.begin();
        kr.n0_tile_plan_into(&mut batch, &sids, &ord, nslots, EXPERTS, &tiles)
            .unwrap();
        b.wait(b.commit(batch)).unwrap();
    }
    let out = common::alloc_out(&b, Elem::F32, (nslots * 2 * I) as usize);
    let reps = 4usize;
    let tf = |n: u32, k: u32, t: f64| {
        2.0 * f64::from(nslots) * f64::from(n) * f64::from(k) / (t * 1e-6) / 1e12
    };
    for (fname, gu, dn) in [("NVFP4", &nv_gu, &nv_dn), ("MXFP8", &mx_gu, &mx_dn)] {
        for (mname, mat, n, k) in [("gate_up", gu, 2 * I, H), ("down", dn, H, I)] {
            let mut line = format!("  {fname} {mname:<7}");
            for (tag, tw, passes) in [
                ("1p-half", Elem::F16, 1u32),
                ("2p-half", Elem::F16, 2u32),
                ("3p-bf16", Elem::BF16, 3u32),
            ] {
                let x = rand_view(&b, &mut rng, tw, (passes * nslots * k) as usize);
                let o = out.slice(0, u64::from(nslots * n));
                let t = time_us(&b, reps, |batch, _| {
                    kr.n0_expert_prefill_planes(batch, mat, &x, &tiles, nslots, passes, cfg, &o)
                        .unwrap();
                });
                line.push_str(&format!(" | {tag} {t:6.1} us ({:5.2} eff TF)", tf(n, k, t)));
            }
            log.line(line);
        }
    }

    // 3. Full native_prefill_sorted chain (gather + gate_up + mid + down + scatter-reduce): F16 vs F32.
    log.line("\n--- 3. Full native_prefill_sorted chain M=2048 Zipf: F16 vs F32 ---");
    let x16 = rand_view(&b, &mut rng, Elem::F16, (rows * H) as usize);
    let x32 = rand_view(&b, &mut rng, Elem::F32, (rows * H) as usize);
    let out_chain = common::alloc_out(&b, Elem::F32, (rows * H) as usize);
    for (fname, gu, dn, tile) in [
        ("NVFP4 (half)", nv_gu, nv_dn, Elem::F16),
        ("MXFP8 (half)", mx_gu, mx_dn, Elem::F16),
    ] {
        let bank = NativeExpertBank {
            experts: EXPERTS,
            hidden: H,
            inter: I,
            gate_up: gu,
            down: dn,
            gate_up_tile: tile,
            down_tile: tile,
        };
        let mut ts = [0.0f64; 2];
        for (idx, (tag, xv)) in [("F16", &x16), ("F32", &x32)].into_iter().enumerate() {
            let passes = native_prefill_planes(xv.elem, tile).unwrap();
            let t = time_us(&b, reps, |batch, _| {
                kr.native_prefill_sorted(
                    batch, &bank, xv, rows, &ids, &wts, TOPK, 4.0, 25.0, &sids, &ord, &out_chain,
                )
                .unwrap();
            });
            ts[idx] = t;
            log.line(format!("  {fname} {tag} ({passes}p): {t:7.1} us"));
        }
        log.line(format!(
            "  {fname} full chain F32 vs F16: {:+.1}%",
            100.0 * (ts[1] / ts[0] - 1.0)
        ));
    }
    let g2 = guard(&b);
    println!("end {}", g2.line);
    println!("total {:.1} s", t0.elapsed().as_secs_f64());
}

#[test]
#[ignore = "Gate N0 timing microbench; run with --release -- --ignored --nocapture in a quiet window"]
fn bench_n0_gate() {
    let b = common::backend();
    let g = guard(&b);
    println!("\n=== Gate N0 microbench (Plan N §4), {WARMUP} warm-up / median of {ITERS} ===");
    println!("{}", g.line);
    for d in &g.details {
        println!("{d}");
    }
    let allow = std::env::var("N0_ALLOW_CONTENDED").is_ok_and(|v| v == "1");
    if cfg!(debug_assertions) {
        println!("refused: not a release build");
        return;
    }
    if !g.quiet && !allow && !smoke() {
        println!("refused: the machine is not quiet (see the guard line); nothing timed");
        return;
    }
    let mut log = Log {
        mark: if g.quiet { "" } else { "  [CONTENDED]" },
        bars: Vec::new(),
    };
    let kr = common::kernels(&b, None);
    log.line(format!("hw class {:?}", kr.hw_class()));
    let mut rng = SplitMix64::new(0x0047_4E30);
    let t0 = Instant::now();
    let banks = build_banks(&b, &mut rng);
    log.line(format!(
        "synthetic banks built in {:.1} s",
        t0.elapsed().as_secs_f64()
    ));
    section_decode(&b, &kr, &mut rng, &banks, &mut log);
    section_dense_decode(&b, &kr, &mut rng, &mut log);
    section_dense_fused(&b, &kr, &mut rng, &mut log);
    section_moe_prefill(&b, &kr, &mut rng, &banks, &mut log);
    section_dense_prefill(&b, &kr, &mut rng, &mut log);

    log.line("\n--- Verdicts (a miss is MISSED, never relaxed) ---");
    for (case, value, bar, pass) in &log.bars {
        log.line(format!(
            "  {:<7} {case}: {value} | bar {bar}",
            if *pass { "PASS" } else { "MISSED" }
        ));
    }
    if smoke() {
        for (case, value, _, pass) in &log.bars {
            if case.contains("0-ULP") {
                println!(
                    "smoke: {case}: {value} ({})",
                    if *pass { "ok" } else { "FAILED" }
                );
            }
        }
        println!(
            "smoke: every section ran; {} verdict rows built (figures suppressed)",
            log.bars.len()
        );
        return;
    }
    let g2 = guard(&b);
    println!("end {}", g2.line);
    println!("total {:.1} s", t0.elapsed().as_secs_f64());
}

#[test]
#[ignore = "Task 3 (n1-v16-vcap) M=1/M=8/M=16 NVFP4/MXFP8 bucket decode (F16 & F32) and BF16 multi-proj decode microbench; run with --release -- --ignored --nocapture in a quiet window"]
fn bench_n0_v16_decode() {
    let b = common::backend();
    let g = guard(&b);
    println!(
        "\n=== Task 3 (n1-v16-vcap) M=1 vs M=8 vs M=16 decode microbench, {WARMUP} warm-up / median of {ITERS} ==="
    );
    println!("{}", g.line);
    for d in &g.details {
        println!("{d}");
    }
    let allow = std::env::var("N0_ALLOW_CONTENDED").is_ok_and(|v| v == "1");
    if cfg!(debug_assertions) {
        println!("refused: not a release build");
        return;
    }
    if !g.quiet && !allow && !smoke() {
        println!("refused: the machine is not quiet (see the guard line); nothing timed");
        return;
    }
    let log = Log {
        mark: if g.quiet { "" } else { "  [CONTENDED]" },
        bars: Vec::new(),
    };
    let kr = common::kernels(&b, None);
    let mut rng = SplitMix64::new(0x0056_3136);
    let t0 = Instant::now();
    let nv_gu = rand_native(&mut rng, NativeFmt::NvFp4, EXPERTS, 2 * I, H).upload(&b);
    let nv_dn = rand_native(&mut rng, NativeFmt::NvFp4, EXPERTS, H, I).upload(&b);
    let mx_gu = rand_native(&mut rng, NativeFmt::MxFp8, EXPERTS, 2 * I, H).upload(&b);
    let mx_dn = rand_native(&mut rng, NativeFmt::MxFp8, EXPERTS, H, I).upload(&b);

    // 1. NVFP4 / MXFP8 bucket decode at M=1, M=8, M=16 (XT=F16 and XT=F32).
    log.line("\n--- 1. Native expert decode / verify: M=1, M=8, M=16 (XT=F16 & XT=F32) ---");
    let max_rows = 16u32;
    let max_slots = max_rows * TOPK;
    let x_gu_16 = rand_view(&b, &mut rng, Elem::F16, (max_rows * H) as usize);
    let x_dn_16 = rand_view(&b, &mut rng, Elem::F16, (max_slots * I) as usize);
    let x_gu_32 = rand_view(&b, &mut rng, Elem::F32, (max_rows * H) as usize);
    let x_dn_32 = rand_view(&b, &mut rng, Elem::F32, (max_slots * I) as usize);
    let o_gu = common::alloc_out(&b, Elem::F32, (max_slots * 2 * I) as usize);
    let o_dn = common::alloc_out(&b, Elem::F32, (max_slots * H) as usize);

    for &(m, d, reps) in &[
        (1u32, 8u32, 16usize),
        (8, 32, 8),
        (8, 64, 8),
        (16, 32, 8),
        (16, 64, 8),
    ] {
        let nslots = m * TOPK;
        let id_sets: Vec<View<MetalBackend>> = (0..reps)
            .map(|r| {
                common::upload_u32(&b, &ids_with_distinct(m, TOPK, d, (r as u32 * d) % EXPERTS))
            })
            .collect();
        let cap = m.next_power_of_two().clamp(2, 16);
        let mut bucket_sets = Vec::new();
        if m > 1 {
            let mut batch = b.begin();
            for ids in &id_sets {
                let bk = buckets_owned(&b, nslots, cap);
                kr.n0_bucket_plan_into(&mut batch, ids, TOPK, EXPERTS, &bk)
                    .unwrap();
                bucket_sets.push(bk);
            }
            b.wait(b.commit(batch)).unwrap();
        }
        let og = o_gu.slice(0, u64::from(nslots * 2 * I));
        let od = o_dn.slice(0, u64::from(nslots * H));
        for (fname, gu, dn) in [("NVFP4", &nv_gu, &nv_dn), ("MXFP8", &mx_gu, &mx_dn)] {
            for (tag, xg_all, xd_all) in [("F16", &x_gu_16, &x_dn_16), ("F32", &x_gu_32, &x_dn_32)]
            {
                let xg = xg_all.slice(0, u64::from(m * H));
                let xd = xd_all.slice(0, u64::from(nslots * I));
                let t_both = time_us(&b, reps, |batch, rep| {
                    if m == 1 {
                        kr.n0_expert_m1(batch, gu, &xg, &id_sets[rep], TOPK, false, false, &og)
                            .unwrap();
                        kr.n0_expert_m1(batch, dn, &xd, &id_sets[rep], TOPK, true, false, &od)
                            .unwrap();
                    } else {
                        let bk = &bucket_sets[rep];
                        kr.n0_expert_bucket(batch, gu, &xg, bk, false, false, &og)
                            .unwrap();
                        kr.n0_expert_bucket(batch, dn, &xd, bk, true, false, &od)
                            .unwrap();
                    }
                });
                let gbs =
                    f64::from(d) * (gu.expert_bytes() + dn.expert_bytes()) as f64 / (t_both * 1e3);
                log.line(format!(
                    "  M={m:<2} D={d:<2} {fname} {tag}: {t_both:7.1} us ({gbs:6.1} GB/s)"
                ));
            }
        }
    }

    // 2. BF16 multi-proj attention decode: M=1, M=8, M=16 (q/r/gate/k/v + o).
    let copies = 10usize;
    let visits: Vec<(
        Vec<Bf16DenseLinear<MetalBackend>>,
        Bf16DenseLinear<MetalBackend>,
    )> = (0..copies)
        .map(|_| {
            (
                WAVE.iter()
                    .map(|&(_, n, _)| bf16_lin(&b, &mut rng, n, H))
                    .collect(),
                bf16_lin(&b, &mut rng, H, 3072),
            )
        })
        .collect();
    let bf_bytes = (8576.0 * 2304.0 + 3072.0 * 2304.0) * 2.0;
    log.line(format!(
        "\n--- 2. BF16 multi-proj decode M=1, M=8, M=16 (q/r/gate/k/v + o, {copies} copies = {:.0} MB) ---",
        copies as f64 * bf_bytes / 1e6
    ));
    let reps = 20usize;
    for m in [1u32, 8, 16] {
        let outs: Vec<View<MetalBackend>> = WAVE
            .iter()
            .map(|&(_, n, _)| common::alloc_out(&b, Elem::F32, (m * n) as usize))
            .collect();
        let o_out = common::alloc_out(&b, Elem::F32, (m * H) as usize);
        for act in [Elem::BF16, Elem::F16, Elem::F32] {
            let xs: Vec<View<MetalBackend>> = (0..3)
                .map(|_| rand_view(&b, &mut rng, act, (m * H) as usize))
                .collect();
            let xo = rand_view(&b, &mut rng, act, (m * 3072) as usize);
            let t_fused = time_us(&b, reps, |batch, rep| {
                let (wave, o_lin) = &visits[rep % copies];
                let projs: Vec<_> = WAVE
                    .iter()
                    .enumerate()
                    .map(|(i, &(_, _, xi))| Bf16Proj {
                        lin: &wave[i],
                        x: &xs[xi],
                        out: &outs[i],
                    })
                    .collect();
                kr.bf16_project_multi(batch, &projs, m).unwrap();
                kr.bf16_project(batch, o_lin, &xo, m, &o_out).unwrap();
            });
            log.line(format!(
                "  M={m:<2} x={act:?}: fused {t_fused:6.1} us ({:5.1} GB/s)",
                bf_bytes / (t_fused * 1e3)
            ));
        }
    }

    let g2 = guard(&b);
    println!("end {}", g2.line);
    println!("total {:.1} s", t0.elapsed().as_secs_f64());
}

// =================================================================== guard unit tests

#[test]
fn ps_parsing_and_basenames() {
    let t = "  1     0  12000 /sbin/launchd\n 500     1 4194400 /Applications/Foo.app/Contents/MacOS/Foo Helper\n 600   500  1000 /Users/x/.cargo/bin/cargo\n 700   600  3000000 target/release/deps/bench_n0-abc\nbad line\n 800     1  100 /usr/bin/rustc\n 900     1  100 /Users/x/.cargo/bin/macmon\n";
    let p = parse_ps(t);
    assert_eq!(p.len(), 6);
    assert_eq!(p[1].comm, "/Applications/Foo.app/Contents/MacOS/Foo Helper");
    assert_eq!(basename(&p[2].comm), "cargo");
    assert_eq!(ancestors(&p, 700), BTreeSet::from([600, 500, 1]));
    let (comp, anc, big) = classify(&p, 700, 2 * 1024 * 1024);
    assert_eq!(comp, vec!["rustc (pid 800, 0.00 GiB)".to_string()]);
    assert_eq!(anc.len(), 1);
    assert!(anc[0].starts_with("cargo (pid 600"));
    assert_eq!(big.len(), 1); // Foo Helper at 4.0 GiB; the bench itself (pid 700) is excluded
    assert!(big[0].starts_with("Foo Helper (pid 500"));
}

#[test]
fn vm_stat_available() {
    let s = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:                               100000.\nPages active:                             50000.\nPages speculative:                         10000.\nFile-backed pages:                         20000.\nPages purgeable:                            5000.\nPages wired down:                          30000.\nPages occupied by compressor:               1000.\n";
    let phys = 128u64 << 30;
    let want = (100000 - 10000 + 20000 + 5000) * 16384u64;
    assert_eq!(available_from_vm_stat(phys, s), Some(want));
    assert_eq!(available_from_vm_stat(1 << 20, s), Some(0));
    assert_eq!(available_from_vm_stat(phys, "garbage"), None);
}
