//! Memory: host readings, resident memory bill, and process footprint queries.
//!
//! All `unsafe` machine readings (`host_statistics64`, `sysctl`, `proc_*`, `statvfs`) are confined
//! to this file. Everything else is pure arithmetic; the refusal decision is `preflight::decide`.

/// Memory bill: `weights + state(ctx) + scratch + safety`, compared against budget and machine readings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bill {
    pub weights: u64,
    pub state: u64,
    pub scratch: u64,
    pub safety: u64,
    pub required: u64,
}

impl Bill {
    pub fn new(weights: u64, state: u64) -> Self {
        let (scratch, safety) = (SCRATCH_RESERVE, SAFETY);
        let required = weights
            .saturating_add(state)
            .saturating_add(scratch)
            .saturating_add(safety);
        Bill {
            weights,
            state,
            scratch,
            safety,
            required,
        }
    }
}

/// Machine readings the preflight decides on. Tests inject them; the binary reads them from
/// `host_statistics64`/`hw.memsize` and Metal.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Readings {
    /// Host available memory in bytes; `None` = unread (does not block). Zero blocks.
    pub host_available: Option<u64>,
    /// Metal headroom: `caps.recommended_working_set − memory().device_allocated`; `None` = unread.
    pub metal_headroom: Option<u64>,
}

/// Default scratch reserve (3.5 GiB).
pub const SCRATCH_RESERVE: u64 = 7 << 29;

/// Load safety net: 1 GiB.
pub const SAFETY: u64 = 1 << 30;

/// Device buffer alignment rounding (16 KiB).
pub const ROUND: u64 = 16 << 10;

/// Processes at or above 2 GiB are listed in preflight diagnostics.
pub const HEAVY_PROCESS: u64 = 2 << 30;

/// Page-count part of a `host_statistics64` reading.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VmPages {
    pub free: u64,
    pub speculative: u64,
    /// File-backed pages (`external_page_count`).
    pub external: u64,
    pub wired: u64,
    pub compressor: u64,
    /// Volatile anonymous pages the OS drops on demand.
    pub purgeable: u64,
}

/// Available host memory on macOS: reclaimable classes `(free − speculative + external + purgeable)
/// × page`, capped by RAM outside `wired + compressor`. Counters that disagree never underflow.
pub fn available_bytes(total: u64, page: u64, vm: VmPages) -> u64 {
    if total == 0 || page == 0 {
        return 0;
    }
    let reclaimable = (vm.free.saturating_sub(vm.speculative))
        .saturating_add(vm.external)
        .saturating_add(vm.purgeable);
    let outside = total.saturating_sub(vm.wired.saturating_add(vm.compressor).saturating_mul(page));
    reclaimable.saturating_mul(page).min(outside)
}

/// Real reading (macOS): `hw.memsize` and `host_statistics64(HOST_VM_INFO64)`.
#[cfg(target_os = "macos")]
pub fn host_available() -> Option<u64> {
    let total = total_mem()?;
    let page = page_size()?;
    let vm = vm_pages()?;
    Some(available_bytes(total, page, vm))
}

#[cfg(not(target_os = "macos"))]
pub fn host_available() -> Option<u64> {
    None
}

/// Physical RAM in bytes (`hw.memsize` on macOS).
#[cfg(target_os = "macos")]
pub fn host_total() -> Option<u64> {
    total_mem()
}

#[cfg(not(target_os = "macos"))]
pub fn host_total() -> Option<u64> {
    None
}

/// `hw.memsize`, the machine's physical RAM.
#[cfg(target_os = "macos")]
fn total_mem() -> Option<u64> {
    use std::ffi::CString;
    let name = CString::new("hw.memsize").ok()?;
    let mut value: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `name` is a NUL-terminated string; `value`/`len` are a writable u64 out-buffer of `len` bytes.
    if unsafe {
        libc::sysctlbyname(
            name.as_ptr(),
            std::ptr::addr_of_mut!(value).cast(),
            std::ptr::addr_of_mut!(len),
            std::ptr::null_mut(),
            0,
        )
    } != 0
    {
        return None;
    }
    Some(value)
}

#[cfg(target_os = "macos")]
fn page_size() -> Option<u64> {
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    u64::try_from(page).ok()
}

/// One `host_statistics64(HOST_VM_INFO64)` reading, in pages.
#[cfg(target_os = "macos")]
fn vm_pages() -> Option<VmPages> {
    unsafe extern "C" {
        fn mach_host_self() -> libc::mach_port_t;
    }
    // SAFETY: `mach_host_self` takes no arguments and returns the host port this task holds.
    let host = unsafe { mach_host_self() };
    let mut vm: libc::vm_statistics64_data_t = unsafe { std::mem::zeroed() };
    let mut count = libc::HOST_VM_INFO64_COUNT;
    // SAFETY: `host_statistics64` fills `&mut vm`, whose size `count` declares.
    let ok = unsafe {
        libc::host_statistics64(host, libc::HOST_VM_INFO64, (&raw mut vm).cast(), &mut count)
    };
    if ok != libc::KERN_SUCCESS {
        return None;
    }
    Some(VmPages {
        free: u64::from(vm.free_count),
        speculative: u64::from(vm.speculative_count),
        external: u64::from(vm.external_page_count),
        wired: u64::from(vm.wire_count),
        compressor: u64::from(vm.compressor_page_count),
        purgeable: u64::from(vm.purgeable_count),
    })
}

/// Metal's headroom: `recommended_working_set − device_allocated`, never underflowing.
pub fn metal_headroom(recommended_working_set: u64, device_allocated: u64) -> u64 {
    recommended_working_set.saturating_sub(device_allocated)
}

/// One process above `HEAVY_PROCESS`, listed in preflight diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Heavy {
    pub pid: i32,
    pub path: String,
    pub bytes: u64,
}

/// Every process whose physical footprint is at least `HEAVY_PROCESS`, largest first. Read-only.
#[cfg(target_os = "macos")]
pub fn heavy_processes() -> Vec<Heavy> {
    let mut pids = vec![0_i32; 8192];
    // SAFETY: `pids` is a writable buffer of `4 · len` bytes, the size `proc_listpids` is given.
    let n = unsafe {
        libc::proc_listpids(
            PROC_ALL_PIDS,
            0,
            pids.as_mut_ptr().cast(),
            (pids.len() * std::mem::size_of::<i32>()) as i32,
        )
    };
    if n <= 0 {
        return Vec::new();
    }
    let n = ((n as usize) / std::mem::size_of::<i32>()).min(pids.len());
    let mut out = Vec::new();
    for &pid in &pids[..n] {
        if pid <= 0 {
            continue;
        }
        let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
        // SAFETY: `info` is a writable `rusage_info_v2`, the struct `RUSAGE_INFO_V2` fills.
        let ok =
            unsafe { libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V2, (&raw mut info).cast()) };
        if ok != 0 || info.ri_phys_footprint < HEAVY_PROCESS {
            continue;
        }
        let mut path = [0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
        // SAFETY: `path` is a writable buffer of its full length, which `proc_pidpath` is given.
        let len = unsafe { libc::proc_pidpath(pid, path.as_mut_ptr().cast(), path.len() as u32) };
        let name = if len > 0 {
            String::from_utf8_lossy(&path[..(len as usize).min(path.len())])
                .trim_end_matches('\0')
                .to_owned()
        } else {
            format!("pid {pid}")
        };
        out.push(Heavy {
            pid,
            path: name,
            bytes: info.ri_phys_footprint,
        });
    }
    out.sort_by_key(|h| std::cmp::Reverse(h.bytes));
    out
}

#[cfg(not(target_os = "macos"))]
pub fn heavy_processes() -> Vec<Heavy> {
    Vec::new()
}

/// `PROC_ALL_PIDS` of libproc.h.
#[cfg(target_os = "macos")]
const PROC_ALL_PIDS: u32 = 1;

/// This process's physical memory footprint (`ri_phys_footprint`) in bytes, via
/// `proc_pid_rusage(RUSAGE_INFO_V2)`. Returns `None` on failure or off macOS.
#[cfg(target_os = "macos")]
pub fn footprint() -> Option<u64> {
    // SAFETY: `getpid` is always safe to call and returns the current process id.
    let pid = unsafe { libc::getpid() };
    let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a writable `rusage_info_v2`, the struct `RUSAGE_INFO_V2` fills.
    let ok = unsafe { libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V2, (&raw mut info).cast()) };
    if ok != 0 {
        return None;
    }
    Some(info.ri_phys_footprint)
}

#[cfg(not(target_os = "macos"))]
pub fn footprint() -> Option<u64> {
    None
}

/// This process's largest physical footprint since it started (`ri_lifetime_max_phys_footprint`,
/// `RUSAGE_INFO_V4`). `None` on failure or off macOS.
#[cfg(target_os = "macos")]
pub fn peak_footprint() -> Option<u64> {
    // SAFETY: `getpid` is always safe to call and returns the current process id.
    let pid = unsafe { libc::getpid() };
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a writable `rusage_info_v4`, the struct `RUSAGE_INFO_V4` fills.
    let ok = unsafe { libc::proc_pid_rusage(pid, libc::RUSAGE_INFO_V4, (&raw mut info).cast()) };
    if ok != 0 {
        return None;
    }
    Some(info.ri_lifetime_max_phys_footprint)
}

#[cfg(not(target_os = "macos"))]
pub fn peak_footprint() -> Option<u64> {
    None
}

/// Free bytes available to an unprivileged user on the volume holding `path` (`statvfs`).
#[cfg(unix)]
pub fn volume_free(path: &std::path::Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    // SAFETY: an all-zero `libc::statvfs` is a valid initial value of a plain C struct.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `c` is a NUL-terminated path and `s` is a writable `statvfs` struct.
    let rc = unsafe { libc::statvfs(c.as_ptr(), &mut s) };
    (rc == 0).then(|| (s.f_bavail as u64).saturating_mul(s.f_frsize as u64))
}

#[cfg(not(unix))]
pub fn volume_free(_path: &std::path::Path) -> Option<u64> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn available_matches_vm_formula() {
        let gb = 1u64 << 30;
        let page = 16_384u64;
        let ppg = gb / page;
        let case =
            |total: u64, free: u64, spec: u64, ext: u64, wired: u64, comp: u64, purge: u64| {
                available_bytes(
                    total,
                    page,
                    VmPages {
                        free: free * ppg,
                        speculative: spec * ppg,
                        external: ext * ppg,
                        wired: wired * ppg,
                        compressor: comp * ppg,
                        purgeable: purge * ppg,
                    },
                )
            };
        assert_eq!(case(128 * gb, 8, 2, 26, 83, 1, 0), 32 * gb);
        assert_eq!(case(16 * gb, 6, 0, 6, 9, 1, 0), 6 * gb);
        assert_eq!(case(16 * gb, 1, 5, 4, 0, 0, 0), 4 * gb);
        assert_eq!(case(0, 1, 1, 1, 1, 1, 0), 0);
        assert_eq!(case(16 * gb, 6, 0, 6, 16, 0, 0), 0);
    }

    #[test]
    fn metal_headroom_never_underflows() {
        assert_eq!(metal_headroom(10, 4), 6);
        assert_eq!(metal_headroom(4, 10), 0);
        assert_eq!(metal_headroom(0, 0), 0);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn heavy_processes_reads_only() {
        for h in heavy_processes() {
            assert!(h.bytes >= HEAVY_PROCESS);
            assert!(!h.path.is_empty());
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn self_footprint_is_positive() {
        let bytes = footprint().expect("footprint() must succeed on macOS");
        assert!(bytes > 0, "expected positive process footprint");
    }
}
