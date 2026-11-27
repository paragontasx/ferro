//! Hardware class detection (`Nax` vs `Simd`), probed once per process from `Backend::caps()`
//! and a tiny Metal 4 `matmul2d(half, int4b_format)` smoke launch, overrideable via
//! `KernelOpts::force_class` or `HIVE_HRNAX_HW=simd|nax`.

use std::sync::{Arc, OnceLock};

use gpu_rt::{Backend, BufKind, Elem, ScratchPool, View};
use hrnax_format::Tier;

use crate::api::{HrnaxDenseLinear, HrnaxKernels, HwClass, KernelOpts, Phase, RotatedInput};
use crate::error::{KernelError, Result};

/// Parse an Apple GPU architecture name like `applegpu_g17s` -> `(17, Some('s'))`.
pub fn parse_arch(name: &str) -> Option<(u32, Option<char>)> {
    let lower = name.to_ascii_lowercase();
    let tail = lower
        .strip_prefix("applegpu_g")
        .or_else(|| lower.strip_prefix('g'))?;
    let digits = tail.chars().take_while(char::is_ascii_digit).count();
    if digits == 0 || tail.len() - digits > 1 {
        return None;
    }
    let generation = tail[..digits].parse().ok()?;
    let letter = tail[digits..].chars().next();
    if letter.is_some_and(|c| !c.is_ascii_alphabetic()) {
        return None;
    }
    Some((generation, letter))
}

/// Hardware rule for Metal 4 NAX `matmul2d`: Apple GPU generation >= 17 (>= 18 for phone `p`)
/// and macOS >= 26.2.
pub fn nax_by_rule(arch: &str, os: (u32, u32, u32)) -> bool {
    let Some((generation, letter)) = parse_arch(arch) else {
        return false;
    };
    let first = if letter == Some('p') { 18 } else { 17 };
    generation >= first && (os.0, os.1) >= (26, 2)
}

fn env_class() -> Option<HwClass> {
    match std::env::var("HIVE_HRNAX_HW")
        .ok()?
        .to_ascii_lowercase()
        .as_str()
    {
        "simd" => Some(HwClass::Simd),
        "nax" => Some(HwClass::Nax),
        _ => None,
    }
}

/// Compile and execute one tiny `t4_prefill_row_nax` (M=1, K=128, N=64, zero buffers)
/// to prove Metal 4 `matmul2d(half, int4b_format)` runs cleanly on this device.
fn probe_nax<B: Backend>(k: &HrnaxKernels<B>) -> Result<()> {
    let b = k.backend();
    let lin = HrnaxDenseLinear {
        w: View::new(b.alloc(64 * 64, BufKind::Scratch)?, Elem::U8, 64 * 64),
        s: View::new(b.alloc(64 * 2, BufKind::Scratch)?, Elem::F16, 64),
        su: View::new(b.alloc(128 * 2, BufKind::Scratch)?, Elem::F16, 128),
        in_features: 128,
        out_features: 64,
        tier: Tier::T4,
    };
    let x_rot = View::new(b.alloc(128 * 2, BufKind::Scratch)?, Elem::F16, 128);
    let c = View::new(b.alloc(4, BufKind::Scratch)?, Elem::F32, 1);
    let y = View::new(b.alloc(64 * 4, BufKind::Scratch)?, Elem::F32, 64);

    let mut batch = b.begin();
    k.project_prerotated(
        &mut batch,
        &lin,
        RotatedInput {
            x_rot: &x_rot,
            c: &c,
        },
        1,
        Phase::Prefill,
        &y,
    )?;
    b.wait(b.commit(batch))?;
    let mut out = vec![0u8; 64 * 4];
    b.read(&y.buf, 0, &mut out)?;
    if gpu_rt::elem::host::decode_f32(Elem::F32, &out)
        .iter()
        .all(|v| v.is_finite())
    {
        Ok(())
    } else {
        Err(KernelError::ClassUnavailable(
            "nax",
            "NAX probe launch produced non-finite output".into(),
        ))
    }
}

impl<B: Backend> HrnaxKernels<B> {
    /// Construct `HrnaxKernels` with its own default [`ScratchPool`].
    pub fn new(backend: Arc<B>, opts: KernelOpts) -> Result<Self> {
        Self::new_with_pool(backend, opts, ScratchPool::default())
    }

    /// Construct `HrnaxKernels` sharing a caller-supplied [`ScratchPool`] (e.g., shared with `Ops`).
    pub fn new_with_pool(backend: Arc<B>, opts: KernelOpts, pool: ScratchPool<B>) -> Result<Self> {
        let caps = backend.caps().clone();
        let rule = nax_by_rule(&caps.arch_name, caps.os_version);
        let asked = opts.force_class.or_else(env_class);
        let probe_k = HrnaxKernels::with_class_and_pool(
            Arc::clone(&backend),
            HwClass::Nax,
            ScratchPool::default(),
        );

        let use_nax = match asked {
            Some(HwClass::Simd) => false,
            Some(HwClass::Nax) => {
                if !rule {
                    return Err(KernelError::ClassUnavailable(
                        "nax",
                        format!(
                            "architecture `{}` on OS {:?}",
                            caps.arch_name, caps.os_version
                        ),
                    ));
                }
                probe_nax(&probe_k)?;
                true
            }
            None => {
                static PROBED: OnceLock<std::result::Result<bool, String>> = OnceLock::new();
                let probed = PROBED.get_or_init(|| {
                    if !rule {
                        return Ok(false);
                    }
                    probe_nax(&probe_k)
                        .map(|()| true)
                        .map_err(|e| e.to_string())
                });
                match probed {
                    Ok(v) => *v,
                    Err(e) => {
                        return Err(KernelError::ClassUnavailable(
                            "nax",
                            format!("NAX probe failed on `{}`: {e}", caps.arch_name),
                        ));
                    }
                }
            }
        };

        Ok(HrnaxKernels::with_class_and_pool(
            backend,
            if use_nax { HwClass::Nax } else { HwClass::Simd },
            pool,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_parsing_and_nax_rule() {
        assert_eq!(parse_arch("applegpu_g17s"), Some((17, Some('s'))));
        assert_eq!(parse_arch("applegpu_g18p"), Some((18, Some('p'))));
        assert_eq!(parse_arch("G16X"), Some((16, Some('x'))));
        assert_eq!(parse_arch("amd"), None);
        assert!(nax_by_rule("applegpu_g17s", (26, 2, 0)));
        assert!(!nax_by_rule("applegpu_g17s", (26, 1, 9)));
        assert!(!nax_by_rule("applegpu_g17p", (27, 0, 0)));
        assert!(nax_by_rule("applegpu_g18p", (27, 0, 0)));
        assert!(!nax_by_rule("applegpu_g16s", (27, 0, 0)));
    }
}
