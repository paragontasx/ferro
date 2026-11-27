//! The tiny targets on the GPU (T13): [`TinyTarget`]'s embedding table, `embed_norm` and head uploaded, so a whole
//! round runs on the device in tests. `embed_gpu` is ops' gather (plus its RMS norm when the target is normed) and
//! `head_gpu` ops' matmul over the first `valid_vocab` rows, FP32 out: the same bytes as the CPU side.

use gpu_rt::{Backend, BufKind, Elem, View};
use ops::{Ops, OpsError, PlainWeight};

use super::tiny::TinyTarget;
use crate::target::{DraftTarget, DraftTargetGpu, Embedding, TargetFacts};

/// A [`TinyTarget`] with its tables on the device.
pub struct TinyGpuTarget<B: Backend> {
    pub cpu: TinyTarget,
    embed: View<B>,
    embed_norm: View<B>,
    head: PlainWeight<B>,
}

fn upload<B: Backend>(b: &B, vals: &[f32]) -> Result<View<B>, OpsError> {
    let bytes = gpu_rt::elem::host::encode_f32(Elem::BF16, vals);
    let buf = b.alloc(bytes.len() as u64, BufKind::Weights)?;
    b.write(&buf, 0, &bytes)?;
    Ok(View::new(buf, Elem::BF16, vals.len() as u64))
}

impl<B: Backend> TinyGpuTarget<B> {
    pub fn new(b: &B, cpu: TinyTarget) -> Result<Self, OpsError> {
        let (h, v) = (cpu.facts.hidden, cpu.facts.valid_vocab);
        let embed = upload(b, &cpu.embed)?;
        let embed_norm = upload(b, &cpu.embed_norm)?;
        let head = PlainWeight {
            w: upload(b, &cpu.head[..v * h])?,
            groups: 1,
            out_features: v as u32,
            in_features: h as u32,
        };
        Ok(TinyGpuTarget {
            cpu,
            embed,
            embed_norm,
            head,
        })
    }
}

impl<B: Backend> DraftTarget for TinyGpuTarget<B> {
    fn facts(&self) -> &TargetFacts {
        self.cpu.facts()
    }

    fn embed(&self, ids: &[u32]) -> Vec<f32> {
        self.cpu.embed(ids)
    }

    fn head_logits(&self, rows: &[f32], n: usize) -> Vec<f32> {
        self.cpu.head_logits(rows, n)
    }
}

impl<B: Backend> DraftTargetGpu<B> for TinyGpuTarget<B> {
    fn embed_gpu(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        ids: &[u32],
        out: &View<B>,
    ) -> Result<(), OpsError> {
        let h = self.facts().hidden as u32;
        let idv = ops.scratch(batch, Elem::U32, ids.len() as u64)?;
        ops.backend()
            .write(&idv.buf, idv.offset, &gpu_rt::elem::host::u32_bytes(ids))?;
        match self.facts().embedding {
            Embedding::Raw => ops.gather_rows(batch, &self.embed, h, &idv, 1, out),
            Embedding::Normed => {
                let raw = ops.scratch(batch, Elem::BF16, out.len)?;
                ops.gather_rows(batch, &self.embed, h, &idv, 1, &raw)?;
                ops.rms_norm(
                    batch,
                    &raw,
                    ids.len() as u32,
                    h,
                    Some(&self.embed_norm),
                    1e-6,
                    out,
                )
            }
        }
    }

    fn head_gpu(
        &self,
        ops: &Ops<B>,
        batch: &mut B::Batch,
        rows: &View<B>,
        n: u32,
        logits: &View<B>,
    ) -> Result<(), OpsError> {
        ops.matmul(batch, &self.head, rows, n, logits)
    }
}

/// The tiny drafter for `facts` from `seed` three ways: the twin and its target, and the same weights and tables on
/// the device (`tiny_twin`'s weights, bit for bit).
pub fn tiny_gpu<B: Backend>(
    kit: crate::kernels::Kit<B>,
    facts: TargetFacts,
    seed: u64,
) -> Result<
    (
        crate::twin::TwinDrafter,
        TinyTarget,
        crate::forward::GpuDrafter<B>,
        TinyGpuTarget<B>,
    ),
    OpsError,
> {
    let (twin, target) = super::tiny::tiny_twin(facts, seed);
    let tensors = super::tiny::random_tensors(&twin.cfg, seed);
    let w = crate::forward::DeviceWeights::from_bits(kit.backend().as_ref(), &twin.cfg, |name| {
        tensors
            .iter()
            .find(|t| t.0 == name)
            .unwrap_or_else(|| panic!("{name}"))
            .2
            .clone()
    })?;
    let gt = TinyGpuTarget::new(kit.backend().as_ref(), target.clone())?;
    let gd = crate::forward::GpuDrafter::new(kit, twin.cfg.clone(), w);
    Ok((twin, target, gd, gt))
}
