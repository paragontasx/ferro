//! The text weights in the twin's own form, read by checkpoint name (`model.llm.*`) with the reference's
//! renames applied in meaning (mlx-lm `checkpoint.py`): `attn_queries.N` is layer N+1's attention query, the two
//! cross-pass tensors become per looped layer `[query, key, value, mlp]`, convs `(C, 1, K)` are per channel taps
//! oldest first, experts are per expert `gate_proj` / `up_proj` / `down_proj`.

use half::bf16;
use safetensors_mmap::{Dtype, Shard};

use super::TwinError;
use super::config::TextConfig;
use super::math::Mat;

/// A plain tensor as F64: shape and values.
pub type Plain = (Vec<usize>, Vec<f64>);

/// Reads one plain tensor (BF16, F16 or F32) of a shard as F64.
pub fn read_plain(shard: &Shard, name: &str) -> Option<Result<Plain, TwinError>> {
    let t = shard.tensors().iter().find(|t| t.name == name)?;
    let bytes = shard.bytes(t);
    let shape = t.shape.iter().map(|&d| d as usize).collect();
    let values = match t.dtype {
        Some(Dtype::BF16) => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16::from_bits(u16::from_le_bytes(*b)).to_f64())
            .collect(),
        Some(Dtype::F16) => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| half::f16::from_bits(u16::from_le_bytes(*b)).to_f64())
            .collect(),
        Some(Dtype::F32) => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f64::from(f32::from_le_bytes(*b)))
            .collect(),
        _ => {
            return Some(Err(TwinError::Weights(format!(
                "{name}: dtype {} is not plain",
                t.dtype_raw
            ))));
        }
    };
    Some(Ok((shape, values)))
}

/// The K and V convolution of an attention layer.
#[derive(Clone, Debug)]
pub enum KvConv {
    /// Sliding layers: per channel taps `[C][K]`, tap `j` on input `t − (K−1) + j`.
    Static(Mat),
    /// Full layers: `static_w` `[K][C]` (row = lag) and `weight_proj` `[H·K][D]` (row `h·K + lag`).
    Dynamic { static_w: Mat, proj: Mat },
}

/// One message gate (§5.3 `gate`).
#[derive(Clone, Debug)]
pub struct MsgGate {
    pub down: Mat,
    pub forget: Mat,
    pub gain: Mat,
}

/// One expert.
#[derive(Clone, Debug)]
pub struct Expert {
    pub gate: Mat,
    pub up: Mat,
    pub down: Mat,
}

/// One decoder layer.
#[derive(Clone, Debug)]
pub struct Layer {
    pub sliding: bool,
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub r: Mat,
    pub o: Mat,
    pub gate: Mat,
    pub sink: Mat,
    pub q_scale: Vec<f64>,
    pub rel_scale: Vec<f64>,
    /// `[d_rel][R]`.
    pub rel_proj: Mat,
    pub k_conv: KvConv,
    pub v_conv: KvConv,
    /// Sliding: `[attn_norm]`; full: `[q, k, v]_input_norm`.
    pub attn_norms: Vec<Vec<f64>>,
    pub attn_sconv: Mat,
    pub mlp_sconv: Mat,
    pub mlp_norm: Vec<f64>,
    pub router: Mat,
    pub router_bias: Vec<f64>,
    pub experts: Vec<Expert>,
    /// Looped layers: gates for `[q, k, v, mlp]`.
    pub msg_gates: Option<[MsgGate; 4]>,
    /// Depth query of the attention input: none on layer 0, 1 row on sliding layers, 3 on full ones.
    pub attn_query: Option<Vec<Vec<f64>>>,
    pub mlp_query: Vec<f64>,
}

/// The whole text model.
#[derive(Clone, Debug)]
pub struct Weights {
    pub embed: Mat,
    pub embed_norm: Vec<f64>,
    pub norm: Vec<f64>,
    pub unembed: Mat,
    pub output_query: Vec<f64>,
    pub layers: Vec<Layer>,
    /// Per looped layer, the cross-pass queries in the order `[query, key, value, mlp]`.
    pub msg_queries: Vec<[Vec<f64>; 4]>,
    /// Per looped layer, the same rows in the checkpoint's order `[query, mlp, key, value]` (perturbation tests).
    pub msg_queries_checkpoint: Vec<[Vec<f64>; 4]>,
}

struct Reader<'a> {
    get: &'a dyn Fn(&str) -> Option<Result<Plain, TwinError>>,
}

impl Reader<'_> {
    fn plain(&self, name: &str, shape: &[usize]) -> Result<Vec<f64>, TwinError> {
        let (s, v) =
            (self.get)(name).ok_or_else(|| TwinError::Weights(format!("{name}: missing")))??;
        if s != shape {
            return Err(TwinError::Weights(format!(
                "{name}: shape {s:?}, expected {shape:?}"
            )));
        }
        Ok(v)
    }

    fn mat(&self, name: &str, rows: usize, cols: usize) -> Result<Mat, TwinError> {
        Ok(Mat {
            rows,
            cols,
            data: self.plain(name, &[rows, cols])?,
        })
    }

    fn vec(&self, name: &str, n: usize) -> Result<Vec<f64>, TwinError> {
        self.plain(name, &[n])
    }

    fn rows(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<Vec<f64>>, TwinError> {
        let v = self.plain(name, &[rows, cols])?;
        Ok(v.chunks_exact(cols).map(<[f64]>::to_vec).collect())
    }
}

impl Weights {
    /// From one shard holding every tensor (the tiny fixture).
    pub fn from_shard(cfg: &TextConfig, shard: &Shard) -> Result<Weights, TwinError> {
        Weights::load(cfg, &|n: &str| read_plain(shard, n))
    }

    /// From any source of plain tensors by checkpoint name.
    pub fn load(
        cfg: &TextConfig,
        get: &dyn Fn(&str) -> Option<Result<Plain, TwinError>>,
    ) -> Result<Weights, TwinError> {
        let rd = Reader { get };
        let d = cfg.hidden;
        let k = cfg.conv_k;
        let ncore = cfg.core_end - cfg.core_start;
        let mut layers = Vec::with_capacity(cfg.layers);
        for l in 0..cfg.layers {
            let p = format!("model.llm.layers.{l}.");
            let sliding = cfg.sliding(l);
            let (hq, hkv, hd) = cfg.attn_geometry(l);
            let kvd = hkv * hd;
            let conv = |c: &str| -> Result<KvConv, TwinError> {
                if sliding {
                    Ok(KvConv::Static(Mat {
                        rows: kvd,
                        cols: k,
                        data: rd.plain(&format!("{p}attn.{c}_sconv.weight"), &[kvd, 1, k])?,
                    }))
                } else {
                    Ok(KvConv::Dynamic {
                        static_w: rd.mat(&format!("{p}attn.{c}_sconv.static_w"), k, kvd)?,
                        proj: rd.mat(&format!("{p}attn.{c}_sconv.weight_proj"), hkv * k, d)?,
                    })
                }
            };
            let sconv = |name: &str| -> Result<Mat, TwinError> {
                Ok(Mat {
                    rows: d,
                    cols: k,
                    data: rd.plain(&format!("{p}{name}.weight"), &[d, 1, k])?,
                })
            };
            let attn_norms = if sliding {
                vec![rd.vec(&format!("{p}attn_norm.weight"), d)?]
            } else {
                ["q", "k", "v"]
                    .iter()
                    .map(|c| rd.vec(&format!("{p}{c}_input_norm.weight"), d))
                    .collect::<Result<_, _>>()?
            };
            let experts = (0..cfg.experts)
                .map(|e| {
                    let q = format!("{p}mlp.experts.{e}.");
                    Ok(Expert {
                        gate: rd.mat(&format!("{q}gate_proj.weight"), cfg.inter, d)?,
                        up: rd.mat(&format!("{q}up_proj.weight"), cfg.inter, d)?,
                        down: rd.mat(&format!("{q}down_proj.weight"), d, cfg.inter)?,
                    })
                })
                .collect::<Result<_, TwinError>>()?;
            let msg_gates = if cfg.in_core(l) {
                let g = |c: &str| -> Result<MsgGate, TwinError> {
                    let q = format!("{p}controllers.{c}.");
                    Ok(MsgGate {
                        down: rd.mat(&format!("{q}down_weight"), cfg.gate_rank, 2 * d)?,
                        forget: rd.mat(&format!("{q}forget_weight"), d, cfg.gate_rank)?,
                        gain: rd.mat(&format!("{q}gain_weight"), d, cfg.gate_rank)?,
                    })
                };
                // The checkpoint's `controllers.attn` is the query gate.
                Some([g("attn")?, g("k")?, g("v")?, g("mlp")?])
            } else {
                None
            };
            let attn_query = if l == 0 {
                None
            } else {
                // Layer 0 has no attention input, so checkpoint query N belongs to layer N + 1.
                let name = format!("model.llm.attn_res.attn_queries.{}", l - 1);
                Some(if sliding {
                    vec![rd.vec(&name, d)?]
                } else {
                    rd.rows(&name, 3, d)?
                })
            };
            layers.push(Layer {
                sliding,
                q: rd.mat(&format!("{p}attn.wq_du.weight"), hq * hd, d)?,
                k: rd.mat(&format!("{p}attn.wk_dv.weight"), kvd, d)?,
                v: rd.mat(&format!("{p}attn.wv_dv.weight"), kvd, d)?,
                r: rd.mat(&format!("{p}attn.wr_du.weight"), hq * cfg.d_rel, d)?,
                o: rd.mat(&format!("{p}attn.wo_ud.weight"), d, hq * hd)?,
                gate: rd.mat(&format!("{p}attn.gate_attn.weight"), hq * hd, d)?,
                sink: rd.mat(&format!("{p}attn.attn_sink_proj.weight"), hq, d)?,
                q_scale: rd.plain(&format!("{p}attn.q_l2_clip.scale"), &[hq, hd])?,
                rel_scale: rd.plain(&format!("{p}attn.rel_l2_clip.scale"), &[hq, cfg.d_rel])?,
                rel_proj: rd.mat(
                    &format!("{p}attn.rel_logits_proj.proj"),
                    cfg.d_rel,
                    cfg.rel_len(l),
                )?,
                k_conv: conv("k")?,
                v_conv: conv("v")?,
                attn_norms,
                attn_sconv: sconv("attn_sconv")?,
                mlp_sconv: sconv("mlp_sconv")?,
                mlp_norm: rd.vec(&format!("{p}mlp_norm.weight"), d)?,
                router: rd.mat(&format!("{p}mlp.gate.weight"), cfg.experts, d)?,
                router_bias: rd.vec(&format!("{p}mlp.gate.bias"), cfg.experts)?,
                experts,
                msg_gates,
                attn_query,
                mlp_query: rd.vec(&format!("model.llm.attn_res.mlp_queries.{l}"), d)?,
            });
        }
        // [query, mlp] and [key, value] rows per looped layer; the forward reads [query, key, value, mlp].
        let q = rd.rows("model.llm.middle_cycle_cross_pass_queries", 2 * ncore, d)?;
        let kv = rd.rows("model.llm.middle_cycle_cross_pass_kv_queries", 2 * ncore, d)?;
        let msg_queries = (0..ncore)
            .map(|i| {
                [
                    q[2 * i].clone(),
                    kv[2 * i].clone(),
                    kv[2 * i + 1].clone(),
                    q[2 * i + 1].clone(),
                ]
            })
            .collect();
        let msg_queries_checkpoint = (0..ncore)
            .map(|i| {
                [
                    q[2 * i].clone(),
                    q[2 * i + 1].clone(),
                    kv[2 * i].clone(),
                    kv[2 * i + 1].clone(),
                ]
            })
            .collect();
        Ok(Weights {
            embed: rd.mat("model.llm.embed.weight", cfg.vocab, d)?,
            embed_norm: rd.vec("model.llm.embed_norm.weight", d)?,
            norm: rd.vec("model.llm.norm.weight", d)?,
            unembed: rd.mat("model.llm.unembed.weight", cfg.vocab, d)?,
            output_query: rd.vec("model.llm.attn_res.output_query", d)?,
            layers,
            msg_queries,
            msg_queries_checkpoint,
        })
    }
}
