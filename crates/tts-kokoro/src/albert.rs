//! Stage 1: `plbert` (shared 12-iteration ALBERT encoder) + `bert_encoder (768 -> 512)`.

use gpu_rt::{Backend, Elem, View};
use ops::BidirAttnParams;

use crate::config::KokoroConfig;
use crate::error::{KokoroError, Result};
use crate::kernels::{KokoroGpu, LinearGpu, TensorLoader};

/// GPU weights for `plbert` + `bert_encoder`.
pub struct AlbertGpu<B: Backend> {
    pub vocab_size: usize,
    pub embedding_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub out_hidden_dim: usize,

    // Host lookup tables (small: ~350 KiB total)
    word_embeddings: Vec<f32>,
    position_embeddings: Vec<f32>,
    token_type_0: Vec<f32>,

    // Device weights
    emb_ln_w: View<B>,
    emb_ln_b: View<B>,
    emb_hidden_map: LinearGpu<B>,

    // Shared AlbertLayer (applied num_hidden_layers = 12 times)
    q_proj: LinearGpu<B>,
    k_proj: LinearGpu<B>,
    v_proj: LinearGpu<B>,
    attn_dense: LinearGpu<B>,
    attn_ln_w: View<B>,
    attn_ln_b: View<B>,
    ffn: LinearGpu<B>,
    ffn_output: LinearGpu<B>,
    full_ln_w: View<B>,
    full_ln_b: View<B>,

    // bert_encoder: 768 -> 512
    bert_encoder: LinearGpu<B>,
}

impl<B: Backend> AlbertGpu<B> {
    pub fn load(cfg: &KokoroConfig, loader: &TensorLoader<'_>, gpu: &KokoroGpu<B>) -> Result<Self> {
        let p = &cfg.plbert;
        let (_, word_embeddings) = loader.read_f32("bert.embeddings.word_embeddings.weight")?;
        let (_, position_embeddings) =
            loader.read_f32("bert.embeddings.position_embeddings.weight")?;
        let (_, token_type_all) =
            loader.read_f32("bert.embeddings.token_type_embeddings.weight")?;
        let token_type_0 = token_type_all[..p.embedding_size].to_vec();

        let emb_ln_w = loader.upload_f32(gpu, "bert.embeddings.LayerNorm.weight")?;
        let emb_ln_b = loader.upload_f32(gpu, "bert.embeddings.LayerNorm.bias")?;
        let emb_hidden_map =
            loader.load_linear(gpu, "bert.encoder.embedding_hidden_mapping_in", false)?;

        let lp = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let q_proj = loader.load_linear(gpu, &format!("{lp}.attention.query"), false)?;
        let k_proj = loader.load_linear(gpu, &format!("{lp}.attention.key"), false)?;
        let v_proj = loader.load_linear(gpu, &format!("{lp}.attention.value"), false)?;
        let attn_dense = loader.load_linear(gpu, &format!("{lp}.attention.dense"), false)?;
        let attn_ln_w = loader.upload_f32(gpu, &format!("{lp}.attention.LayerNorm.weight"))?;
        let attn_ln_b = loader.upload_f32(gpu, &format!("{lp}.attention.LayerNorm.bias"))?;
        let ffn = loader.load_linear(gpu, &format!("{lp}.ffn"), false)?;
        let ffn_output = loader.load_linear(gpu, &format!("{lp}.ffn_output"), false)?;
        let full_ln_w = loader.upload_f32(gpu, &format!("{lp}.full_layer_layer_norm.weight"))?;
        let full_ln_b = loader.upload_f32(gpu, &format!("{lp}.full_layer_layer_norm.bias"))?;

        let bert_encoder = loader.load_linear(gpu, "bert_encoder", false)?;

        Ok(AlbertGpu {
            vocab_size: cfg.n_token,
            embedding_size: p.embedding_size,
            hidden_size: p.hidden_size,
            intermediate_size: p.intermediate_size,
            num_attention_heads: p.num_attention_heads,
            num_hidden_layers: p.num_hidden_layers,
            max_position_embeddings: p.max_position_embeddings,
            layer_norm_eps: p.layer_norm_eps,
            out_hidden_dim: cfg.hidden_dim,
            word_embeddings,
            position_embeddings,
            token_type_0,
            emb_ln_w,
            emb_ln_b,
            emb_hidden_map,
            q_proj,
            k_proj,
            v_proj,
            attn_dense,
            attn_ln_w,
            attn_ln_b,
            ffn,
            ffn_output,
            full_ln_w,
            full_ln_b,
            bert_encoder,
        })
    }

    /// Runs `plbert` + `bert_encoder`, returning `(bert_dur [L, hidden_size], d_en_lt [L, 512])`.
    pub fn forward(
        &self,
        gpu: &KokoroGpu<B>,
        batch: &mut B::Batch,
        input_ids: &[u32],
    ) -> Result<(View<B>, View<B>)> {
        let seq_len = input_ids.len();
        if seq_len == 0 || seq_len > self.max_position_embeddings {
            return Err(KokoroError::Input(format!(
                "ALBERT input_ids length {seq_len} out of range 1..={}",
                self.max_position_embeddings
            )));
        }

        // Sum word + position + token_type(0) embeddings on host and upload [L, embedding_size].
        let emb_d = self.embedding_size;
        let mut emb_host = vec![0.0_f32; seq_len * emb_d];
        for (t, &id) in input_ids.iter().enumerate() {
            let tok = id as usize;
            if tok >= self.vocab_size {
                return Err(KokoroError::Input(format!(
                    "token id {tok} >= vocab_size ({})",
                    self.vocab_size
                )));
            }
            let w_off = tok * emb_d;
            let p_off = t * emb_d;
            let o_off = t * emb_d;
            for j in 0..emb_d {
                emb_host[o_off + j] = self.word_embeddings[w_off + j]
                    + self.position_embeddings[p_off + j]
                    + self.token_type_0[j];
            }
        }
        let emb_raw = gpu.upload_scratch_f32(&emb_host)?;
        let emb_norm = gpu.scratch(batch, Elem::F32, (seq_len * emb_d) as u64)?;
        gpu.ops.layer_norm(
            batch,
            &emb_raw,
            seq_len as u32,
            emb_d as u32,
            &self.emb_ln_w,
            &self.emb_ln_b,
            self.layer_norm_eps,
            &emb_norm,
        )?;

        let h_dim = self.hidden_size;
        let inter_dim = self.intermediate_size;
        let mut hidden = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;
        gpu.linear(batch, &self.emb_hidden_map, &emb_norm, seq_len, &hidden)?;

        let seq_lens_view = gpu.upload_scratch_u32(&[seq_len as u32])?;
        let head_dim = h_dim / self.num_attention_heads;
        let attn_params = BidirAttnParams {
            batch: 1,
            seq_len: seq_len as u32,
            num_q_heads: self.num_attention_heads as u32,
            num_kv_heads: self.num_attention_heads as u32,
            head_dim: head_dim as u32,
            scale: 1.0 / (head_dim as f32).sqrt(),
            window: None,
        };

        // Shared AlbertLayer iterated num_hidden_layers (12) times.
        let q = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;
        let k = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;
        let v = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;
        let attn_ctx = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;
        let attn_proj = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;
        let attn_res = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;
        let attn_out = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;
        let ff_mid = gpu.scratch(batch, Elem::F32, (seq_len * inter_dim) as u64)?;
        let ff_out = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;
        let ff_res = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;

        for _ in 0..self.num_hidden_layers {
            gpu.linear(batch, &self.q_proj, &hidden, seq_len, &q)?;
            gpu.linear(batch, &self.k_proj, &hidden, seq_len, &k)?;
            gpu.linear(batch, &self.v_proj, &hidden, seq_len, &v)?;

            gpu.ops
                .bidir_attn(batch, &q, &k, &v, &seq_lens_view, &attn_params, &attn_ctx)?;

            gpu.linear(batch, &self.attn_dense, &attn_ctx, seq_len, &attn_proj)?;
            gpu.ops.add(batch, &attn_proj, &hidden, &attn_res)?;
            gpu.ops.layer_norm(
                batch,
                &attn_res,
                seq_len as u32,
                h_dim as u32,
                &self.attn_ln_w,
                &self.attn_ln_b,
                self.layer_norm_eps,
                &attn_out,
            )?;

            gpu.linear_gelu(batch, &self.ffn, &attn_out, seq_len, &ff_mid)?;
            gpu.linear(batch, &self.ffn_output, &ff_mid, seq_len, &ff_out)?;
            gpu.ops.add(batch, &ff_out, &attn_out, &ff_res)?;

            let next_hidden = gpu.scratch(batch, Elem::F32, (seq_len * h_dim) as u64)?;
            gpu.ops.layer_norm(
                batch,
                &ff_res,
                seq_len as u32,
                h_dim as u32,
                &self.full_ln_w,
                &self.full_ln_b,
                self.layer_norm_eps,
                &next_hidden,
            )?;
            hidden = next_hidden;
        }

        // bert_encoder: [L, 768] -> [L, 512]
        let d_en_lt = gpu.scratch(batch, Elem::F32, (seq_len * self.out_hidden_dim) as u64)?;
        gpu.linear(batch, &self.bert_encoder, &hidden, seq_len, &d_en_lt)?;

        Ok((hidden, d_en_lt))
    }
}
