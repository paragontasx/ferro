//! Speculative verification tree geometry and device tables.
//!
//! A [`VerifyTree`] describes `1..=16` tentative decode rows in topological order (root at index `0` with
//! `parent = u32::MAX`, `depth = 0`; every child `r > 0` has `parent[r] < r` and `depth[r] = depth[parent[r]] + 1`).
//!
//! To guarantee **0-ULP bit-exact** parity with 1-token-at-a-time decode and prefill (EI-D8, EI-D10) across every
//! chunk boundary (`128`/`256`) and 32-key tile boundary, [`VerifyTree`] partitions the tree into its `L <= 16`
//! root-to-leaf paths (`leaf_masks`, `path_nodes`, `path_max_depth`):
//! - Committed 32-key tiles (`base + 32 <= pos0`, 97–99.98% of attention work) run **once** across all `1..=16` rows.
//! - Only the final 1–2 tiles overlapping `[pos0 .. pos0 + max_depth]` iterate over the `L` leaf paths so every row
//!   sees its exact ancestor keys at their exact `(pos0 + d) % 32` positions inside the exact same NAX `matmul2d` tile.

use gpu_rt::elem::host;
use gpu_rt::{Backend, BufKind, Elem, View};
use model_common::{ModelError, Result};

use crate::attend::MAX_DECODE_ROWS;

/// Maximum conv tail lag (`conv_k - 1` for Inkling's `conv_k = 4`, up to `MAX_CONV_K - 1 = 7`).
pub const TREE_CONV_STRIDE: usize = 3;

/// Host-side description of a `1..=16`-row verification tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifyTree {
    pub rows: u32,
    pub parents: [u32; MAX_DECODE_ROWS as usize],
    pub depths: [u32; MAX_DECODE_ROWS as usize],
    pub max_depth: u32,
    /// For each row `r` and lag `l = 1..=3` (`r * 3 + (l - 1)`):
    /// `>= 0` = row index in `0..rows`, `< 0` = `-1, -2, -3` offset from end of committed tail (`tail[keep + idx]`).
    pub conv_src: [i32; MAX_DECODE_ROWS as usize * TREE_CONV_STRIDE],
    /// Number of leaf paths (`1..=rows`).
    pub n_paths: u32,
    /// Disjoint bitmask of rows owned by leaf path `p` (each row `0..rows` belongs to exactly one leaf path).
    pub leaf_masks: [u32; MAX_DECODE_ROWS as usize],
    /// `path_nodes[p * 16 + d]` = row index at depth `d` on leaf path `p` (`d <= path_max_depth[p]`).
    pub path_nodes: [u32; MAX_DECODE_ROWS as usize * MAX_DECODE_ROWS as usize],
    /// Maximum depth of leaf path `p`.
    pub path_max_depth: [u32; MAX_DECODE_ROWS as usize],
}

impl VerifyTree {
    /// Build and validate a verification tree from topological `parents` (`len` in `1..=16`; `parents[0] == u32::MAX`,
    /// `parents[r] < r` for `r > 0`).
    pub fn from_parents(parents_in: &[u32]) -> Result<Self> {
        let n = parents_in.len();
        if n == 0 || n > MAX_DECODE_ROWS as usize {
            return Err(ModelError::Shape(format!(
                "verify tree of {n} rows (1..={MAX_DECODE_ROWS})"
            )));
        }
        if parents_in[0] != u32::MAX {
            return Err(ModelError::Shape(format!(
                "verify tree root parent must be u32::MAX, got {}",
                parents_in[0]
            )));
        }
        let max_r = MAX_DECODE_ROWS as usize;
        let mut parents = [u32::MAX; MAX_DECODE_ROWS as usize];
        let mut depths = [0u32; MAX_DECODE_ROWS as usize];
        let mut is_parent = [false; MAX_DECODE_ROWS as usize];
        let mut max_depth = 0u32;
        for r in 0..n {
            parents[r] = parents_in[r];
            if r > 0 {
                let p = parents_in[r] as usize;
                if p >= r {
                    return Err(ModelError::Shape(format!(
                        "verify tree not topological at row {r}: parent {p} >= {r}"
                    )));
                }
                is_parent[p] = true;
                let d = depths[p] + 1;
                if d >= MAX_DECODE_ROWS {
                    return Err(ModelError::Shape(format!(
                        "verify tree depth {d} >= {MAX_DECODE_ROWS}"
                    )));
                }
                depths[r] = d;
                max_depth = max_depth.max(d);
            }
        }

        // Precompute lag 1..=3 parent indices for short_conv / kv_conv_put.
        let mut conv_src = [-1i32; MAX_DECODE_ROWS as usize * TREE_CONV_STRIDE];
        for r in 0..n {
            let mut cur = r as i32;
            let mut past = 0i32;
            for lag in 0..TREE_CONV_STRIDE {
                if cur >= 0 {
                    let p = parents[cur as usize];
                    if p == u32::MAX {
                        cur = -1;
                        past = -1;
                    } else {
                        cur = p as i32;
                    }
                } else {
                    past -= 1;
                }
                conv_src[r * TREE_CONV_STRIDE + lag] = if cur >= 0 { cur } else { past };
            }
        }

        // Collect leaves and partition all rows `0..n` into disjoint root-to-leaf paths.
        let mut n_paths = 0usize;
        let mut leaf_masks = [0u32; MAX_DECODE_ROWS as usize];
        let mut path_nodes = [0u32; MAX_DECODE_ROWS as usize * MAX_DECODE_ROWS as usize];
        let mut path_max_depth = [0u32; MAX_DECODE_ROWS as usize];
        let mut assigned = 0u32;

        for r in 0..n {
            if is_parent[r] {
                continue;
            }
            let p_idx = n_paths;
            n_paths += 1;
            let md = depths[r];
            path_max_depth[p_idx] = md;
            let mut cur = r;
            loop {
                let d = depths[cur] as usize;
                path_nodes[p_idx * max_r + d] = cur as u32;
                let bit = 1u32 << cur;
                if (assigned & bit) == 0 {
                    assigned |= bit;
                    leaf_masks[p_idx] |= bit;
                }
                if parents[cur] == u32::MAX {
                    break;
                }
                cur = parents[cur] as usize;
            }
        }
        debug_assert_eq!(assigned, (1u32 << n) - 1);

        Ok(Self {
            rows: n as u32,
            parents,
            depths,
            max_depth,
            conv_src,
            n_paths: n_paths as u32,
            leaf_masks,
            path_nodes,
            path_max_depth,
        })
    }

    /// A plain linear chain of `rows` (`1..=16`): `parents = [MAX, 0, 1, ..., rows - 2]`.
    pub fn chain(rows: u32) -> Result<Self> {
        let mut p = Vec::with_capacity(rows as usize);
        for r in 0..rows {
            p.push(if r == 0 { u32::MAX } else { r - 1 });
        }
        Self::from_parents(&p)
    }

    /// True when the tree is a single contiguous linear chain `0 -> 1 -> ... -> rows - 1`.
    pub fn is_chain(&self) -> bool {
        self.n_paths == 1 && (0..self.rows as usize).all(|r| self.depths[r] == r as u32)
    }
}

/// Pre-allocated device buffers holding one decode step's [`VerifyTree`] metadata and commit path.
pub(crate) struct TreeDevice<B: Backend> {
    pub depths: View<B>,
    pub conv_src: View<B>,
    pub leaf_masks: View<B>,
    pub path_nodes: View<B>,
    pub path_max_depth: View<B>,
    pub commit_path: View<B>,
}

impl<B: Backend> TreeDevice<B> {
    pub(crate) fn alloc(b: &B) -> Result<Self> {
        let m = u64::from(MAX_DECODE_ROWS);
        let mk = |elem: Elem, len: u64| -> Result<View<B>> {
            let buf = b.alloc((len * elem.size() as u64).max(4), BufKind::Scratch)?;
            Ok(View::new(buf, elem, len))
        };
        Ok(Self {
            depths: mk(Elem::U32, m)?,
            conv_src: mk(Elem::I32, m * TREE_CONV_STRIDE as u64)?,
            leaf_masks: mk(Elem::U32, m)?,
            path_nodes: mk(Elem::U32, m * m)?,
            path_max_depth: mk(Elem::U32, m)?,
            commit_path: mk(Elem::U32, m)?,
        })
    }

    pub(crate) fn upload_tree(&self, b: &B, tree: &VerifyTree) -> Result<()> {
        b.write(
            &self.depths.buf,
            self.depths.offset,
            &host::u32_bytes(&tree.depths),
        )?;
        let cs_bytes: Vec<u8> = tree.conv_src.iter().flat_map(|v| v.to_le_bytes()).collect();
        b.write(&self.conv_src.buf, self.conv_src.offset, &cs_bytes)?;
        b.write(
            &self.leaf_masks.buf,
            self.leaf_masks.offset,
            &host::u32_bytes(&tree.leaf_masks),
        )?;
        b.write(
            &self.path_nodes.buf,
            self.path_nodes.offset,
            &host::u32_bytes(&tree.path_nodes),
        )?;
        b.write(
            &self.path_max_depth.buf,
            self.path_max_depth.offset,
            &host::u32_bytes(&tree.path_max_depth),
        )?;
        Ok(())
    }

    pub(crate) fn upload_path(&self, b: &B, path: &[u32]) -> Result<View<B>> {
        if path.len() > MAX_DECODE_ROWS as usize {
            return Err(ModelError::Shape(format!(
                "commit path len {} > {MAX_DECODE_ROWS}",
                path.len()
            )));
        }
        if !path.is_empty() {
            b.write(
                &self.commit_path.buf,
                self.commit_path.offset,
                &host::u32_bytes(path),
            )?;
        }
        Ok(self.commit_path.slice(0, path.len().max(1) as u64))
    }
}

/// Borrowed device handles for an active tree verify forward.
pub struct TreeRun<'a, B: Backend> {
    pub max_depth: u32,
    pub n_paths: u32,
    pub depths: &'a View<B>,
    pub conv_src: &'a View<B>,
    pub leaf_masks: &'a View<B>,
    pub path_nodes: &'a View<B>,
    pub path_max_depth: &'a View<B>,
}

impl<B: Backend> Clone for TreeRun<'_, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<B: Backend> Copy for TreeRun<'_, B> {}
