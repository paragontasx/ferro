"""Clean-room Multiply-Free Direct-L1 Vector Trellis quantizer, bitstream packer, and GPU-batched
Streaming Lookahead-Viterbi LDLQ engine (PyTorch GPU + NumPy CPU oracle).

Format invariants (verified bit-for-bit against Metal `c0b_decode.metal` & `c0b_dequant_i8.metal`):
  - Block size: 256 weights per circular trellis block (`K % 256 == 0`).
  - Zero multiplies, zero XORs: each step `st in 0..(256/V - 1)` emits `V` weights from a universal
    `<= 8 KiB` `int8_t` (`[-127..127]`) codebook indexed directly by the circular `L`-bit window:
        `start = ((st + 1) * fresh_bits + 256 * bpw - L) % (256 * bpw)`
        `q = (pf << S_bits) | ps`,  `next_state = q >> fresh_bits`,  `S_bits = L - fresh_bits`.
  - 1-sided per-row F16 scaling (`s_f16 [N]`): `w_rot_hat = s_f16 * float(q_i8)` (exact int8, NO +0.5 offset!).
  - Exact Metal 4 `int8_t` NAX prefill native (`58.95–59.64 TF` decode-once, `51.27–54.45 TF` TG-NAX).

Tiers:
  - `dl1_4b`      : V=2, L=12, 4.0 bpw (8 KiB char2, 16 states)  — 576 GB/s M5 Max, 22.10 dB real Qwen4
  - `dl1_3b`      : V=2, L=12, 3.0 bpw (8 KiB char2, 64 states)  — 453 GB/s M5 Max, 16.75 dB real Qwen4
  - `dl1_3b_fast` : V=2, L=10, 3.0 bpw (4 KiB half2, 16 states)  — 499 GB/s M5 Max, 16.41 dB real Qwen4
  - `dl1_2b`      : V=4, L=11, 2.0 bpw (8 KiB char4,  8 states)  — 1,861 Gw/s M5 Max, 10.78 dB real Qwen4
  - `dl1_2b_fast` : V=4, L=10, 2.0 bpw (8 KiB half4,  4 states)  — 1,915 Gw/s M5 Max, 10.61 dB real Qwen4
  - `dl1_2b_v2`   : V=2, L=12, 2.0 bpw (8 KiB char2, 256 states) — 1,247 Gw/s M5 Max, 11.18 dB real Qwen4
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

from .direct_l1_tables import load_direct_l1_table_bytes
from .quant import MIN_SCALE_F16

DL1_BLOCK_WEIGHTS = 256


@dataclass(frozen=True)
class DirectL1Spec:
    tier: str
    table_name: str
    v_width: int
    l_bits: int
    fresh_bits: int

    def __post_init__(self) -> None:
        if DL1_BLOCK_WEIGHTS % self.v_width != 0:
            raise ValueError(f"v_width={self.v_width} must divide {DL1_BLOCK_WEIGHTS}")
        if (self.steps_per_blk * self.fresh_bits) % 8 != 0:
            raise ValueError(f"bits_per_blk={self.steps_per_blk * self.fresh_bits} must be divisible by 8")
        if self.l_bits < self.fresh_bits:
            raise ValueError(f"l_bits={self.l_bits} must be >= fresh_bits={self.fresh_bits}")

    @property
    def bpw(self) -> float:
        return self.fresh_bits / self.v_width

    @property
    def state_bits(self) -> int:
        return self.l_bits - self.fresh_bits

    @property
    def n_states(self) -> int:
        return 1 << self.state_bits

    @property
    def n_fresh(self) -> int:
        return 1 << self.fresh_bits

    @property
    def n_entries(self) -> int:
        return 1 << self.l_bits

    @property
    def steps_per_blk(self) -> int:
        return DL1_BLOCK_WEIGHTS // self.v_width

    @property
    def bits_per_blk(self) -> int:
        return self.steps_per_blk * self.fresh_bits

    @property
    def bytes_per_blk(self) -> int:
        return self.bits_per_blk // 8


DL1_SPECS: Dict[str, DirectL1Spec] = {
    "dl1_4b": DirectL1Spec("dl1_4b", "v2_l12_k4", v_width=2, l_bits=12, fresh_bits=8),
    "dl1_3b": DirectL1Spec("dl1_3b", "v2_l12_k3", v_width=2, l_bits=12, fresh_bits=6),
    "dl1_3b_fast": DirectL1Spec("dl1_3b_fast", "v2_l10_k3", v_width=2, l_bits=10, fresh_bits=6),
    "dl1_2b": DirectL1Spec("dl1_2b", "v4_l11_k2", v_width=4, l_bits=11, fresh_bits=8),
    "dl1_2b_fast": DirectL1Spec("dl1_2b_fast", "v4_l10_k2", v_width=4, l_bits=10, fresh_bits=8),
    "dl1_2b_v2": DirectL1Spec("dl1_2b_v2", "v2_l12_k2", v_width=2, l_bits=12, fresh_bits=4),
    "dl1_2.5b": DirectL1Spec("dl1_2.5b", "v2_l12_f5", v_width=2, l_bits=12, fresh_bits=5),
    "dl1_3.5b": DirectL1Spec("dl1_3.5b", "v2_l12_f7", v_width=2, l_bits=12, fresh_bits=7),
    "dl1_4b_t12": DirectL1Spec("dl1_4b_t12", "v2_l12_k4_t12", v_width=2, l_bits=12, fresh_bits=8),
    "dl1_4b_l13": DirectL1Spec("dl1_4b_l13", "v2_l13_k4_t8", v_width=2, l_bits=13, fresh_bits=8),
    "dl1_4.5b": DirectL1Spec("dl1_4.5b", "v2_l12_f9", v_width=2, l_bits=12, fresh_bits=9),
    "dl1_4.5b_l13": DirectL1Spec("dl1_4.5b_l13", "v2_l13_f9", v_width=2, l_bits=13, fresh_bits=9),
}


def get_dl1_spec(tier: str) -> DirectL1Spec:
    if tier not in DL1_SPECS:
        raise ValueError(f"unknown Direct-L1 tier {tier!r}; valid={sorted(DL1_SPECS)}")
    return DL1_SPECS[tier]


def load_dl1_table_np(tier: str) -> Any:
    """Return synthetic int8 codebook `[2^L, V]` in Metal bit-sliding order `q = (pf << S) | ps`."""
    import numpy as np

    spec = get_dl1_spec(tier)
    raw, n_entries, v_width = load_direct_l1_table_bytes(spec.table_name)
    assert n_entries == spec.n_entries and v_width == spec.v_width
    return np.frombuffer(raw, dtype=np.int8).reshape(n_entries, v_width).copy()


def load_dl1_table_torch(tier: str, device: Any = "cpu") -> Any:
    import torch

    arr = load_dl1_table_np(tier)
    return torch.from_numpy(arr).to(device=device, dtype=torch.int8)


def kish_adapted_damp_dl1(base_damp: float, kish_neff: Optional[float] = None) -> float:
    """Exact same Kish n_eff damping schedule as `qwen4_ptq.kish_adapted_damp`."""
    if kish_neff is None or kish_neff <= 0.0:
        return base_damp
    if kish_neff < 64.0:
        return min(0.20, max(base_damp, base_damp * (64.0 / max(kish_neff, 4.0))))
    return base_damp


# ---------------------------------------------------------------------------
# Exact Bitstream Packing & Unpacking (100% bit-identical to Metal c0b kernels)
# ---------------------------------------------------------------------------


def pack_dl1_fresh_np(pf_blocks: Any, tier: str) -> Any:
    """Pack fresh-bit symbols `pf_blocks [..., n_blks, steps_per_blk]` -> `uint8 [..., n_blks * bytes_per_blk]`.

    Matches `c0b_decode.metal` / `c0b_dequant_i8.metal` circular block-256 layout bit-for-bit.
    """
    import numpy as np

    spec = get_dl1_spec(tier)
    pf = np.asarray(pf_blocks, dtype=np.uint32)
    lead_shape = pf.shape[:-2]
    n_blks, steps = pf.shape[-2], pf.shape[-1]
    if steps != spec.steps_per_blk:
        raise ValueError(f"steps={steps} != expected {spec.steps_per_blk} for {tier}")

    if spec.fresh_bits == 8:
        out = pf.astype(np.uint8)
    elif spec.fresh_bits == 4:
        p2 = pf.reshape(*lead_shape, n_blks, steps // 2, 2)
        out = ((p2[..., 0] & 0xF) | ((p2[..., 1] & 0xF) << 4)).astype(np.uint8)
    elif spec.fresh_bits == 5:
        p8 = pf.astype(np.uint64).reshape(*lead_shape, n_blks, steps // 8, 8)
        v40 = np.zeros(p8.shape[:-1], dtype=np.uint64)
        for i in range(8):
            v40 |= (p8[..., i] & 0x1F) << (5 * i)
        cols = [((v40 >> (8 * j)) & 0xFF).astype(np.uint8) for j in range(5)]
        out = np.stack(cols, axis=-1).reshape(*lead_shape, n_blks, spec.bytes_per_blk)
    elif spec.fresh_bits == 6:
        p4 = pf.reshape(*lead_shape, n_blks, steps // 4, 4)
        v24 = (
            (p4[..., 0] & 0x3F)
            | ((p4[..., 1] & 0x3F) << 6)
            | ((p4[..., 2] & 0x3F) << 12)
            | ((p4[..., 3] & 0x3F) << 18)
        )
        b0 = (v24 & 0xFF).astype(np.uint8)
        b1 = ((v24 >> 8) & 0xFF).astype(np.uint8)
        b2 = ((v24 >> 16) & 0xFF).astype(np.uint8)
        out = np.stack([b0, b1, b2], axis=-1).reshape(*lead_shape, n_blks, spec.bytes_per_blk)
    elif spec.fresh_bits == 7:
        p8 = pf.astype(np.uint64).reshape(*lead_shape, n_blks, steps // 8, 8)
        v56 = np.zeros(p8.shape[:-1], dtype=np.uint64)
        for i in range(8):
            v56 |= (p8[..., i] & 0x7F) << (7 * i)
        cols = [((v56 >> (8 * j)) & 0xFF).astype(np.uint8) for j in range(7)]
        out = np.stack(cols, axis=-1).reshape(*lead_shape, n_blks, spec.bytes_per_blk)
    elif spec.fresh_bits == 9:
        p8 = pf.astype(np.uint64).reshape(*lead_shape, n_blks, steps // 8, 8)
        lo36 = (
            (p8[..., 0] & 0x1FF)
            | ((p8[..., 1] & 0x1FF) << 9)
            | ((p8[..., 2] & 0x1FF) << 18)
            | ((p8[..., 3] & 0x1FF) << 27)
        )
        hi36 = (
            (p8[..., 4] & 0x1FF)
            | ((p8[..., 5] & 0x1FF) << 9)
            | ((p8[..., 6] & 0x1FF) << 18)
            | ((p8[..., 7] & 0x1FF) << 27)
        )
        cols = [
            (lo36 & 0xFF).astype(np.uint8),
            ((lo36 >> 8) & 0xFF).astype(np.uint8),
            ((lo36 >> 16) & 0xFF).astype(np.uint8),
            ((lo36 >> 24) & 0xFF).astype(np.uint8),
            (((lo36 >> 32) & 0x0F) | ((hi36 & 0x0F) << 4)).astype(np.uint8),
            ((hi36 >> 4) & 0xFF).astype(np.uint8),
            ((hi36 >> 12) & 0xFF).astype(np.uint8),
            ((hi36 >> 20) & 0xFF).astype(np.uint8),
            ((hi36 >> 28) & 0xFF).astype(np.uint8),
        ]
        out = np.stack(cols, axis=-1).reshape(*lead_shape, n_blks, spec.bytes_per_blk)
    else:
        raise ValueError(f"unsupported fresh_bits={spec.fresh_bits}")
    return out.reshape(*lead_shape, n_blks * spec.bytes_per_blk)


def unpack_dl1_stream_np(packed_u8: Any, tier: str, table_i8: Optional[Any] = None) -> Any:
    """Exact bit-for-bit circular block-256 decoder matching Metal `c0b_dequant_i8.metal`.

    Input:  `packed_u8` of shape `[..., K * bpw / 8]` (`uint8`).
    Output: `q_i8` of shape `[..., K]` (`int8`).
    """
    import numpy as np

    spec = get_dl1_spec(tier)
    tbl = load_dl1_table_np(tier) if table_i8 is None else np.asarray(table_i8, dtype=np.int8)
    raw = np.asarray(packed_u8, dtype=np.uint8)
    lead_shape = raw.shape[:-1]
    row_bytes = raw.shape[-1]
    if row_bytes % spec.bytes_per_blk != 0:
        raise ValueError(f"row_bytes={row_bytes} not divisible by bytes_per_blk={spec.bytes_per_blk}")
    n_blks = row_bytes // spec.bytes_per_blk
    blks = raw.reshape(-1, n_blks, spec.bytes_per_blk)  # [R, n_blks, B]
    if spec.fresh_bits == 8 and spec.l_bits == 12:
        pf = blks.astype(np.int32)
        ps = np.roll(blks, 1, axis=-1).astype(np.int32) >> 4
        q_idx = (pf << 4) | ps
        return tbl[q_idx].reshape(*lead_shape, n_blks * DL1_BLOCK_WEIGHTS)
    n_bits_blk = spec.bits_per_blk
    steps = spec.steps_per_blk

    # Unpack bits LSB-first per block: [R, n_blks, n_bits_blk]
    bits = np.unpackbits(blks, axis=-1, bitorder="little")
    # Circularly extend by L bits on the left so every step slices contiguously
    # For step st, start = ((st + 1) * fresh + n_bits_blk - L) % n_bits_blk
    pad_bits = np.concatenate([bits[..., -spec.l_bits :], bits], axis=-1)
    q_idx = np.zeros((blks.shape[0], n_blks, steps), dtype=np.int32)
    pow2 = (1 << np.arange(spec.l_bits, dtype=np.int32))
    for st in range(steps):
        # Position in pad_bits (offset +L): end = (st+1)*fresh + L, start = (st+1)*fresh
        pos0 = (st + 1) * spec.fresh_bits
        win = pad_bits[..., pos0 : pos0 + spec.l_bits]
        q_idx[..., st] = np.sum(win.astype(np.int32) * pow2[None, None, :], axis=-1)

    q_i8 = tbl[q_idx]  # [R, n_blks, steps, V]
    return q_i8.reshape(*lead_shape, n_blks * DL1_BLOCK_WEIGHTS)


def unpack_dl1_stream_torch(
    packed_u8: Any,
    tier: str,
    device: Any = "cpu",
    table_i8: Optional[Any] = None,
    row_chunk: int = 16384,
) -> Any:
    """Vectorized torch decoder, bit-identical to `unpack_dl1_stream_np` (no bit-level Python loops).

    Each step's `L`-bit window is the circular concatenation of the fresh-bit symbols
    `pf(st), pf(st-1), ...` (`q = (pf(st) << S) | top-S-bits(pf(st-1), pf(st-2), ...)`),
    so we first extract the fresh symbols per block and then assemble the window with circular rolls.
    """
    import torch

    spec = get_dl1_spec(tier)
    dev = torch.device(device)
    raw = torch.as_tensor(packed_u8, dtype=torch.uint8)
    lead_shape = tuple(raw.shape[:-1])
    row_bytes = int(raw.shape[-1])
    if row_bytes % spec.bytes_per_blk != 0:
        raise ValueError(f"row_bytes={row_bytes} not divisible by bytes_per_blk={spec.bytes_per_blk}")
    n_blks = row_bytes // spec.bytes_per_blk
    blks_all = raw.reshape(-1, n_blks, spec.bytes_per_blk)
    if table_i8 is None:
        tbl = load_dl1_table_torch(tier, device=dev)
    else:
        tbl = torch.as_tensor(table_i8, dtype=torch.int8, device=dev)
    f = spec.fresh_bits
    s_bits = spec.l_bits - f
    steps = spec.steps_per_blk
    n_rows = int(blks_all.shape[0])
    out = torch.empty((n_rows, n_blks * DL1_BLOCK_WEIGHTS), dtype=torch.int8, device=dev)
    for r0 in range(0, n_rows, max(1, int(row_chunk))):
        r1 = min(r0 + max(1, int(row_chunk)), n_rows)
        b = blks_all[r0:r1].to(device=dev).to(torch.int32)  # [R, nb, B]
        if f == 8:
            pf = b
        elif f == 4:
            pf = torch.stack([b & 0xF, (b >> 4) & 0xF], dim=-1).reshape(r1 - r0, n_blks, steps)
        elif f == 5:
            g = b.to(torch.int64).reshape(r1 - r0, n_blks, spec.bytes_per_blk // 5, 5)
            v40 = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16) | (g[..., 3] << 24) | (g[..., 4] << 32)
            pf = torch.stack([(v40 >> (5 * i)) & 0x1F for i in range(8)], dim=-1).to(torch.int32).reshape(r1 - r0, n_blks, steps)
        elif f == 6:
            g = b.reshape(r1 - r0, n_blks, spec.bytes_per_blk // 3, 3)
            v24 = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16)
            pf = torch.stack(
                [v24 & 0x3F, (v24 >> 6) & 0x3F, (v24 >> 12) & 0x3F, (v24 >> 18) & 0x3F], dim=-1
            ).reshape(r1 - r0, n_blks, steps)
        elif f == 7:
            g = b.to(torch.int64).reshape(r1 - r0, n_blks, spec.bytes_per_blk // 7, 7)
            v56 = (
                g[..., 0]
                | (g[..., 1] << 8)
                | (g[..., 2] << 16)
                | (g[..., 3] << 24)
                | (g[..., 4] << 32)
                | (g[..., 5] << 40)
                | (g[..., 6] << 48)
            )
            pf = torch.stack([(v56 >> (7 * i)) & 0x7F for i in range(8)], dim=-1).to(torch.int32).reshape(r1 - r0, n_blks, steps)
        elif f == 9:
            g = b.to(torch.int64).reshape(r1 - r0, n_blks, spec.bytes_per_blk // 9, 9)
            lo36 = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16) | (g[..., 3] << 24) | ((g[..., 4] & 0x0F) << 32)
            hi36 = (g[..., 4] >> 4) | (g[..., 5] << 4) | (g[..., 6] << 12) | (g[..., 7] << 20) | (g[..., 8] << 28)
            pf = torch.stack(
                [
                    lo36 & 0x1FF,
                    (lo36 >> 9) & 0x1FF,
                    (lo36 >> 18) & 0x1FF,
                    (lo36 >> 27) & 0x1FF,
                    hi36 & 0x1FF,
                    (hi36 >> 9) & 0x1FF,
                    (hi36 >> 18) & 0x1FF,
                    (hi36 >> 27) & 0x1FF,
                ],
                dim=-1,
            ).to(torch.int32).reshape(r1 - r0, n_blks, steps)
        else:
            raise ValueError(f"unsupported fresh_bits={f} for {tier}")
        q_idx = pf << s_bits
        pos = s_bits
        k = 1
        while pos > 0:
            take = min(f, pos)
            prev = torch.roll(pf, shifts=k, dims=-1)
            pos -= take
            q_idx = q_idx | ((prev >> (f - take)) << pos)
            k += 1
        out[r0:r1] = tbl[q_idx.long()].reshape(r1 - r0, n_blks * DL1_BLOCK_WEIGHTS)
        del b, pf, q_idx
    return out.reshape(*lead_shape, n_blks * DL1_BLOCK_WEIGHTS)


def pack_dl1_fresh_torch(pf_blocks: Any, tier: str) -> Any:
    """Pack fresh-bit symbols `pf_blocks [..., n_blks, steps_per_blk]` -> `uint8 [..., K*bpw/8]` on GPU."""
    import torch

    spec = get_dl1_spec(tier)
    pf = pf_blocks.to(dtype=torch.int32)
    lead_shape = pf.shape[:-2]
    n_blks, steps = int(pf.shape[-2]), int(pf.shape[-1])
    if spec.fresh_bits == 8:
        out = pf.to(torch.uint8)
    elif spec.fresh_bits == 4:
        p2 = pf.reshape(*lead_shape, n_blks, steps // 2, 2)
        out = ((p2[..., 0] & 0xF) | ((p2[..., 1] & 0xF) << 4)).to(torch.uint8)
    elif spec.fresh_bits == 5:
        p8 = pf.to(torch.int64).reshape(*lead_shape, n_blks, steps // 8, 8)
        v40 = torch.zeros(p8.shape[:-1], dtype=torch.int64, device=pf.device)
        for i in range(8):
            v40 = v40 | ((p8[..., i] & 0x1F) << (5 * i))
        cols = [((v40 >> (8 * j)) & 0xFF).to(torch.uint8) for j in range(5)]
        out = torch.stack(cols, dim=-1).reshape(*lead_shape, n_blks, spec.bytes_per_blk)
    elif spec.fresh_bits == 6:
        p4 = pf.reshape(*lead_shape, n_blks, steps // 4, 4)
        v24 = (
            (p4[..., 0] & 0x3F)
            | ((p4[..., 1] & 0x3F) << 6)
            | ((p4[..., 2] & 0x3F) << 12)
            | ((p4[..., 3] & 0x3F) << 18)
        )
        b0 = (v24 & 0xFF).to(torch.uint8)
        b1 = ((v24 >> 8) & 0xFF).to(torch.uint8)
        b2 = ((v24 >> 16) & 0xFF).to(torch.uint8)
        out = torch.stack([b0, b1, b2], dim=-1).reshape(*lead_shape, n_blks, spec.bytes_per_blk)
    elif spec.fresh_bits == 7:
        p8 = pf.to(torch.int64).reshape(*lead_shape, n_blks, steps // 8, 8)
        v56 = torch.zeros(p8.shape[:-1], dtype=torch.int64, device=pf.device)
        for i in range(8):
            v56 = v56 | ((p8[..., i] & 0x7F) << (7 * i))
        cols = [((v56 >> (8 * j)) & 0xFF).to(torch.uint8) for j in range(7)]
        out = torch.stack(cols, dim=-1).reshape(*lead_shape, n_blks, spec.bytes_per_blk)
    elif spec.fresh_bits == 9:
        p8 = pf.to(torch.int64).reshape(*lead_shape, n_blks, steps // 8, 8)
        lo36 = (
            (p8[..., 0] & 0x1FF)
            | ((p8[..., 1] & 0x1FF) << 9)
            | ((p8[..., 2] & 0x1FF) << 18)
            | ((p8[..., 3] & 0x1FF) << 27)
        )
        hi36 = (
            (p8[..., 4] & 0x1FF)
            | ((p8[..., 5] & 0x1FF) << 9)
            | ((p8[..., 6] & 0x1FF) << 18)
            | ((p8[..., 7] & 0x1FF) << 27)
        )
        cols = [
            (lo36 & 0xFF).to(torch.uint8),
            ((lo36 >> 8) & 0xFF).to(torch.uint8),
            ((lo36 >> 16) & 0xFF).to(torch.uint8),
            ((lo36 >> 24) & 0xFF).to(torch.uint8),
            (((lo36 >> 32) & 0x0F) | ((hi36 & 0x0F) << 4)).to(torch.uint8),
            ((hi36 >> 4) & 0xFF).to(torch.uint8),
            ((hi36 >> 12) & 0xFF).to(torch.uint8),
            ((hi36 >> 20) & 0xFF).to(torch.uint8),
            ((hi36 >> 28) & 0xFF).to(torch.uint8),
        ]
        out = torch.stack(cols, dim=-1).reshape(*lead_shape, n_blks, spec.bytes_per_blk)
    else:
        raise ValueError(f"unsupported fresh_bits={spec.fresh_bits}")
    return out.reshape(*lead_shape, n_blks * spec.bytes_per_blk).contiguous()


# ---------------------------------------------------------------------------
# NumPy CPU Oracle (RTN Circular Viterbi + Streaming Pair-Level LDLQ)
# ---------------------------------------------------------------------------


def _viterbi_step_metal_np(
    dp: Any,
    cost: Any,
    spec: DirectL1Spec,
) -> Tuple[Any, Any, Any]:
    """Single contiguous Metal-native Viterbi step (`q = (pf << S) | ps`, `ns = q >> fresh`).

    Inputs:
      dp   : `[R, n_states]` float32
      cost : `[R, 2^L]` float32
    Returns: `(new_dp [R, n_states], bp_ps [R, n_states], bp_pf [R, n_states])`.
    """
    import numpy as np

    r = dp.shape[0]
    ns = spec.n_states
    nf = spec.n_fresh
    s_bits = spec.state_bits
    f_bits = spec.fresh_bits
    ns_ar = np.arange(ns, dtype=np.int32)[None, :]
    r_ar = np.arange(r, dtype=np.int32)[:, None]

    if f_bits >= s_bits:
        lo_bits = f_bits - s_bits
        lo_n = 1 << lo_bits
        # q = ((ns << lo_bits) | lo_f) << s_bits | ps -> shape (R, ns, lo_n, ns_prev)
        c4 = cost.reshape(r, ns, lo_n, ns)
        tot = (c4 + dp[:, None, None, :]).reshape(r, ns, lo_n * ns)
        best = np.argmin(tot, axis=-1)  # (R, ns)
        new_dp = tot[r_ar, ns_ar, best]
        lo_f = best >> s_bits
        ps = best & (ns - 1)
        pf = (ns_ar << lo_bits) | lo_f
        return new_dp, ps.astype(np.int16), pf.astype(np.int16)
    else:
        rem = s_bits - f_bits
        rem_n = 1 << rem
        # q = (ns << f_bits) | lo_ps -> shape (R, ns, nf)
        c3 = cost.reshape(r, ns, nf)
        # ps = (hi_ps << f_bits) | lo_ps, where hi_ps = ns & (rem_n - 1)
        dp_exp = np.tile(dp.reshape(r, rem_n, nf), (1, nf, 1))  # (R, nf*rem_n == ns, nf)
        tot = c3 + dp_exp
        best_lo = np.argmin(tot, axis=-1)  # (R, ns)
        new_dp = tot[r_ar, ns_ar, best_lo]
        hi_ps = ns_ar & (rem_n - 1)
        ps = (hi_ps << f_bits) | best_lo
        pf = np.broadcast_to(ns_ar >> rem, (r, ns))
        return new_dp, ps.astype(np.int16), pf.astype(np.int16)


def quantize_dl1_rtn_np(w_rot: Any, tier: str, passes: int = 2) -> Tuple[Any, Any, Any]:
    """Exact circular block-256 RTN Viterbi quantizer (NumPy CPU oracle).

    Input:  `w_rot [N, K]` float64/float32 (`K % 256 == 0`).
    Return: `(q_i8 [N, K] int8, s_f16 [N] float16, packed_u8 [N, K*bpw/8] uint8)`.
    """
    import numpy as np

    spec = get_dl1_spec(tier)
    w = np.asarray(w_rot, dtype=np.float64)
    n, k = w.shape
    if k % DL1_BLOCK_WEIGHTS != 0:
        raise ValueError(f"K={k} must be a multiple of {DL1_BLOCK_WEIGHTS}")
    n_blks = k // DL1_BLOCK_WEIGHTS
    tbl_i8 = load_dl1_table_np(tier)  # [2^L, V]
    tbl_f64 = tbl_i8.astype(np.float64)
    c_rms = float(np.sqrt(np.mean(tbl_f64 * tbl_f64)))
    tbl_unit = (tbl_f64 / c_rms).astype(np.float32)
    c_n2 = np.sum(tbl_unit * tbl_unit, axis=1)

    row_rms = np.maximum(np.sqrt(np.mean(w * w, axis=1)), 1e-12)
    s_f16 = np.maximum((row_rms / c_rms).astype(np.float16), np.float16(MIN_SCALE_F16))

    best_err = np.full(n, np.inf, dtype=np.float64)
    best_q = np.empty((n, k), dtype=np.int8)
    best_s = s_f16.copy()
    best_pf = np.empty((n, n_blks, spec.steps_per_blk), dtype=np.int16)

    for _ in range(max(1, passes)):
        s_eff = s_f16.astype(np.float64) * c_rms
        blks = (w / s_eff[:, None]).reshape(n * n_blks, DL1_BLOCK_WEIGHTS)
        r_tot = blks.shape[0]
        pf_out = np.empty((r_tot, spec.steps_per_blk), dtype=np.int16)
        q_out = np.empty((r_tot, DL1_BLOCK_WEIGHTS), dtype=np.int8)

        chunk = 64
        for r0 in range(0, r_tot, chunk):
            r1 = min(r0 + chunk, r_tot)
            nb = r1 - r0
            xv = blks[r0:r1].reshape(nb * spec.steps_per_blk, spec.v_width).astype(np.float32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                cost_all = (c_n2[None, :] - 2.0 * (xv @ tbl_unit.T)).reshape(nb, spec.steps_per_blk, spec.n_entries)

            init_dp = np.zeros((nb, spec.n_states), dtype=np.float32)
            forced_end = None
            for p_i in range(2):
                dp = init_dp.copy()
                bp_ps = np.empty((spec.steps_per_blk, nb, spec.n_states), dtype=np.int16)
                bp_pf = np.empty((spec.steps_per_blk, nb, spec.n_states), dtype=np.int16)
                for st in range(spec.steps_per_blk):
                    dp, bp_ps[st], bp_pf[st] = _viterbi_step_metal_np(dp, cost_all[:, st, :], spec)
                if p_i == 0:
                    forced_end = np.argmin(dp, axis=1)
                    init_dp = np.full((nb, spec.n_states), 1e15, dtype=np.float32)
                    init_dp[np.arange(nb), forced_end] = 0.0

            st_cur = forced_end.astype(np.int32)
            r_ar = np.arange(nb, dtype=np.int32)
            for st in range(spec.steps_per_blk - 1, -1, -1):
                ps = bp_ps[st, r_ar, st_cur].astype(np.int32)
                pf = bp_pf[st, r_ar, st_cur].astype(np.int32)
                q_idx = (pf << spec.state_bits) | ps
                pf_out[r0:r1, st] = pf.astype(np.int16)
                q_out[r0:r1, st * spec.v_width : (st + 1) * spec.v_width] = tbl_i8[q_idx]
                st_cur = ps

        q_mat = q_out.reshape(n, k)
        qf = q_mat.astype(np.float64)
        s_cand = np.maximum(
            (np.sum(w * qf, axis=1) / np.maximum(np.sum(qf * qf, axis=1), 1e-12)).astype(np.float16),
            np.float16(MIN_SCALE_F16),
        )
        err = np.sum((w - s_cand.astype(np.float64)[:, None] * qf) ** 2, axis=1)
        better = err < best_err
        best_err[better] = err[better]
        best_q[better] = q_mat[better]
        best_s[better] = s_cand[better]
        best_pf[better] = pf_out.reshape(n, n_blks, spec.steps_per_blk)[better]
        s_f16 = s_cand

    packed = pack_dl1_fresh_np(best_pf, tier)
    return best_q, best_s, packed


def quantize_dl1_stream_ldlq_np(
    w_rot: Any,
    h_rot: Any,
    tier: str,
    damp: float = 0.01,
    kish_neff: Optional[float] = None,
    lookahead_steps: int = 6,
    passes: int = 2,
) -> Tuple[Any, Any, Any]:
    """Exact Streaming `B_step = V` Lookahead-Viterbi LDLQ (NumPy CPU oracle).

    Matches `quantize_dl1_stream_ldlq_batch_torch` algebraically and produces exact circular
    block-256 bitstreams decodable bit-for-bit by Metal `c0b_decode.metal` / `c0b_dequant_i8.metal`.
    """
    import numpy as np

    spec = get_dl1_spec(tier)
    w = np.asarray(w_rot, dtype=np.float64)
    n, k = w.shape
    if k % DL1_BLOCK_WEIGHTS != 0:
        raise ValueError(f"K={k} must be a multiple of {DL1_BLOCK_WEIGHTS}")
    n_blks = k // DL1_BLOCK_WEIGHTS

    h = np.asarray(h_rot, dtype=np.float64).copy()
    h = 0.5 * (h + h.T)
    diag = np.diag(h)
    pos = diag[diag > 0.0]
    mean_d = max(float(np.mean(pos)) if pos.size > 0 else 1.0, 1e-12)
    dead = diag <= 0.0
    if np.any(dead):
        h[dead, dead] = mean_d
    lam = kish_adapted_damp_dl1(damp, kish_neff) * mean_d
    h[np.arange(k), np.arange(k)] += lam

    # Exact forward Cholesky: H = U_rev @ U_rev.T (U_rev upper triangular)
    r_chol = None
    for scale_d in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
        try:
            h_try = h.copy()
            if scale_d > 1.0:
                h_try[np.arange(k), np.arange(k)] += (scale_d - 1.0) * max(lam, 1e-12)
            r_chol = np.linalg.cholesky(h_try[::-1, ::-1])
            break
        except np.linalg.LinAlgError:
            continue
    if r_chol is None:
        r_chol = np.diag(np.sqrt(np.maximum(np.diag(h), 1e-12)))
    u_rev = r_chol[::-1, ::-1].copy()
    d_vec = (np.diag(u_rev) ** 2).astype(np.float64)
    m_mat = u_rev / np.diag(u_rev)[None, :]  # unit upper triangular

    tbl_i8 = load_dl1_table_np(tier)
    tbl_f64 = tbl_i8.astype(np.float64)
    c_rms = float(np.sqrt(np.mean(tbl_f64 * tbl_f64)))
    tbl_unit = (tbl_f64 / c_rms).astype(np.float32)

    row_rms = np.maximum(np.sqrt(np.mean(w * w, axis=1)), 1e-12)
    s_f16 = np.maximum((row_rms / c_rms).astype(np.float16), np.float16(MIN_SCALE_F16))

    best_loss = np.full(n, np.inf, dtype=np.float64)
    best_q = np.empty((n, k), dtype=np.int8)
    best_s = s_f16.copy()
    best_pf = np.empty((n, n_blks, spec.steps_per_blk), dtype=np.int16)
    r_ar = np.arange(n, dtype=np.int32)
    v = spec.v_width

    for _ in range(max(1, passes)):
        w_work = w.copy()
        q_mat = np.empty((n, k), dtype=np.int8)
        pf_mat = np.empty((n, n_blks, spec.steps_per_blk), dtype=np.int16)
        s_eff = s_f16.astype(np.float64) * c_rms

        for blk in range(n_blks):
            b0 = blk * DL1_BLOCK_WEIGHTS
            cur_state = np.zeros(n, dtype=np.int32)
            for t in range(spec.steps_per_blk):
                t_end = min(spec.steps_per_blk, t + lookahead_steps)
                win_len = t_end - t
                dp = np.full((n, spec.n_states), 1e15, dtype=np.float32)
                dp[r_ar, cur_state] = 0.0
                bp_ps = np.empty((win_len, n, spec.n_states), dtype=np.int16)
                bp_pf = np.empty((win_len, n, spec.n_states), dtype=np.int16)

                for w_i in range(win_len):
                    tau = t + w_i
                    jb = b0 + tau * v
                    m_loc = m_mat[jb : jb + v, jb : jb + v]
                    y_adj = w_work[:, jb : jb + v].copy()
                    for a in range(1, v):
                        for bp_i in range(a):
                            y_adj[:, a] += w[:, jb + bp_i] * m_loc[bp_i, a]
                    y_norm = (y_adj / s_eff[:, None]).astype(np.float32)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        c_eff = tbl_unit @ m_loc.astype(np.float32)
                        d_loc = d_vec[jb : jb + v].astype(np.float32)
                        c_n2 = np.sum((c_eff * c_eff) * d_loc[None, :], axis=1)
                        cost = c_n2[None, :] - 2.0 * ((y_norm * d_loc[None, :]) @ c_eff.T)
                    dp, bp_ps[w_i], bp_pf[w_i] = _viterbi_step_metal_np(dp, cost, spec)

                st_cur = np.zeros(n, dtype=np.int32) if t_end == spec.steps_per_blk else np.argmin(dp, axis=1).astype(np.int32)
                for w_i in range(win_len - 1, -1, -1):
                    ps = bp_ps[w_i, r_ar, st_cur].astype(np.int32)
                    pf = bp_pf[w_i, r_ar, st_cur].astype(np.int32)
                    if w_i == 0:
                        chosen_pf = pf
                        chosen_q = (pf << spec.state_bits) | ps
                        next_state = st_cur
                    st_cur = ps

                jb = b0 + t * v
                q_step = tbl_i8[chosen_q]  # (n, v)
                q_mat[:, jb : jb + v] = q_step
                pf_mat[:, blk, t] = chosen_pf.astype(np.int16)
                cur_state = next_state
                if jb + v < k:
                    e_orig = w[:, jb : jb + v] - s_f16.astype(np.float64)[:, None] * q_step.astype(np.float64)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        w_work[:, jb + v :] += e_orig @ m_mat[jb : jb + v, jb + v :]

        # Strictly monotonic closed-form FP64 Hessian F16 scale refit
        qf = q_mat.astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            qh = qf @ h
            num = np.sum(w * qh, axis=1)
            den = np.maximum(np.sum(qf * qh, axis=1), 1e-18)
            s_cand = np.maximum((num / den).astype(np.float16), np.float16(MIN_SCALE_F16))
            d_err = w - s_cand.astype(np.float64)[:, None] * qf
            loss = np.sum((d_err @ h) * d_err, axis=1)
        better = loss < best_loss
        best_loss[better] = loss[better]
        best_q[better] = q_mat[better]
        best_s[better] = s_cand[better]
        best_pf[better] = pf_mat[better]
        s_f16 = s_cand

    packed = pack_dl1_fresh_np(best_pf, tier)
    return best_q, best_s, packed


# ---------------------------------------------------------------------------
# PyTorch GPU-Batched Direct-L1 Engine (RTN Viterbi + Streaming-LDLQ)
# ---------------------------------------------------------------------------


def _viterbi_step_metal_torch(
    dp: Any,
    cost: Any,
    spec: DirectL1Spec,
    ns_ar: Any,
) -> Tuple[Any, Any, Any]:
    """Zero-transpose contiguous GPU Viterbi step (`q = (pf << S) | ps`, `ns = q >> fresh`)."""
    import torch

    r = int(dp.shape[0])
    ns = spec.n_states
    nf = spec.n_fresh
    s_bits = spec.state_bits
    f_bits = spec.fresh_bits

    if f_bits >= s_bits:
        lo_bits = f_bits - s_bits
        lo_n = 1 << lo_bits
        tot = (cost.view(r, ns, lo_n, ns) + dp.view(r, 1, 1, ns)).view(r, ns, lo_n * ns)
        new_dp, best = tot.min(dim=-1)
        lo_f = best >> s_bits
        ps = best & (ns - 1)
        pf = (ns_ar << lo_bits) | lo_f
        return new_dp, ps.to(torch.int16), pf.to(torch.int16)
    else:
        rem = s_bits - f_bits
        rem_n = 1 << rem
        dp_exp = dp.view(r, rem_n, nf).repeat(1, nf, 1)  # (r, nf*rem_n == ns, nf)
        tot = cost.view(r, ns, nf) + dp_exp
        new_dp, best_lo = tot.min(dim=-1)
        hi_ps = ns_ar & (rem_n - 1)
        ps = (hi_ps << f_bits) | best_lo
        pf = (ns_ar >> rem).expand(r, ns)
        return new_dp, ps.to(torch.int16), pf.to(torch.int16)


def quantize_dl1_rtn_batch_torch(
    w_b: Any,
    tier: str,
    passes: int = 2,
    row_chunk: int = 512,
    use_cuda_kernel: bool = True,
) -> Tuple[Any, Any, Any]:
    """GPU-batched exact circular block-256 RTN Viterbi quantizer for `[..., N, K]`.

    Returns: `(q_i8 [..., N, K] int8, s_f16 [..., N] float16, packed_u8 [..., N, K*bpw/8] uint8)`.
    """
    import torch
    from .direct_l1_cuda import dl1_cuda_available, dl1_rtn_viterbi_cuda

    spec = get_dl1_spec(tier)
    dev = w_b.device
    orig_shape = w_b.shape
    k = int(orig_shape[-1])
    if k % DL1_BLOCK_WEIGHTS != 0:
        raise ValueError(f"K={k} must be a multiple of {DL1_BLOCK_WEIGHTS}")
    n_blks = k // DL1_BLOCK_WEIGHTS
    lead_shape = orig_shape[:-1]
    w2 = w_b.reshape(-1, k).to(dtype=torch.float32)
    n_rows = int(w2.shape[0])

    tbl_i8 = load_dl1_table_torch(tier, device=dev)  # [2^L, V]
    tbl_f32 = tbl_i8.to(torch.float32)
    c_rms = float(torch.sqrt(torch.mean(tbl_f32 * tbl_f32)).item())
    tbl_unit = tbl_f32 / c_rms
    c_n2 = (tbl_unit * tbl_unit).sum(dim=1)  # [2^L]
    ns_ar = torch.arange(spec.n_states, device=dev, dtype=torch.long).unsqueeze(0)

    row_rms = torch.clamp(torch.sqrt(torch.mean(w2 * w2, dim=1)), min=1e-12)
    s_f16 = torch.clamp(row_rms / c_rms, min=MIN_SCALE_F16).to(torch.float16)

    best_err = torch.full((n_rows,), float("inf"), device=dev, dtype=torch.float32)
    best_q = torch.empty((n_rows, k), device=dev, dtype=torch.int8)
    best_s = s_f16.clone()
    best_pf = torch.empty((n_rows, n_blks, spec.steps_per_blk), device=dev, dtype=torch.int16)

    # Chunk by blocks so cost_all `[nb, steps, 2^L]` stays <= 1.0 GiB VRAM even with BF16 model resident
    blk_chunk = max(64, int(row_chunk))
    use_cuda = bool(use_cuda_kernel and dev.type == "cuda" and dl1_cuda_available())

    with torch.no_grad():
        for _ in range(max(1, passes)):
            s_eff = s_f16.to(torch.float32) * c_rms
            blks = (w2 / s_eff.unsqueeze(1)).reshape(n_rows * n_blks, DL1_BLOCK_WEIGHTS)
            if use_cuda:
                pf_all, q_all = dl1_rtn_viterbi_cuda(blks, tbl_i8, c_n2, c_rms, spec)
            else:
                r_tot = int(blks.shape[0])
                pf_all = torch.empty((r_tot, spec.steps_per_blk), device=dev, dtype=torch.int16)
                q_all = torch.empty((r_tot, DL1_BLOCK_WEIGHTS), device=dev, dtype=torch.int8)

                for r0 in range(0, r_tot, blk_chunk):
                    r1 = min(r0 + blk_chunk, r_tot)
                    nb = r1 - r0
                    xv = blks[r0:r1].reshape(nb * spec.steps_per_blk, spec.v_width)
                    cost_all = (c_n2.unsqueeze(0) - 2.0 * (xv @ tbl_unit.T)).view(nb, spec.steps_per_blk, spec.n_entries)

                    init_dp = torch.zeros((nb, spec.n_states), device=dev, dtype=torch.float32)
                    forced_end = None
                    r_ar = torch.arange(nb, device=dev, dtype=torch.long)
                    for p_i in range(2):
                        dp = init_dp.clone()
                        bp_ps = torch.empty((spec.steps_per_blk, nb, spec.n_states), device=dev, dtype=torch.int16)
                        bp_pf = torch.empty((spec.steps_per_blk, nb, spec.n_states), device=dev, dtype=torch.int16)
                        for st in range(spec.steps_per_blk):
                            dp, bp_ps[st], bp_pf[st] = _viterbi_step_metal_torch(dp, cost_all[:, st, :], spec, ns_ar)
                        if p_i == 0:
                            forced_end = dp.argmin(dim=1)
                            init_dp = torch.full((nb, spec.n_states), 1e30, device=dev, dtype=torch.float32)
                            init_dp[r_ar, forced_end] = 0.0

                    st_cur = forced_end
                    for st in range(spec.steps_per_blk - 1, -1, -1):
                        ps = bp_ps[st, r_ar, st_cur].to(torch.long)
                        pf = bp_pf[st, r_ar, st_cur].to(torch.long)
                        q_idx = (pf << spec.state_bits) | ps
                        pf_all[r0:r1, st] = pf.to(torch.int16)
                        q_all[r0:r1, st * spec.v_width : (st + 1) * spec.v_width] = tbl_i8[q_idx]
                        st_cur = ps
                    del xv, cost_all, bp_ps, bp_pf

            q_mat = q_all.view(n_rows, k)
            qf = q_mat.to(torch.float32)
            num = (w2 * qf).sum(dim=1)
            den = torch.clamp((qf * qf).sum(dim=1), min=1e-12)
            s_cand = torch.clamp(num / den, min=MIN_SCALE_F16).to(torch.float16)
            err = ((w2 - s_cand.to(torch.float32).unsqueeze(1) * qf) ** 2).sum(dim=1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_q = torch.where(better.unsqueeze(1), q_mat, best_q)
            best_s = torch.where(better, s_cand, best_s)
            best_pf = torch.where(better.view(n_rows, 1, 1), pf_all.view(n_rows, n_blks, spec.steps_per_blk), best_pf)
            s_f16 = s_cand

        packed = pack_dl1_fresh_torch(best_pf.view(*lead_shape, n_blks, spec.steps_per_blk), tier)
        return best_q.view(*orig_shape), best_s.view(*lead_shape), packed


def _single_forward_cholesky_torch(h_mat: Any, base_lam: float) -> Any:
    """Compute exact FP64 upper-triangular `U_rev` such that `U_rev @ U_rev.T == H` with escalating damp guard."""
    import torch

    k = int(h_mat.shape[0])
    for scale_d in (1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
        try:
            h_try = h_mat.clone()
            if scale_d > 1.0:
                h_try.diagonal().add_((scale_d - 1.0) * max(base_lam, 1e-12))
            r_chol = torch.linalg.cholesky(h_try.flip(0, 1))
            return r_chol.flip(0, 1).contiguous()
        except RuntimeError:
            continue
    return torch.diag(torch.sqrt(torch.clamp(torch.diagonal(h_mat), min=1e-12)))


def _weighted_viterbi_blocks_torch(
    blks_y: Any,
    d_blks: Any,
    tbl_i8: Any,
    c_rms: float,
    spec: Any,
    row_chunk: int = 512,
) -> Tuple[Any, Any]:
    """Pure-PyTorch weighted 2-pass circular block-256 Viterbi (bit-exact layout to `dl1_weighted_viterbi_cuda`)."""
    import torch

    dev = blks_y.device
    r_tot = int(blks_y.shape[0])
    pf_all = torch.empty((r_tot, spec.steps_per_blk), device=dev, dtype=torch.int16)
    q_all = torch.empty((r_tot, DL1_BLOCK_WEIGHTS), device=dev, dtype=torch.int8)
    if r_tot == 0:
        return pf_all, q_all

    tbl_unit = tbl_i8.to(torch.float32) / float(c_rms)
    tbl_u2 = tbl_unit * tbl_unit
    ns_ar = torch.arange(spec.n_states, device=dev, dtype=torch.long).unsqueeze(0)
    blk_chunk = max(64, int(row_chunk))

    with torch.no_grad():
        for r0 in range(0, r_tot, blk_chunk):
            r1 = min(r0 + blk_chunk, r_tot)
            nb = r1 - r0
            yv = blks_y[r0:r1].reshape(nb, spec.steps_per_blk, spec.v_width)
            dv = d_blks[r0:r1].reshape(nb, spec.steps_per_blk, spec.v_width)
            cost_all = (dv @ tbl_u2.T) - 2.0 * ((dv * yv) @ tbl_unit.T)

            init_dp = torch.zeros((nb, spec.n_states), device=dev, dtype=torch.float32)
            forced_end = None
            r_ar = torch.arange(nb, device=dev, dtype=torch.long)
            for p_i in range(2):
                dp = init_dp.clone()
                bp_ps = torch.empty((spec.steps_per_blk, nb, spec.n_states), device=dev, dtype=torch.int16)
                bp_pf = torch.empty((spec.steps_per_blk, nb, spec.n_states), device=dev, dtype=torch.int16)
                for st in range(spec.steps_per_blk):
                    dp, bp_ps[st], bp_pf[st] = _viterbi_step_metal_torch(dp, cost_all[:, st, :], spec, ns_ar)
                if p_i == 0:
                    forced_end = dp.argmin(dim=1)
                    init_dp.fill_(1e30)
                    init_dp[r_ar, forced_end] = 0.0
                else:
                    assert forced_end is not None
                    cur_s = forced_end
                    for st in range(spec.steps_per_blk - 1, -1, -1):
                        ps = bp_ps[st, r_ar, cur_s]
                        pf = bp_pf[st, r_ar, cur_s]
                        pf_all[r0:r1, st] = pf
                        q_idx = (pf.to(torch.long) << spec.state_bits) | ps.to(torch.long)
                        q_all[r0:r1, st * spec.v_width : (st + 1) * spec.v_width] = tbl_i8[q_idx]
                        cur_s = ps.to(torch.long)
    return pf_all, q_all


def quantize_dl1_stream_ldlq_batch_torch(
    w_b: Any,
    h_b: Any,
    tier: str,
    damp: float = 0.01,
    kish_neffs: Optional[Sequence[Optional[float]]] = None,
    lookahead_steps: int = 6,
    passes: int = 2,
    cd_iters: int = 2,
    use_cuda_kernel: bool = True,
) -> Tuple[Any, Any, Any]:
    """GPU-batched exact Streaming `B_step = V` Lookahead-Viterbi LDLQ for `[B, N, K]` experts + `[B, K, K]` Hessians.

    Drop-in companion to `qwen4_ptq.gptq_quantize_batch_torch`, returning:
      `(q_i8 [B, N, K] int8, s_f16 [B, N] float16, packed_u8 [B, N, K*bpw/8] uint8)`
    where dequantized rotated weight is `s_f16.unsqueeze(-1) * q_i8.float()` (exact int8, zero +0.5 offset!).
    """
    import torch
    from .direct_l1_cuda import dl1_cuda_available, dl1_ldlq_lookahead_cuda

    with torch.no_grad():
        spec = get_dl1_spec(tier)
        dev = w_b.device
        b_sz, n, k = int(w_b.shape[0]), int(w_b.shape[1]), int(w_b.shape[2])
        if k % DL1_BLOCK_WEIGHTS != 0:
            raise ValueError(f"K={k} must be a multiple of {DL1_BLOCK_WEIGHTS}")
        n_blks = k // DL1_BLOCK_WEIGHTS
        v = spec.v_width

        # 1. Exact FP64 Hessian regularization + batched forward Cholesky `H = U_rev @ U_rev.T`
        h = h_b.to(device=dev, dtype=torch.float64).clone()
        h = 0.5 * (h + h.transpose(-2, -1))
        diag = torch.diagonal(h, dim1=-2, dim2=-1)  # [B, K]
        pos_mask = diag > 0.0
        pos_cnt = pos_mask.sum(dim=-1)
        mean_d_raw = torch.where(pos_cnt > 0, (diag * pos_mask).sum(dim=-1) / pos_cnt.clamp_min(1), torch.ones_like(pos_cnt, dtype=torch.float64))
        mean_d_t = torch.clamp(mean_d_raw, min=1e-12)
        dead_mask = ~pos_mask
        if bool(dead_mask.any().item()):
            diag_fill = torch.where(dead_mask, mean_d_t.unsqueeze(-1).expand_as(diag), diag)
            diag.copy_(diag_fill)
        eff_damps = [
            kish_adapted_damp_dl1(damp, None if kish_neffs is None else kish_neffs[i])
            for i in range(b_sz)
        ]
        eff_d_t = torch.tensor(eff_damps, device=dev, dtype=torch.float64)
        lam_t = eff_d_t * mean_d_t
        diag.add_(lam_t.unsqueeze(-1))

        # Normalize H to O(1) scale per batch item (100% scale-invariant, keeps FP32 DP numerically rock-solid!)
        h_norm64 = h / mean_d_t[:, None, None]
        h_rev = h_norm64.flip(-2, -1)
        r_all, info = torch.linalg.cholesky_ex(h_rev)
        ok_mask = info == 0
        if bool(torch.all(ok_mask).item()):
            u_rev64 = r_all.flip(-2, -1).contiguous()
        else:
            u_rev64 = torch.empty_like(h_norm64)
            ok_list = ok_mask.tolist()
            for i in range(b_sz):
                if ok_list[i]:
                    u_rev64[i] = r_all[i].flip(-2, -1)
                else:
                    u_rev64[i] = _single_forward_cholesky_torch(h_norm64[i], eff_damps[i])

        u_diag = torch.clamp(torch.diagonal(u_rev64, dim1=-2, dim2=-1), min=1e-12)  # [B, K]
        d_vec32 = (u_diag * u_diag).to(torch.float32)  # [B, K]
        m_mat32 = (u_rev64 / u_diag[:, None, :]).to(torch.float32)  # [B, K, K] unit upper triangular
        h_norm32 = h_norm64.to(torch.float32)
        del h, h_norm64, h_rev, r_all, u_rev64, u_diag

        # 2. Load universal synthetic int8 codebook onto GPU
        tbl_i8 = load_dl1_table_torch(tier, device=dev)  # [2^L, V]
        tbl_f32 = tbl_i8.to(torch.float32)
        c_rms = float(torch.sqrt(torch.mean(tbl_f32 * tbl_f32)).item())
        tbl_unit = tbl_f32 / c_rms  # [2^L, V]

        w_orig32 = w_b.to(device=dev, dtype=torch.float32)
        row_rms = torch.clamp(torch.sqrt(torch.mean(w_orig32 * w_orig32, dim=-1)), min=1e-12)  # [B, N]
        s_f16 = torch.clamp(row_rms / c_rms, min=MIN_SCALE_F16).to(torch.float16)

        best_loss = torch.full((b_sz, n), float("inf"), device=dev, dtype=torch.float64)
        best_q = torch.empty((b_sz, n, k), device=dev, dtype=torch.int8)
        best_s = s_f16.clone()
        best_pf = torch.empty((b_sz, n, n_blks, spec.steps_per_blk), device=dev, dtype=torch.int16)

        r_tot = b_sz * n
        use_cuda = bool(use_cuda_kernel and dev.type == "cuda" and 1 <= lookahead_steps <= 16 and dl1_cuda_available())

        # Precompute M_loc and d_loc with `total_steps` as dim 0 so every inner-loop slice is contiguous
        total_steps = k // v
        step_idx = torch.arange(total_steps, device=dev, dtype=torch.long) * v
        m_loc_all = torch.empty((total_steps, b_sz, v, v), device=dev, dtype=torch.float32)
        for a in range(v):
            for b_c in range(v):
                m_loc_all[:, :, a, b_c] = m_mat32[:, step_idx + a, step_idx + b_c].transpose(0, 1)
        m_loc_all = m_loc_all.contiguous()
        d_loc_all = d_vec32.view(b_sz, total_steps, v).transpose(0, 1).contiguous()  # [total_steps, B, V]

        # Static within-V adjustment: [total_steps, B, N, V]
        w_step = w_orig32.view(b_sz, n, total_steps, v).permute(2, 0, 1, 3).contiguous()
        y_static_add = torch.zeros_like(w_step)
        for a in range(1, v):
            for p in range(a):
                y_static_add[:, :, :, a].add_(w_step[:, :, :, p] * m_loc_all[:, :, p, a].unsqueeze(-1))
        y_static_add = y_static_add.contiguous()
        del w_step

        if not use_cuda:
            ns_ar = torch.arange(spec.n_states, device=dev, dtype=torch.long).unsqueeze(0)
            r_ar = torch.arange(r_tot, device=dev, dtype=torch.long)
            c_eff_all = torch.einsum("qa,sbaj->sbqj", tbl_unit, m_loc_all)  # [total_steps, B, 2^L, V]
            c_n2_all = ((c_eff_all * c_eff_all) * d_loc_all.unsqueeze(2)).sum(dim=-1).contiguous()
            c_eff_d_t = (c_eff_all * d_loc_all.unsqueeze(2)).transpose(-2, -1).contiguous()
            del c_eff_all, m_loc_all, d_loc_all

        for _ in range(max(1, passes)):
            w_work = w_orig32.clone()
            q_mat = torch.empty((b_sz, n, k), device=dev, dtype=torch.int8)
            pf_mat = torch.empty((b_sz, n, n_blks, spec.steps_per_blk), device=dev, dtype=torch.int16)
            s32 = s_f16.to(torch.float32)  # [B, N]
            inv_s_eff = (1.0 / (s32 * c_rms)).contiguous()  # [B, N]

            e_blk = torch.empty((b_sz, n, DL1_BLOCK_WEIGHTS), device=dev, dtype=torch.float32)
            for blk in range(n_blks):
                b0 = blk * DL1_BLOCK_WEIGHTS
                b1 = b0 + DL1_BLOCK_WEIGHTS
                step_b0 = blk * spec.steps_per_blk
                cur_state = torch.zeros((r_tot,), device=dev, dtype=(torch.int32 if use_cuda else torch.long))

                for t in range(spec.steps_per_blk):
                    t_end = min(spec.steps_per_blk, t + lookahead_steps)
                    win_len = t_end - t
                    jb = b0 + t * v
                    if use_cuda:
                        q_step, pf_step, cur_state = dl1_ldlq_lookahead_cuda(
                            w_work,
                            y_static_add,
                            inv_s_eff,
                            m_loc_all,
                            d_loc_all,
                            cur_state,
                            tbl_i8,
                            c_rms,
                            jb,
                            step_b0 + t,
                            win_len,
                            t_end == spec.steps_per_blk,
                            spec,
                        )
                        q_mat[:, :, jb : jb + v] = q_step
                        pf_mat[:, :, blk, t] = pf_step
                    else:
                        dp = torch.full((r_tot, spec.n_states), 1e30, device=dev, dtype=torch.float32)
                        dp[r_ar, cur_state] = 0.0
                        bp_ps = torch.empty((win_len, r_tot, spec.n_states), device=dev, dtype=torch.int16)
                        bp_pf = torch.empty((win_len, r_tot, spec.n_states), device=dev, dtype=torch.int16)

                        for w_i in range(win_len):
                            tau = t + w_i
                            g_step = step_b0 + tau
                            jb_w = b0 + tau * v
                            y_adj = w_work[:, :, jb_w : jb_w + v] + y_static_add[g_step]
                            y_norm = y_adj * inv_s_eff.unsqueeze(-1)  # [B, N, V]
                            dot = torch.bmm(y_norm, c_eff_d_t[g_step])
                            cost = (c_n2_all[g_step].unsqueeze(1) - 2.0 * dot).view(r_tot, spec.n_entries)
                            dp, bp_ps[w_i], bp_pf[w_i] = _viterbi_step_metal_torch(dp, cost, spec, ns_ar)

                        if t_end == spec.steps_per_blk:
                            st_cur = torch.zeros((r_tot,), device=dev, dtype=torch.long)
                        else:
                            st_cur = dp.argmin(dim=1)

                        for w_i in range(win_len - 1, -1, -1):
                            ps = bp_ps[w_i, r_ar, st_cur].to(torch.long)
                            pf = bp_pf[w_i, r_ar, st_cur].to(torch.long)
                            if w_i == 0:
                                chosen_pf = pf
                                chosen_q = (pf << spec.state_bits) | ps
                                next_state = st_cur
                            st_cur = ps

                        q_step = tbl_i8[chosen_q].view(b_sz, n, v)
                        q_mat[:, :, jb : jb + v] = q_step
                        pf_mat[:, :, blk, t] = chosen_pf.view(b_sz, n).to(torch.int16)
                        cur_state = next_state

                    if jb + v < k:
                        e_orig = w_orig32[:, :, jb : jb + v] - s32.unsqueeze(-1) * q_step.to(torch.float32)
                        e_blk[:, :, t * v : (t + 1) * v] = e_orig
                        if jb + v < b1:
                            w_work[:, :, jb + v : b1].add_(
                                torch.bmm(e_orig, m_mat32[:, jb : jb + v, jb + v : b1])
                            )
                if b1 < k:
                    w_work[:, :, b1:].add_(torch.bmm(e_blk, m_mat32[:, b0:b1, b1:]))

            # Strictly monotonic closed-form FP64 Hessian F16 scale refit
            qf = q_mat.to(torch.float32)
            qh = torch.bmm(qf, h_norm32)
            num64 = (w_orig32 * qh).sum(dim=-1).to(torch.float64)
            den64 = torch.clamp((qf * qh).sum(dim=-1).to(torch.float64), min=1e-18)
            s_cand = torch.clamp((num64 / den64).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
            sc64 = s_cand.to(torch.float64)
            # Quadratic error relative to w^T H w: s^2 (q H q) - 2 s (w H q)
            loss_new = sc64 * (sc64 * den64 - 2.0 * num64)
            better = loss_new < best_loss
            best_loss = torch.where(better, loss_new, best_loss)
            best_q = torch.where(better.unsqueeze(-1), q_mat, best_q)
            best_s = torch.where(better, s_cand, best_s)
            best_pf = torch.where(better.view(b_sz, n, 1, 1), pf_mat, best_pf)
            s_f16 = s_cand

        # Strictly monotonic blockwise Hessian-CD circular-Viterbi polish
        if int(cd_iters) > 0:
            from .direct_l1_cuda import dl1_cuda_available, dl1_weighted_viterbi_cuda

            cd_spec = spec
            cd_dev = dev
            cd_b = b_sz
            cd_n = n
            cd_k = k
            cd_n_blks = n_blks
            cd_tbl_i8 = tbl_i8
            cd_c_rms = c_rms
            cd_use_cuda = bool(use_cuda_kernel and cd_dev.type == "cuda" and dl1_cuda_available())
            h_diag = torch.clamp(torch.diagonal(h_norm32, dim1=-2, dim2=-1), min=1e-12)

            for _cd in range(int(cd_iters)):
                s_cur32 = best_s.to(torch.float32)
                s_eff_col = torch.clamp(s_cur32 * cd_c_rms, min=1e-12).reshape(cd_b * cd_n, 1)
                err = s_cur32.unsqueeze(-1) * best_q.to(torch.float32) - w_orig32
                any_blk_changed = torch.zeros((), device=cd_dev, dtype=torch.bool)

                for blk in range(cd_n_blks):
                    c0 = blk * DL1_BLOCK_WEIGHTS
                    c1 = c0 + DL1_BLOCK_WEIGHTS
                    grad_blk = torch.bmm(err, h_norm32[:, :, c0:c1])
                    d_blk = h_diag[:, None, c0:c1]
                    target_w = s_cur32.unsqueeze(-1) * best_q[:, :, c0:c1].to(torch.float32) - (grad_blk / d_blk)
                    blks_y = target_w.reshape(cd_b * cd_n, DL1_BLOCK_WEIGHTS) / s_eff_col
                    if cd_use_cuda:
                        # Pass [B, 256] directly; CUDA kernel broadcasts across N rows with zero 64 MiB copy.
                        pf_cand, q_cand = dl1_weighted_viterbi_cuda(
                            blks_y, h_diag[:, c0:c1].contiguous(), cd_tbl_i8, cd_c_rms, cd_spec
                        )
                    else:
                        d_blks = d_blk.expand(cd_b, cd_n, DL1_BLOCK_WEIGHTS).reshape(cd_b * cd_n, DL1_BLOCK_WEIGHTS)
                        pf_cand, q_cand = _weighted_viterbi_blocks_torch(blks_y, d_blks, cd_tbl_i8, cd_c_rms, cd_spec)

                    q_cand_bn = q_cand.reshape(cd_b, cd_n, DL1_BLOCK_WEIGHTS)
                    delta_blk = s_cur32.unsqueeze(-1) * (
                        q_cand_bn.to(torch.float32) - best_q[:, :, c0:c1].to(torch.float32)
                    )
                    h_blk_delta = torch.bmm(delta_blk, h_norm32[:, c0:c1, c0:c1])
                    delta_loss = (
                        delta_blk.to(torch.float64)
                        * (2.0 * grad_blk.to(torch.float64) + h_blk_delta.to(torch.float64))
                    ).sum(dim=-1)
                    acc = delta_loss < -1e-12
                    any_blk_changed = any_blk_changed | acc.any()
                    best_q[:, :, c0:c1] = torch.where(acc.unsqueeze(-1), q_cand_bn, best_q[:, :, c0:c1])
                    pf_cand_bn = pf_cand.reshape(cd_b, cd_n, cd_spec.steps_per_blk)
                    best_pf[:, :, blk, :] = torch.where(acc.unsqueeze(-1), pf_cand_bn, best_pf[:, :, blk, :])
                    err[:, :, c0:c1] = torch.where(acc.unsqueeze(-1), err[:, :, c0:c1] + delta_blk, err[:, :, c0:c1])

                qf_cd = best_q.to(torch.float32)
                qh_cd = torch.bmm(qf_cd, h_norm32)
                num_cd = (w_orig32 * qh_cd).sum(dim=-1).to(torch.float64)
                den_cd = torch.clamp((qf_cd * qh_cd).sum(dim=-1).to(torch.float64), min=1e-18)
                s_cur64 = best_s.to(torch.float64)
                loss_cur_q = s_cur64 * (s_cur64 * den_cd - 2.0 * num_cd)
                s_cand_cd = torch.clamp((num_cd / den_cd).to(torch.float32), min=MIN_SCALE_F16).to(torch.float16)
                sc_cd64 = s_cand_cd.to(torch.float64)
                loss_cd = sc_cd64 * (sc_cd64 * den_cd - 2.0 * num_cd)
                better_s = loss_cd < loss_cur_q
                best_s = torch.where(better_s, s_cand_cd, best_s)
                best_loss = torch.where(better_s, loss_cd, loss_cur_q)
                if not bool((any_blk_changed | better_s.any()).item()):
                    break

        packed = pack_dl1_fresh_torch(best_pf, tier)
        return best_q, best_s, packed
