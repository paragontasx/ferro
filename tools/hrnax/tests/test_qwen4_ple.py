"""Unit tests for streaming Qwen4 lossless PLE packer `tools/hrnax/qwen4_pack_ple.py`."""

from __future__ import annotations

import hashlib
import io
import json
import re
import struct
import sys
import tempfile
import tracemalloc
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import qwen4_pack_ple as ple_pack  # noqa: E402


class TestQwen4PackPle(unittest.TestCase):
    def test_q8_roundtrip_and_numpy_pure_python_bit_parity(self) -> None:
        """Multi-shard BF16 PLE -> lossless Q8 safetensors matches contract & both backends agree bit-for-bit."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "src_hf"
            meta = ple_pack.synthesize_tiny_bf16_ple_dir(
                src_dir, num_shards=4, rows_per_shard=96, head_dim=128
            )
            out_py = tmp_path / "ple_ngram_q8_py.safetensors"
            rep_py = ple_pack.pack_ple(
                src_dir,
                out_py,
                dtype="q8",
                scale_dtype="f16",
                chunk_rows=29,
                use_numpy=False,
                quiet=True,
            )

            # Accuracy & integrity gates
            self.assertLess(rep_py.rel_rms, 0.004, f"Q8 rel_rms too high: {rep_py.rel_rms}")
            self.assertGreater(rep_py.max_abs_err, 0.0)
            self.assertEqual(rep_py.total_rows, meta["total_rows"])
            self.assertEqual(rep_py.head_dim, 128)
            self.assertEqual(rep_py.num_source_shards, 4)
            self.assertEqual(rep_py.backend, "pure_python")
            self.assertEqual(
                rep_py.sha256,
                hashlib.sha256(out_py.read_bytes()).hexdigest(),
            )

            # Header contract matching crates/model-qwen4/src/{admit,ple,toypack}.rs
            hdr = ple_pack.read_safetensors_header(out_py)
            ple_pack.validate_contiguous_safetensors(hdr)
            self.assertEqual(hdr.data_start % 64, 0, "data_start must be 64-byte aligned")
            self.assertIn("weight", hdr.tensors)
            self.assertIn("scales", hdr.tensors)
            self.assertNotIn("biases", hdr.tensors)

            w = hdr.tensors["weight"]
            s = hdr.tensors["scales"]
            self.assertEqual(w.dtype, "I8")
            self.assertEqual(w.shape, (meta["total_rows"], 128))
            self.assertEqual(w.begin, 0)
            self.assertEqual(s.dtype, "F16")
            self.assertEqual(s.shape, (meta["total_rows"],))
            self.assertEqual(s.begin, w.end)

            # Spot-check verification passes
            ver = ple_pack.verify_ple(src_dir, out_py, samples=128)
            self.assertTrue(ver.passed, f"verify failed: {ver.errors}")
            self.assertLess(ver.rel_rms, 0.004)
            self.assertEqual(
                ver.verified_i64_buffers,
                ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"),
            )

            # If numpy is installed, verify NumPy fast path produces bit-identical output & SHA-256!
            if ple_pack._np is not None:
                out_np = tmp_path / "ple_ngram_q8_np.safetensors"
                rep_np = ple_pack.pack_ple(
                    src_dir,
                    out_np,
                    dtype="q8",
                    scale_dtype="f16",
                    chunk_rows=29,
                    use_numpy=True,
                    quiet=True,
                )
                self.assertEqual(rep_np.backend, "numpy")
                self.assertEqual(rep_np.sha256, rep_py.sha256)
                self.assertEqual(out_np.read_bytes(), out_py.read_bytes())

    def test_q8_scale_dtype_variants(self) -> None:
        """Supports F32 and BF16 scale dtypes in addition to default F16."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "src"
            ple_pack.synthesize_tiny_bf16_ple_dir(
                src_dir, num_shards=2, rows_per_shard=64, head_dim=128
            )
            for sd, expected_st in (("f32", "F32"), ("bf16", "BF16")):
                out_path = tmp_path / f"ple_q8_{sd}.safetensors"
                rep = ple_pack.pack_ple(
                    src_dir, out_path, dtype="q8", scale_dtype=sd, quiet=True
                )
                self.assertLess(rep.rel_rms, 0.005)
                hdr = ple_pack.read_safetensors_header(out_path)
                ple_pack.validate_contiguous_safetensors(hdr)
                self.assertEqual(hdr.tensors["scales"].dtype, expected_st)
                ver = ple_pack.verify_ple(src_dir, out_path, samples=64)
                self.assertTrue(ver.passed, f"{sd} verify failed: {ver.errors}")

    def test_bf16_consolidation_bitwise_exact(self) -> None:
        """Multi-shard BF16 PLE -> consolidated BF16 safetensors is bitwise exact (max_abs = 0.0)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "src_hf"
            meta = ple_pack.synthesize_tiny_bf16_ple_dir(
                src_dir, num_shards=4, rows_per_shard=64, head_dim=128
            )
            out_bf16 = tmp_path / "ple_ngram_bf16.safetensors"
            rep = ple_pack.pack_ple(
                src_dir,
                out_bf16,
                dtype="bf16",
                chunk_rows=23,
                quiet=True,
            )

            self.assertEqual(rep.max_abs_err, 0.0)
            self.assertEqual(rep.rel_rms, 0.0)
            self.assertIsNone(rep.scale_dtype)

            hdr = ple_pack.read_safetensors_header(out_bf16)
            ple_pack.validate_contiguous_safetensors(hdr)
            self.assertEqual(hdr.data_start % 64, 0)
            self.assertIn("weight", hdr.tensors)
            self.assertNotIn("scales", hdr.tensors)
            self.assertNotIn("biases", hdr.tensors)
            w = hdr.tensors["weight"]
            self.assertEqual(w.dtype, "BF16")
            self.assertEqual(w.shape, (meta["total_rows"], 128))

            # Concatenate original source BF16 bytes manually and assert byte-for-byte identity!
            plan = ple_pack.discover_ple_sources(src_dir)
            expected_raw = bytearray()
            for shard in plan.shards:
                with shard.file_path.open("rb") as fp:
                    fp.seek(shard.data_start + shard.entry.begin)
                    expected_raw.extend(fp.read(shard.entry.nbytes))
            with out_bf16.open("rb") as fp:
                fp.seek(hdr.data_start + w.begin)
                actual_raw = fp.read(w.nbytes)
            self.assertEqual(actual_raw, bytes(expected_raw))

            ver = ple_pack.verify_ple(src_dir, out_bf16, samples=128)
            self.assertTrue(ver.passed, f"BF16 verify failed: {ver.errors}")
            self.assertEqual(ver.max_abs_err, 0.0)
            self.assertEqual(ver.rel_rms, 0.0)

    def test_preserves_exact_i64_hash_buffers(self) -> None:
        """I64 PLE hash buffers survive with exact 64-bit integer values (> 2^53)."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "src_hf"
            meta = ple_pack.synthesize_tiny_bf16_ple_dir(
                src_dir, num_shards=4, rows_per_shard=64, head_dim=128
            )
            out_q8 = tmp_path / "ple_ngram_q8.safetensors"
            rep = ple_pack.pack_ple(src_dir, out_q8, dtype="q8", quiet=True)
            self.assertEqual(
                rep.preserved_i64_buffers,
                ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"),
            )

            hdr = ple_pack.read_safetensors_header(out_q8)
            with out_q8.open("rb") as fp:
                for name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
                    entry = hdr.tensors[name]
                    self.assertEqual(entry.dtype, "I64")
                    expected_vals = meta[name]
                    self.assertEqual(entry.shape, (len(expected_vals),))
                    fp.seek(hdr.data_start + entry.begin)
                    raw = fp.read(entry.nbytes)
                    decoded = list(struct.unpack(f"<{len(expected_vals)}q", raw))
                    self.assertEqual(decoded, expected_vals)

    def test_numeric_shard_ordering_and_partial_index_discovery(self) -> None:
        """Handles >= 12 shards in numeric order (shard_2 before shard_10) & ignores missing non-PLE shards."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            # Case 1: unindexed directory with 12 shards (shard_0 .. shard_11), distinct row constants.
            unindexed = tmp_path / "unindexed_12"
            unindexed.mkdir()
            head_dim = 16
            rows_per_shard = 4
            for s in range(12):
                val = float(s + 1) * 0.25
                u16 = ple_pack._f32_to_bf16_u16_scalar(val)
                buf = struct.pack(f"<{rows_per_shard * head_dim}H", *([u16] * (rows_per_shard * head_dim)))
                ple_pack.write_safetensors_file(
                    unindexed / f"ple_{s:02d}.safetensors",
                    [(f"shard_{s}.weight", "BF16", (rows_per_shard, head_dim), buf)],
                )

            out_bf16 = tmp_path / "ordered_bf16.safetensors"
            rep = ple_pack.pack_ple(unindexed, out_bf16, dtype="bf16", quiet=True)
            self.assertEqual(rep.num_source_shards, 12)
            self.assertEqual(rep.total_rows, 48)
            hdr = ple_pack.read_safetensors_header(out_bf16)
            w = hdr.tensors["weight"]
            with out_bf16.open("rb") as fp:
                for s in range(12):
                    row_idx = s * rows_per_shard
                    vals = ple_pack._read_packed_row_f32(fp, hdr, w, None, row_idx, head_dim)
                    self.assertAlmostEqual(vals[0], float(s + 1) * 0.25, places=5)

            # Case 2: indexed directory with missing non-PLE shard referenced in index.json.
            partial = tmp_path / "partial_hf"
            ple_pack.synthesize_tiny_bf16_ple_dir(
                partial, num_shards=4, rows_per_shard=32, head_dim=128
            )
            idx_path = partial / "model.safetensors.index.json"
            idx_obj = json.loads(idx_path.read_text(encoding="utf-8"))
            # Add a non-PLE tensor pointing to a non-existent shard file (simulates partial download!).
            idx_obj["weight_map"]["model.language_model.layers.39.mlp.gate.weight"] = (
                "model-00032-of-00033.safetensors"
            )
            idx_path.write_text(json.dumps(idx_obj, indent=2), encoding="utf-8")

            out_partial = tmp_path / "partial_q8.safetensors"
            rep_p = ple_pack.pack_ple(partial, out_partial, dtype="q8", quiet=True)
            self.assertEqual(rep_p.num_source_shards, 4)
            self.assertLess(rep_p.rel_rms, 0.004)

    def test_streaming_shard_by_shard_and_bounded_memory(self) -> None:
        """Processes shards strictly one-by-one in chunked streaming mode with bounded peak heap."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "stream_src"
            # 8 shards x 256 rows x 128 dims = 512 KiB BF16 total, streamed in 32-row chunks.
            ple_pack.synthesize_tiny_bf16_ple_dir(
                src_dir, num_shards=8, rows_per_shard=256, head_dim=128
            )
            out_q8 = tmp_path / "stream_q8.safetensors"

            visited: List[Tuple[int, int]] = []
            orig_open = Path.open
            active_src_files: set[Path] = set()
            max_concurrent_src_opens = 0

            class _TrackedFile:
                def __init__(self, f: object, p: Path) -> None:
                    self._f = f
                    self._p = p

                def __enter__(self) -> object:
                    return self._f.__enter__()  # type: ignore[attr-defined]

                def __exit__(self, *exc: object) -> object:
                    active_src_files.discard(self._p)
                    return self._f.__exit__(*exc)  # type: ignore[attr-defined]

                def __getattr__(self, item: str) -> object:
                    return getattr(self._f, item)

            def tracked_open(self_path: Path, *args: object, **kwargs: object) -> object:
                nonlocal max_concurrent_src_opens
                fh = orig_open(self_path, *args, **kwargs)  # type: ignore[arg-type]
                if self_path.parent == src_dir and self_path.suffix == ".safetensors":
                    active_src_files.add(self_path)
                    if len(active_src_files) > max_concurrent_src_opens:
                        max_concurrent_src_opens = len(active_src_files)
                    return _TrackedFile(fh, self_path)
                return fh

            tracemalloc.start()
            try:
                Path.open = tracked_open  # type: ignore[method-assign]
                try:
                    rep = ple_pack.pack_ple(
                        src_dir,
                        out_q8,
                        dtype="q8",
                        chunk_rows=32,
                        quiet=True,
                        on_shard_hook=lambda idx, total: visited.append((idx, total)),
                    )
                finally:
                    Path.open = orig_open  # type: ignore[method-assign]
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()

            self.assertEqual(visited, [(i, 8) for i in range(8)])
            self.assertEqual(
                max_concurrent_src_opens,
                1,
                f"expected at most 1 source shard open concurrently, got {max_concurrent_src_opens}",
            )
            # Peak Python heap during streaming should be tiny (well under 16 MiB).
            self.assertLess(
                peak_bytes,
                16 * 1024 * 1024,
                f"streaming peak Python heap too large: {peak_bytes:,} bytes",
            )
            self.assertLess(rep.rel_rms, 0.004)
            # Temp files must be cleaned up.
            self.assertFalse(out_q8.with_name(out_q8.name + ".part").exists())
            self.assertFalse(out_q8.with_name(out_q8.name + ".scales.tmp").exists())

    def test_cli_selftest_and_verify_tamper_detection(self) -> None:
        """CLI --selftest passes end-to-end and --verify catches byte corruption."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = ple_pack.main(["--selftest", str(tmp_path), "--quiet"])
            self.assertEqual(rc, 0)

            src_dir = tmp_path / "src_bf16_4shard"
            q8_path = tmp_path / "ple_ngram_q8.safetensors"
            self.assertTrue(q8_path.is_file())

            # --verify --json succeeds on clean file
            jbuf = io.StringIO()
            with redirect_stdout(jbuf):
                rc_v = ple_pack.main(
                    [
                        "--verify",
                        "--input",
                        str(src_dir),
                        "--output",
                        str(q8_path),
                        "--verify-samples",
                        "128",
                        "--json",
                    ]
                )
            self.assertEqual(rc_v, 0)
            vdata = json.loads(jbuf.getvalue())
            self.assertTrue(vdata["passed"])
            self.assertLess(vdata["rel_rms"], 0.005)

            # Corrupt row 0..63 weight bytes -> --verify MUST fail!
            raw = bytearray(q8_path.read_bytes())
            hdr = ple_pack.read_safetensors_header(q8_path)
            w_start = hdr.data_start + hdr.tensors["weight"].begin
            for i in range(w_start, w_start + 64 * 128):
                raw[i] ^= 0x7F
            bad_path = tmp_path / "corrupted_q8.safetensors"
            bad_path.write_bytes(bytes(raw))

            fbuf = io.StringIO()
            with redirect_stdout(fbuf):
                rc_bad = ple_pack.main(
                    [
                        "--verify",
                        "--input",
                        str(src_dir),
                        "--packed",
                        str(bad_path),
                        "--verify-samples",
                        "128",
                    ]
                )
            self.assertEqual(rc_bad, 1)
            self.assertIn("FAIL", fbuf.getvalue())

    def test_cross_check_model_qwen4_rust_contract(self) -> None:
        """Cross-checks output tensor names, dtypes, and decode math against crates/model-qwen4."""
        repo_root = Path(__file__).resolve().parents[3]
        admit_rs = repo_root / "crates" / "model-qwen4" / "src" / "admit.rs"
        ple_rs = repo_root / "crates" / "model-qwen4" / "src" / "ple.rs"
        toypack_rs = repo_root / "crates" / "model-qwen4" / "src" / "toypack.rs"

        self.assertTrue(admit_rs.is_file(), f"missing {admit_rs}")
        self.assertTrue(ple_rs.is_file(), f"missing {ple_rs}")
        self.assertTrue(toypack_rs.is_file(), f"missing {toypack_rs}")

        admit_src = admit_rs.read_text(encoding="utf-8")
        ple_src = ple_rs.read_text(encoding="utf-8")
        toypack_src = toypack_rs.read_text(encoding="utf-8")

        # 1. admit.rs: validate_single_ple_shard looks up "weight", "scales", "biases" and admits
        #    (Some(Dtype::I8), Some(s_e), None) as PleFormat::Q8 and float (None, None) as PleFormat::Bf16.
        self.assertIn('.get("weight")', admit_src)
        self.assertIn('"scales".to_string()', admit_src)
        self.assertIn("(Some(Dtype::I8), Some(s_e), None)", admit_src)
        self.assertIn("Ok((PleFormat::Q8, 2,", admit_src)
        self.assertIn("Ok((PleFormat::Bf16, 1,", admit_src)

        # 2. ple.rs: open_shard_file reads "weight"/"scales" and decodes Q8Symmetric as i8 * sc.
        self.assertIn("fn open_shard_file", ple_src)
        self.assertIn("(Some(Dtype::I8), Some(se), None) => SegmentEncoding::Q8Symmetric", ple_src)
        self.assertIn("f32::from(byte as i8) * sc", ple_src)

        # 3. toypack.rs: write_external_ple_q8 writes I8 "weight" + F16 "scales" [total_rows].
        m = re.search(r"pub fn write_external_ple_q8[\s\S]*?write_safetensors\(path, &tensors\)", toypack_src)
        self.assertIsNotNone(m, "write_external_ple_q8 not found in toypack.rs")
        body = m.group(0) if m else ""
        self.assertIn('name: "weight".to_string()', body)
        self.assertIn('dtype: "I8".to_string()', body)
        self.assertIn('name: "scales".to_string()', body)
        self.assertIn('dtype: "F16".to_string()', body)
        self.assertIn("max_abs / 127.0", body)

        # 4. Confirm our packer emits the exact same schema for both Q8 and BF16!
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "src"
            ple_pack.synthesize_tiny_bf16_ple_dir(
                src_dir, num_shards=2, rows_per_shard=32, head_dim=128
            )
            q8_file = tmp_path / "ple_ngram_q8.safetensors"
            bf16_file = tmp_path / "ple_ngram_bf16.safetensors"
            ple_pack.pack_ple(src_dir, q8_file, dtype="q8", quiet=True)
            ple_pack.pack_ple(src_dir, bf16_file, dtype="bf16", quiet=True)

            q8_hdr = ple_pack.read_safetensors_header(q8_file)
            self.assertEqual(q8_hdr.tensors["weight"].dtype, "I8")
            self.assertEqual(q8_hdr.tensors["scales"].dtype, "F16")
            self.assertEqual(q8_hdr.tensors["scales"].shape, (64,))
            self.assertNotIn("biases", q8_hdr.tensors)

            bf16_hdr = ple_pack.read_safetensors_header(bf16_file)
            self.assertEqual(bf16_hdr.tensors["weight"].dtype, "BF16")
            self.assertNotIn("scales", bf16_hdr.tensors)
            self.assertNotIn("biases", bf16_hdr.tensors)

    def test_official_hf_ple_embedding_subpath_regexes(self) -> None:
        """Official HF Qwen4-35B-A3B nests shards and I64 hash buffers under `.ple.ple_embedding.`."""
        m_sh = ple_pack._PLE_SHARD_RE.match(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight"
        )
        self.assertIsNotNone(m_sh)
        self.assertEqual(m_sh.group(1), "1")
        self.assertEqual(m_sh.group(2), "127")
        for buf in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
            m_buf = ple_pack._PLE_HASH_BUF_RE.match(
                f"model.language_model.layers.1.ple.ple_embedding.{buf}"
            )
            self.assertIsNotNone(m_buf, f"hash buffer regex failed for {buf}")
            self.assertEqual(m_buf.group(2), buf)


if __name__ == "__main__":
    unittest.main()
