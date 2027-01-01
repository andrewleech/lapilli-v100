"""Synthetic pack tests for convert.py --mtp-from."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import hc8 as H
from test_experts_graft import HEADER_BYTES, ModelFile, as_version_2, compact, run_tool, sha, write_pack
from experts_graft import copy_with
from model_file import resplit


class MtpGraft(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.base = self.root / "base.basalt"
        self.donor = self.root / "donor.basalt"
        self.out = self.root / "out.basalt"
        self.partial = self.root / "out.basalt.partial"
        self.ck = {"experts": {"repack": "GPTQ"}, "sections_from": {"copied": ["experts"]}}
        self.sections = {"tokenizer/" + n: b"{}" for n in ("vocab.json", "merges.txt", "tokenizer.json", "token_type.json")}
        self.sections.update({"experts": b"target", "experts.layout": b"layout", "mtp/dense.index": b"index",
                              "mtp/dense": b"old", "mtp/experts": b"OLD", "mtp/draft_vocab": b"keep",
                              "meta": compact({"checkpoint": self.ck})})
        write_pack(self.base, list(self.sections.items()))
        self.changes = {"mtp/dense": b"new", "mtp/experts": b"NEW"}
        self.other = self.sections | self.changes | {"experts": b"another", "mtp/draft_vocab": b"x",
                                                    "meta": compact({"checkpoint": {}})}
        write_pack(self.donor, list(self.other.items()))
        self.pieces = self.root / "pieces"
        self.pieces.mkdir()
        with self.donor.open("rb") as f:
            self.header = f.read(HEADER_BYTES)
        (self.pieces / "header.bin").write_bytes(self.header)
        for name, data in self.changes.items():
            (self.pieces / (name.replace("/", "-") + ".bin")).write_bytes(data)

    def graft(self, donor):
        return copy_with(donor, self.base, self.out, False, mtp=True)

    def test_pack_and_pieces(self):
        before = sha(self.base), sha(self.donor)
        digest = self.graft(self.donor)
        self.assertEqual(sha(self.out), digest)
        m = ModelFile(str(self.out))
        for name, data in (self.sections | self.changes).items():
            self.assertTrue(m.verify(name))
            if name != "meta":
                self.assertEqual(m.read(name), data)
        record = {"size": self.donor.stat().st_size, "header_sha256": hashlib.sha256(self.header).hexdigest(),
                  "copied": list(self.changes)}
        self.assertEqual(json.loads(m.read("meta"))["checkpoint"], self.ck | {"mtp_from": record})
        second = self.root / "second.basalt"
        run_tool("convert.py", "--sections-from", self.base, "--mtp-from", self.pieces, "--out", second)
        self.assertEqual(sha(second), digest)
        self.assertEqual(before, (sha(self.base), sha(self.donor)))

    def test_version_2(self):
        as_version_2(self.base)
        self.graft(self.pieces)
        self.assertEqual(self.out.read_bytes()[8:12], (2).to_bytes(4, "little"))

    def split_pack(self, path):
        directory = self.root / "split"
        directory.mkdir()
        parts = [Path(p) for p in resplit(str(path), str(directory), 3 << 20)]
        self.assertGreater(len(parts), 1)
        self.assertEqual(ModelFile(str(parts[0])).version, 3)
        return parts

    def test_multipart_donor_matches_pieces(self):
        parts = self.split_pack(self.donor)
        donor = ModelFile(str(parts[0]))
        with parts[0].open("rb") as f:
            header = f.read(HEADER_BYTES)
        (self.pieces / "header.bin").write_bytes(header)
        for name in self.changes:
            self.assertGreater(donor.part_of[name], 0)
        self.graft(parts[0])
        result = ModelFile(str(self.out))
        self.assertEqual(result.version, 2)
        for name, payload in self.changes.items():
            self.assertEqual(result.read(name), payload)
        self.assertEqual(result.read("mtp/draft_vocab"), b"keep")
        record = json.loads(result.read("meta"))["checkpoint"]["mtp_from"]
        self.assertEqual(record["size"], sum(p.stat().st_size for p in parts))
        self.assertEqual(record["header_sha256"], hashlib.sha256(header).hexdigest())
        second = self.root / "pieces.basalt"
        copy_with(self.pieces, self.base, second, False, mtp=True)
        self.assertEqual(sha(second), sha(self.out))

    def test_multipart_input_cannot_be_overwritten(self):
        parts = self.split_pack(self.donor)
        donor = ModelFile(str(parts[0]))
        target = parts[donor.part_of["mtp/experts"]]
        before = sha(target)
        with self.assertRaisesRegex(SystemExit, "is a file it reads"):
            copy_with(parts[0], self.base, target, True, mtp=True)
        self.assertEqual(sha(target), before)

    def test_multipart_base_refused(self):
        parts = self.split_pack(self.base)
        with self.assertRaisesRegex(SystemExit, "join it first"):
            copy_with(self.donor, parts[0], self.out, False, mtp=True)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.partial.exists())

    def test_conflicting_modes(self):
        # (Lapilli) with --experts-from it is one copy with both (test_the_experts_and_the_drafter_in_one_copy)
        text = run_tool("convert.py", "--sections-from", self.base, "--mtp-from", self.donor,
                        "--name", "other", "--out", self.out, fails=True)
        self.assertIn("--mtp-from takes", text)
        self.assertFalse(self.out.exists())

    def test_incompatible(self):
        for name in ("mtp/dense.index", "experts.layout", "tokenizer/vocab.json", "mtp/experts"):
            with self.subTest(name=name):
                bad = self.root / (name.replace("/", "-") + ".basalt")
                write_pack(bad, list((self.other | {name: b"!"}).items()))
                with self.assertRaisesRegex(SystemExit, name):
                    self.graft(bad)
                self.assertFalse(self.out.exists())
        with self.assertRaises(SystemExit):
            self.graft(self.base)

    def test_corruption_preserves_destination(self):
        self.out.write_bytes(b"keep")
        (self.pieces / "mtp-experts.bin").write_bytes(b"bad")
        with self.assertRaisesRegex(SystemExit, "digest mismatch"):
            copy_with(self.pieces, self.base, self.out, True, mtp=True)
        self.assertEqual(self.out.read_bytes(), b"keep")
        self.assertFalse(self.partial.exists())

    def test_existing_partial_and_inputs(self):
        self.partial.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.graft(self.pieces)
        self.assertEqual(self.partial.read_bytes(), b"keep")
        self.partial.unlink()
        for path in (self.base, self.donor):
            with self.assertRaises(SystemExit):
                copy_with(self.donor, self.base, path, True, mtp=True)

    def test_a_disk_without_hard_links_keeps_the_pack(self):
        # (Lapilli) an exFAT disk: the whole copy was lost at its last step
        with mock.patch("experts_graft.os.link", side_effect=PermissionError(1, "Operation not permitted")):
            self.assertEqual(self.graft(self.donor), sha(self.out))
            self.assertFalse(self.partial.exists())
            self.out.unlink()

            def late(part, out):
                out.write_bytes(b"keep")                       # another program's file, come while the copy was written
                raise PermissionError(1, "Operation not permitted")
            with mock.patch("experts_graft.os.link", late), self.assertRaises(FileExistsError):
                self.graft(self.donor)
        self.assertEqual(self.out.read_bytes(), b"keep")
        self.assertFalse(self.partial.exists())


class Copies(unittest.TestCase):
    """(Lapilli) The engine reads the hyper-connection matrices in 8 bits, from the hc8 section, the drafter's too: they follow it."""

    NAMES = ("attn_hyper_connection.input_mix_weight_down.weight", "attn_hyper_connection.block_inject_weight.weight",
             "hyper_connection_mixer.input_mix_weight_up.weight")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rng = np.random.default_rng(54)
        shapes = {"blk.0.hc_attn_down.weight": (2, 64), "output_hc_up.weight": (64, 32)}
        self.dense, lines = b"", ["# dense index v3"]
        for name, (rows, cols) in shapes.items():
            lines.append(f"{name} 0 4 {len(self.dense)} {rows * cols * 2} 0 {rows * cols * 2} {cols} {rows} 0 0 1 0 0 0 0 0 0 0")
            self.dense += self.matrix(rows, cols)
        self.sections = {"tokenizer/" + n: b"{}" for n in ("vocab.json", "merges.txt", "tokenizer.json", "token_type.json")}
        self.sections |= {"dense": self.dense, "dense.index": "\n".join(lines).encode(), "experts": b"target",
                          "experts.layout": b"layout", **self.drafter(), "mtp/experts": b"OLD", "mtp/draft_vocab": b"keep"}
        self.sections["hc8"] = self.copies(self.sections)
        self.base = self.pack("base", self.sections)
        self.newer = self.sections | self.drafter() | {"mtp/experts": b"NEW"}
        self.donor = self.pack("donor", self.newer | {"hc8": b"not read"})

    def matrix(self, rows, cols):
        return (self.rng.standard_normal((rows, cols)).astype(np.float32).view(np.uint32) >> 16).astype("<u2").tobytes()

    def drafter(self):
        shapes = ((2, 64), (4, 64), (64, 32))
        data, lines = b"\1" * 256, ["mlp.norm.weight f32 1 64 0 256"]
        for name, (rows, cols) in zip(self.NAMES, shapes):
            lines.append(f"{name} bf16 {rows} {cols} {len(data)} {rows * cols * 2}")
            data += self.matrix(rows, cols)
            data += b"\0" * (-len(data) % 256)
        return {"mtp/dense": data, "mtp/dense.index": "\n".join(lines).encode()}

    @staticmethod
    def copies(sections):
        """The hc8 section as every mode of the converter writes it, from the pack's own matrices."""
        return H.section(lambda s, off, n: sections[s][off:off + n], sections["dense.index"], sections["mtp/dense.index"])

    def pack(self, name, sections, **meta):
        path = self.root / f"{name}.basalt"
        write_pack(path, [*sections.items(), ("meta", compact({"checkpoint": {}} | meta))])
        return path

    def test_the_copies_of_the_drafters_matrices_follow_it(self):
        out = self.root / "out.basalt"
        copy_with(self.donor, self.base, out, False, mtp=True)
        m = ModelFile(str(out))
        held = {n: m.read(n) for n in m.names()}
        self.assertTrue(all(m.verify(n) for n in m.names()))
        self.assertEqual(held["hc8"], self.copies(held))                          # those of the drafter this pack holds
        old, new = H.read_table(self.sections["hc8"]), H.read_table(held["hc8"])
        self.assertEqual([n for n in old if old[n] != new[n]], ["mtp." + n for n in self.NAMES])
        self.assertEqual({n for n in self.sections if held[n] != self.sections[n]}, {"mtp/dense", "mtp/experts", "hc8"})
        self.assertEqual(json.loads(held["meta"])["checkpoint"]["mtp_from"]["recomputed"], ["hc8"])
        # from the pieces too, the last bytes of a chunk being in the middle of a copy
        pieces = self.root / "pieces"
        pieces.mkdir()
        (pieces / "header.bin").write_bytes(self.donor.read_bytes()[:HEADER_BYTES])
        for name in ("mtp/dense", "mtp/experts"):
            (pieces / (name.replace("/", "-") + ".bin")).write_bytes(self.newer[name])
        second = self.root / "second.basalt"
        with mock.patch("experts_graft.COPY_CHUNK", 1000):
            copy_with(pieces, self.base, second, False, mtp=True)
        self.assertEqual(sha(second), sha(out))

    def test_the_experts_and_the_drafter_in_one_copy(self):
        # the page builds the Qwen4 with both this way: 45 GB written once; the same file as one graft after the other
        for form in ("absent", "null"):                     # where the meta's keys land: a base may name sections_from already
            with self.subTest(sections_from=form):
                ck = {"dir": "Model", "experts": {"repack": "nearest"}, **({"sections_from": None} if form == "null" else {}), "n": 1}
                base = self.pack(f"b-{form}", self.sections, checkpoint=ck, title="Mod\u00e8le", x=1e-7)
                experts = self.pack(f"e-{form}", self.sections | {"experts": b"TARGET"}, checkpoint={"experts": {"repack": "GPTQ"}})
                one, two, both = (self.root / f"{n}-{form}.basalt" for n in ("one", "two", "both"))
                run_tool("convert.py", "--sections-from", base, "--experts-from", experts, "--out", one)
                run_tool("convert.py", "--sections-from", one, "--mtp-from", self.donor, "--out", two)
                said = run_tool("convert.py", "--sections-from", base, "--experts-from", experts, "--mtp-from", self.donor, "--out", both)
                self.assertEqual(both.read_bytes(), two.read_bytes())
                self.assertIn(f"SHA-256 {sha(both)}", said)
                m = ModelFile(str(both))
                held = {n: m.read(n) for n in m.names()}
                self.assertEqual((held["experts"], held["mtp/experts"], held["hc8"]), (b"TARGET", b"NEW", self.copies(held)))
                record = json.loads(held["meta"])["checkpoint"]
                self.assertEqual((record["experts"], record["sections_from"]["copied"], record["mtp_from"]["copied"]),
                                 ({"repack": "GPTQ"}, ["experts"], ["mtp/dense", "mtp/experts"]))
        # refused as one graft is, whichever of the two is wrong
        for other in (("--experts-from", self.donor), ("--experts-from", self.base)):
            run_tool("convert.py", "--sections-from", self.base, *other, "--mtp-from", self.donor, "--out", self.root / "no.basalt", fails=True)
        text = run_tool("convert.py", "--sections-from", self.base, "--experts-from", self.donor, "--mtp-from", self.donor,
                        "--no-vision", "--out", self.root / "no.basalt", fails=True)
        self.assertIn("--experts-from and --mtp-from take --sections-from, --out and --force", text)
        self.assertEqual([p.name for p in self.root.glob("no.*")], [])

    def refused(self, base, said, donor=None):
        out = self.root / "refused.basalt"
        with self.assertRaisesRegex(SystemExit, said):
            copy_with(donor or self.donor, base, out, False, mtp=True)
        self.assertEqual([p.name for p in self.root.glob("refused*")], [])

    def test_a_table_that_is_not_the_drafters_is_refused(self):
        t = H.read_table(self.sections["hc8"])
        rows = [(n, r, c, blob) for n, (r, c, _, blob) in t.items()]
        self.refused(self.pack("fewer", self.sections | {"hc8": H.table(rows[:-1])}), "has no copy of mtp.hyper_connection_mixer")
        self.refused(self.pack("other", self.sections | {"hc8": H.table([*rows[:-1], ("mtp.x", *rows[-1][1:])])}), "its hc8 copy of mtp.x")
        self.refused(self.pack("text", self.sections | {"hc8": b"x" * 4096}), "not a table this tool reads")

    def test_a_pack_that_holds_the_drafter_in_another_form_is_refused(self):
        for section in ("hc_fp8", "dense_i8"):
            self.refused(self.pack(section, self.sections, **{section: {"tensors": {"mtp.x": {}}}}), f"its {section} also hold")
        # the model's own tensors there are none of the drafter's
        copy_with(self.donor, self.pack("model", self.sections, dense_i8={"tensors": {"blk.0.x": {}}}), self.root / "o.basalt", False, mtp=True)

    def test_a_damaged_drafter_or_table_is_refused(self):
        raw = bytearray(self.donor.read_bytes())
        raw[ModelFile(str(self.donor)).section("mtp/dense")[0] + 300] ^= 1
        bad = self.root / "bad.basalt"
        bad.write_bytes(bytes(raw))
        self.refused(self.base, "mtp/dense digest mismatch", bad)
        raw = bytearray(self.base.read_bytes())
        raw[ModelFile(str(self.base)).section("hc8")[0] + 700] ^= 1
        bad.write_bytes(bytes(raw))
        self.refused(bad, "its hc8 section is not the one its header names")


if __name__ == "__main__":
    unittest.main()
