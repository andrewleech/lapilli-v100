"""(Lapilli) A model the page builds in two ways (serve/models_catalog.py, "lighter"): from the published pack, or, with less to
download, from the older version of it that someone has, which the page no longer offers to the others ("replaced_by")."""
import hashlib
import json
import re
import subprocess
import sys
import unittest
from unittest import mock

from serve import models_catalog as C
from serve import models_install as M
from serve.tests import test_models_install as T
from serve.tests.test_models_install import ROOT, Files, blob, converter_pack

REAL_MODELS = C.MODELS                         # Bench puts small models in its place


class CatalogTest(unittest.TestCase):
    def test_the_qwen4_with_gptq_experts_and_the_newer_drafter(self):
        """The pack with the drafter of 7 December 2026: from the published pack in one step, or from the GPTQ pack of v0.12 to v0.18 with
        the drafter's three parts alone. The older entry stays, for who has its pack."""
        new, old, ready = (C.MODELS[k] for k in ("qwen4-35b-a3b-gptq-1207", "qwen4-35b-a3b-gptq", "qwen4-35b-a3b"))
        self.assertEqual((old["replaced_by"], new["settings"], new["needs"]), ("qwen4-35b-a3b-gptq-1207", old["settings"], old["needs"]))
        self.assertNotIn("replaced_by", new)
        full, light = new["build"], new["lighter"]
        self.assertEqual((full["uses"], light["uses"]), (["qwen4-35b-a3b"], ["qwen4-35b-a3b-gptq"]))
        self.assertEqual(full["steps"], [{"what": "pack", "args": ["--sections-from", "{pack:qwen4-35b-a3b}", "--experts-from", "{src:gptq}",
                                                                   "--mtp-from", "{src:mtp1207}", "--out", "{pack}"]}])
        self.assertEqual(light["steps"], [{"what": "pack", "args": ["--sections-from", "{pack:qwen4-35b-a3b-gptq}", "--mtp-from",
                                                                    "{src:mtp1207}", "--out", "{pack}"]}])
        self.assertEqual(full["sources"], old["build"]["sources"] + light["sources"])       # the same experts, the same drafter
        parts = {e["name"]: e for e in light["sources"]}
        self.assertEqual((sorted(parts), {e["dir"] for e in light["sources"]}, len({(e["repo"], e["rev"], e["path"]) for e in light["sources"]})),
                         (["header.bin", "mtp-dense.bin", "mtp-experts.bin"], {"mtp1207"}, 1))
        self.assertEqual((parts["header.bin"]["offset"], parts["header.bin"]["size"]), (0, 64 << 10))
        self.assertEqual(sum(e["size"] for e in light["sources"]), 295_664_640)              # what its text calls about 0.3 GB
        # the graft changes no section's size: the pack grows by the record of its drafter in the meta, no more (docs/mtp-graft.md)
        header = parts["header.bin"]["sha256"]
        record = {"size": 45713118217, "header_sha256": header, "copied": ["mtp/dense", "mtp/experts"], "recomputed": ["hc8"]}
        self.assertEqual(new["pack"]["size"], old["pack"]["size"] + len(',"mtp_from":' + json.dumps(record, separators=(",", ":"))))
        self.assertEqual(len({m["pack"]["name"] for m in (new, old, ready)}), 3)
        # the French page has the text of the lighter recipe too (test_models_install.py reads the others)
        js = (ROOT / "serve" / "web" / "lapilli-langue.js").read_text(encoding="utf-8")
        self.assertTrue(any(re.match(x, light["description"]) for x in re.findall(r"^  \[/(\^.+?\$)/,$", js, flags=re.M)))


class Recipes(T.Bench):
    def newer(self) -> tuple[bytes, bytes, bytes]:
        """(Lapilli) "plus" (plus()) and a model that takes its place, "plus2": made from "base" with the parts of two newer packs, or, by
        its lighter recipe, from "plus" with those of the second alone. The stand-in's pack names what it read: the two recipes cannot
        give the same one here, so each test names the SHA-256 of its own. Returns both packs, and the one of "plus"."""
        gptq = self.plus()
        drafter = blob(150_000, 12)
        Files.data[f"e/mtp/{'1' * 40}/Mtp.basalt"] = drafter
        parts = [("header.bin", 0, 65536), ("mtp-dense.bin", 70_000, 20_000), ("mtp-experts.bin", 90_000, 30_000)]
        mtp = [{"repo": "e/mtp", "rev": "1" * 40, "path": "Mtp.basalt", "offset": o, "size": k,
                "sha256": hashlib.sha256(drafter[o:o + k]).hexdigest(), "dir": "mtp1207", "name": n} for n, o, k in parts]
        old = self.catalog["plus"]
        files = lambda m, whole: [(e["name"], whole[e["offset"]:e["offset"] + e["size"]]) for e in sorted(m, key=lambda e: e["name"])]
        full = converter_pack(files(old["build"]["sources"], gptq) + files(mtp, drafter) + [("Base.basalt", blob(500_000, 2))], "")
        plus = converter_pack(files(old["build"]["sources"], gptq) + [("Base.basalt", blob(500_000, 2))], "")
        light = converter_pack(files(mtp, drafter) + [("Plus.basalt", plus)], "")
        self.assertEqual(len(full), len(light))
        old["replaced_by"] = "plus2"
        self.catalog["plus2"] = {
            "label": "Plus 2", "description": "from the base pack", "pack": {"name": "Plus2.basalt", "size": len(full), "sha256": ""},
            "build": {"sources": old["build"]["sources"] + mtp, "uses": ["base"],
                      "steps": [{"what": "pack", "args": ["--sections-from", "{pack:base}", "--experts-from", "{src:gptq}", "--mtp-from",
                                                          "{src:mtp1207}", "--out", "{pack}"]}]},
            "lighter": {"description": "from the pack you have", "sources": mtp, "uses": ["plus"],
                        "steps": [{"what": "pack", "args": ["--sections-from", "{pack:plus}", "--mtp-from", "{src:mtp1207}", "--out", "{pack}"]}]},
            "needs": {"gpus": 1, "ram_gib": 0}, "settings": {"gpu": "0"}, "licenses": ["apache-2.0"]}
        return full, light, plus

    def rows(self) -> dict:
        return {r["id"]: r for r in self.folder_obj.state()["models"]}

    def test_the_newer_model_from_the_pack_someone_has(self):
        full, light, plus = self.newer()
        self.catalog["plus2"]["pack"]["sha256"] = hashlib.sha256(light).hexdigest()
        self.folder.mkdir(parents=True)
        (self.folder / "Plus.basalt").write_bytes(plus)
        self.folder_obj.served["plus"] = "plus"                    # as the server adds it at start
        rows = self.rows()
        self.assertEqual((rows["plus"]["state"], rows["plus"]["name"], rows["plus"]["removable"]), ("served", "plus", True))
        row = rows["plus2"]
        self.assertEqual((row["state"], row["description"], row["install"]["download"], row["install"]["files"], row["install"]["uses"]),
                         ("absent", "from the pack you have", 65536 + 20_000 + 30_000, 3, []))
        self.assertNotIn("_recipe", row["install"])
        self.assertEqual(set(row), set(rows["ready"]))              # the API's form is one, whatever the recipe
        self.assertEqual((set(rows["plus"]) - set(row), rows["plus"]["replaced_by"]), ({"replaced_by"}, "plus2"))
        self.folder_obj.install("plus2", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        self.assertEqual({k.split("/")[1] for k, _ in Files.seen}, {"mtp"})       # nothing else was downloaded
        self.assertEqual((self.folder / "Plus2.basalt").read_bytes(), light)
        self.assertEqual((self.folder / "Plus.basalt").read_bytes(), plus)
        self.assertEqual(self.added, ["plus2"])

    def test_the_newer_model_from_the_published_pack(self):
        full, _, _ = self.newer()
        self.catalog["plus2"]["pack"]["sha256"] = hashlib.sha256(full).hexdigest()
        rows = self.rows()
        self.assertNotIn("plus", rows)                             # the older one: not offered to who does not have it
        row = rows["plus2"]
        self.assertEqual((row["description"], row["install"]["files"], [u["model"] for u in row["install"]["uses"]]),
                         ("from the base pack", 7, ["base"]))
        self.assertEqual(row["install"]["download"], 500_000 + 65536 + 250_000 + 40_000 + 65536 + 20_000 + 30_000)
        self.folder_obj.install("plus2", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        self.assertEqual((self.folder / "Plus2.basalt").read_bytes(), full)
        self.assertEqual(self.added, ["base", "plus2"])

    def test_both_recipes_make_one_pack(self):
        """The real converter with the real entries' steps, on small packs: made from the published pack, or from the GPTQ pack
        someone has, the file is the same, so one SHA-256 stands in the catalog for both."""
        sys.path.insert(0, str(ROOT / "tools"))
        self.addCleanup(sys.path.remove, str(ROOT / "tools"))
        from model_file import ModelFile, ModelWriter
        packs = self.tmp / "packs"
        packs.mkdir()

        def pack(name, checkpoint, **sections):
            w = ModelWriter(str(packs / name))
            for s in ("vocab.json", "merges.txt", "tokenizer.json", "token_type.json"):
                w.add_bytes("tokenizer/" + s, b"{}")
            for s, data in {"dense": blob(5000, 1), "experts": blob(70_000, 2), "experts.layout": b"layout", "mtp/dense": blob(3000, 3),
                            "mtp/dense.index": b"index", "mtp/experts": blob(9000, 4), "mtp/draft_vocab": b"ids", **sections}.items():
                w.add_bytes(s, data)
            w.add_bytes("meta", json.dumps({"name": "M", "checkpoint": checkpoint}, separators=(",", ":")).encode())
            w.close()
            return packs / name

        def parts(repo, path, names, folder):
            whole, m = path.read_bytes(), ModelFile(str(path))
            Files.data[f"{repo}/{'1' * 40}/{path.name}"] = whole
            return [{"repo": repo, "rev": "1" * 40, "path": path.name, "offset": o, "size": k, "sha256": hashlib.sha256(whole[o:o + k]).hexdigest(),
                     "dir": folder, "name": n} for n, (o, k) in ((n, (0, 64 << 10) if s is None else m.section(s)) for n, s in names.items())]
        base = pack("Base4.basalt", {"dir": "M", "experts": {"repack": "nearest"}})
        newer = pack("Newer.basalt", {"experts": {"repack": "GPTQ"}}, experts=blob(70_000, 5))
        mtp = pack("Mtp.basalt", {}, experts=blob(70_000, 6), **{"mtp/dense": blob(3000, 7), "mtp/experts": blob(9000, 8)})
        gptq = parts("j/newer", newer, {"header.bin": None, "experts.section": "experts", "meta.section": "meta"}, "gptq")
        drafter = parts("e/mtp", mtp, {"header.bin": None, "mtp-dense.bin": "mtp/dense", "mtp-experts.bin": "mtp/experts"}, "mtp1207")
        run = lambda *a: subprocess.run([sys.executable, str(ROOT / "tools/convert/convert.py"), *map(str, a)], check=True, capture_output=True)
        run("--sections-from", base, "--experts-from", newer, "--out", packs / "one.basalt")
        run("--sections-from", packs / "one.basalt", "--mtp-from", mtp, "--out", packs / "two.basalt")
        one, two = (packs / "one.basalt").read_bytes(), (packs / "two.basalt").read_bytes()
        named = lambda name, data: {"name": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        real = {k: REAL_MODELS[k] for k in ("qwen4-35b-a3b", "qwen4-35b-a3b-gptq", "qwen4-35b-a3b-gptq-1207")}
        Files.data[f"j/base/{'1' * 40}/Base4.basalt"] = base.read_bytes()
        first, old, new = real
        self.catalog.update({
            first: {**real[first], "pack": named("Base4.basalt", base.read_bytes()),
                    "source": {"repo": "j/base", "rev": "1" * 40, "path": "Base4.basalt", "size": base.stat().st_size,
                               "sha256": hashlib.sha256(base.read_bytes()).hexdigest()}},
            old: {**real[old], "pack": named("Old.basalt", one), "build": {**real[old]["build"], "sources": gptq}},
            new: {**real[new], "pack": named("New.basalt", two), "build": {**real[new]["build"], "sources": gptq + drafter},
                  "lighter": {**real[new]["lighter"], "sources": drafter}}})
        for here, asked in (({}, {"base", "newer", "mtp"}), ({"Old.basalt": one}, {"mtp"})):
            with self.subTest(here=sorted(here)):
                Files.seen = []
                folder = self.tmp / f"models-{len(here)}"
                folder.mkdir()
                for name, data in here.items():
                    (folder / name).write_bytes(data)
                self.folder_obj = M.ModelsFolder(str(folder), ROOT, python=sys.executable)
                self.folder_obj.install(new, True)
                j = self.wait(60)
                self.assertEqual((j["state"], j["error"]), ("done", None), j)
                self.assertEqual((folder / "New.basalt").read_bytes(), two)
                self.assertEqual({k.split("/")[1] for k, _ in Files.seen}, asked)

    def test_an_older_model_half_downloaded_can_go_on_or_go(self):
        """v0.18 stopped in the middle of its 18 GB: the row stays, with Resume and Remove, until they are gone."""
        self.newer()
        self.assertNotIn("plus", self.rows())
        part = self.folder / ".install" / "plus" / "gptq" / "experts.section.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"x" * 1000)
        self.assertEqual((self.rows()["plus"]["state"], self.rows()["plus"]["install"]["kept"]), ("absent", 1000))
        self.assertEqual([k["model"] for k in self.folder_obj.state()["kept"]], ["plus"])
        self.folder_obj.clear("plus")
        self.assertNotIn("plus", self.rows())
        self.folder_obj.install("plus", True)                      # asked by name: still built (a script of before)
        self.assertIn("plus", self.rows())
        self.assertEqual(self.wait()["state"], "done")

    def test_a_pack_the_config_names_out_of_the_folder_is_read_there(self):
        """A build that uses a pack reads it where the user's config names it: 45 or 75 GB not downloaded twice."""
        _, light, plus = self.newer()
        self.catalog["plus2"]["pack"]["sha256"] = hashlib.sha256(light).hexdigest()
        there = self.tmp / "packs" / "Plus.basalt"
        there.parent.mkdir()
        there.write_bytes(plus)
        self.assertEqual(self.rows()["plus2"]["install"]["files"], 7)
        from serve import server as S                              # what the start does with the models the user lists
        out = S.catalog_models(None, self.folder_obj, [(mock.Mock(model=str(there), alias="mine"),)], [{"model_name": "mine"}], set(), None, None)
        self.assertEqual((out, self.folder_obj.configured), ([], {"plus": "mine"}))
        rows = self.rows()
        self.assertEqual((rows["plus"]["state"], rows["plus"]["name"], rows["plus"]["removable"]), ("served", "mine", False))
        self.assertEqual((rows["plus2"]["description"], rows["plus2"]["install"]["files"]), ("from the pack you have", 3))
        self.folder_obj.install("plus2", True)
        j = self.wait()
        self.assertEqual((j["state"], j["error"]), ("done", None), j)
        self.assertEqual((self.folder / "Plus2.basalt").read_bytes(), light)
        self.assertEqual(sorted(f.name for f in self.folder.iterdir()), ["Plus2.basalt"])
        there.write_bytes(plus[:-1])                               # another file under this name: never read as the pack
        self.assertIsNone(self.folder_obj.installer.pack_at("plus"))


if __name__ == "__main__":
    unittest.main()
