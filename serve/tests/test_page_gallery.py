"""(Lapilli) serve/page_gallery.py: the Images tab's gallery kept by the server (About > Page settings, "Keep conversations
and images on the server"), a finished job going in (Images.on_completed), and the routes through the server."""
import base64
import io
import json
import shutil
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from PIL import Image

from serve import page_conversations as C
from serve import page_gallery as G
from serve.images import Job

ROOT = Path(__file__).resolve().parents[2]


def png(w=1024, h=768, color=(200, 80, 40)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (w, h), color).save(out, "PNG")
    return out.getvalue()


def jpeg(w=1280, h=704) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (w, h), (10, 120, 200)).save(out, "JPEG")
    return out.getvalue()


def image_job(n=2, seed=7, source="page", model="turbo"):
    j = Job(id="img-3-1764540000", params={"prompt": "a lighthouse at dusk", "model": model, "width": 1024, "height": 768,
                                            "seed": seed}, source=source)
    j.images = [base64.b64encode(png(color=(i * 60, 80, 40))).decode() for i in range(n)]
    j.created, j.finished = 1764540000.0, 1764540012.5
    return j


def video_job():
    j = Job(id="img-4-1764540100", params={"prompt": "waves", "model": "wan22-5b", "width": 1280, "height": 704,
                                           "frames": 49, "seed": -1}, source="page")
    j.video, j.poster = b"\x00\x00\x00\x18ftypmp42" + b"x" * 5000, jpeg()
    j.video_info = {"frames": 49, "fps": 24, "audio": False}
    j.created, j.finished = 1764540100.0, 1764540190.0
    return j


class GalleryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="lapilli-galerie-"))
        self.addCleanup(shutil.rmtree, self.tmp)
        self.root = self.tmp / "lapilli-page"
        self.sw = C.PageConversations(self.root)
        self.g = G.PageGallery(self.root, self.sw)

    def refused(self, status, fn, *a):
        with self.assertRaises(C.ConversationError) as e:
            fn(*a)
        self.assertEqual(e.exception.status, status)
        return str(e.exception)

    def test_off_nothing_kept_nothing_answered(self):
        self.assertEqual(self.g.add_job(image_job()), 0)
        self.assertFalse((self.root / "galerie").exists())
        self.assertEqual(self.g.view()["n"], 0)
        self.assertIn("conversations and images", self.refused(409, self.g.list))
        self.refused(409, self.g.fichier, "img-3-1764540000-0", "image")
        self.refused(409, self.g.delete, "img-3-1764540000-0")

    def test_a_finished_job_goes_in_as_the_page_keeps_it(self):
        self.sw.share(True)
        r0 = self.g.rev
        self.assertEqual(self.g.add_job(image_job(n=2, seed=7)), 2)
        self.assertNotEqual(self.g.rev, r0)
        items = self.g.list()["items"]
        self.assertEqual([i["id"] for i in items], ["img-3-1764540000-0", "img-3-1764540000-1"])
        a = items[0]
        # the fields of the page's own fiche (lapilli-images.js), the model's defaults where the job set none
        self.assertEqual({k: a[k] for k in ("travail", "index", "nombre", "cree", "prompt", "modele", "largeur", "hauteur", "etapes",
                                            "guidage", "graine", "refs", "duree")},
                         {"travail": "img-3-1764540000", "index": 0, "nombre": 2, "cree": 1764540012500, "prompt": "a lighthouse at dusk",
                          "modele": "turbo", "largeur": 1024, "hauteur": 768, "etapes": 8, "guidage": 1.0, "graine": 7, "refs": 0,
                          "duree": 12.5})
        self.assertEqual(items[1]["graine"], 8)
        self.assertEqual(sorted(a["fichiers"]), ["image", "vignette"])
        data, mime = self.g.fichier(a["id"], "image")
        self.assertEqual((mime, data[:8]), ("image/png", b"\x89PNG\r\n\x1a\n"))
        thumb, mime = self.g.fichier(a["id"], "vignette")
        with Image.open(io.BytesIO(thumb)) as im:
            self.assertEqual((mime, im.format, max(im.size)), ("image/webp", "WEBP", 480))
        self.assertEqual(self.g.view(), {"rev": self.g.rev, "n": 2, "videos": 0, "octets": sum(i["octets"] for i in items)})
        self.assertEqual(self.g.add_job(image_job(source="openai")), 0)    # another program's images: not the page's gallery

    def test_a_video_its_poster_and_its_thumbnail(self):
        self.sw.share(True)
        self.assertEqual(self.g.add_job(video_job()), 1)
        self.assertEqual(self.g.view()["videos"], 1)
        v = self.g.list()["items"][0]
        self.assertEqual((v["id"], v["video"], v["images"], v["fps"], v["son"], "graine" in v),
                         ("img-4-1764540100-0", True, 49, 24, False, False))
        self.assertEqual(sorted(v["fichiers"]), ["affiche", "video", "vignette"])
        self.assertEqual(self.g.fichier(v["id"], "video")[1], "video/mp4")
        with Image.open(io.BytesIO(self.g.fichier(v["id"], "vignette")[0])) as im:
            self.assertEqual(im.size, (480, 264))

    def test_a_browser_s_own_item_joins_once(self):
        self.sw.share(True)
        item = {"id": "img-9-1764000000-0", "travail": "img-9-1764000000", "index": 0, "nombre": 1, "cree": 1764000005000,
                "prompt": "a cat", "modele": "base", "largeur": 768, "hauteur": 768, "etapes": 40, "guidage": 6.0, "graine": 3}
        files = {"image": base64.b64encode(png(768, 768)).decode()}
        self.assertEqual(self.g.put(item, files)["kept"], "page")
        self.assertEqual(self.g.put(item, files)["kept"], "server")        # an item never changes: its id is its job's
        row = self.g.list()["items"][0]
        self.assertEqual((row["video"], sorted(row["fichiers"])), (False, ["image", "vignette"]))   # its thumbnail made here
        self.g.delete(item["id"])
        self.assertEqual(self.g.put(item, files)["kept"], "deleted")       # a browser's older copy does not bring it back
        self.refused(400, self.g.put, {**item, "id": "../x"}, files)
        self.refused(400, self.g.put, {**item, "cree": "now"}, files)
        self.refused(400, self.g.put, {**item, "prompt": 5}, files)
        self.refused(400, self.g.put, item, {"image": "not base64!"})
        self.refused(400, self.g.put, item, {"vignette": files["image"]})  # an image or a video
        self.refused(400, self.g.put, item, {"script": "eA=="})
        with mock.patch.object(G, "MAX_BYTES", 100):
            self.assertIn("MB on the server", self.refused(413, self.g.put, {**item, "id": "img-9-1764000000-1"}, files))

    def test_delete_restore_and_the_trash_s_hour(self):
        self.sw.share(True)
        self.g.add_job(image_job(n=1))
        iid = "img-3-1764540000-0"
        d = self.g.delete(iid)
        self.assertEqual(d["deleted"]["id"], iid)
        self.assertEqual(self.g.list()["items"], [])
        self.assertEqual(self.g.list()["deleted"], [iid])
        self.refused(404, self.g.fichier, iid, "image")
        self.assertTrue((self.root / "galerie" / ".corbeille" / f"{iid}.png").is_file())
        r = self.g.restore(iid)
        self.assertEqual((r["restored"]["id"], sorted(r["restored"]["fichiers"])), (iid, ["image", "vignette"]))
        self.assertEqual(self.g.list()["deleted"], [])
        self.assertEqual(self.g.fichier(iid, "image")[1], "image/png")
        self.g.delete(iid)
        with mock.patch.object(G.time, "time", return_value=G.time.time() + G.TRASH_S + 5):
            G.PageGallery(self.root, self.sw)                               # a restart past the hour: gone for good
        self.assertIn("no longer in the trash", self.refused(404, self.g.restore, iid))

    def test_a_restarted_server_reads_the_same_gallery(self):
        self.sw.share(True)
        self.g.add_job(image_job(n=2))
        self.g.delete("img-3-1764540000-1")
        again = G.PageGallery(self.root, self.sw)
        self.assertEqual([i["id"] for i in again.list()["items"]], ["img-3-1764540000-0"])
        self.assertEqual(again.list()["deleted"], ["img-3-1764540000-1"])
        (self.root / "galerie" / "img-x.json").write_text("{broken", encoding="utf-8")
        self.assertEqual(len(G.PageGallery(self.root, self.sw).list()["items"]), 1)


    def test_a_move_windows_refuses_leaves_the_item_whole(self):
        """A file another program holds open (Windows refuses to move it): delete and restore move all of an item's files or
        none, the request fails with the reason, and the item stays where it was, whole."""
        self.sw.share(True)
        self.g.add_job(image_job(n=1))
        iid = "img-3-1764540000-0"
        gal, trash = self.root / "galerie", self.root / "galerie" / ".corbeille"
        vrai = G.os.replace
        calls = []

        def second_refused(a, b):
            calls.append(a)
            if len(calls) == 2:
                raise PermissionError(32, "The process cannot access the file because it is being used by another process")
            return vrai(a, b)
        with mock.patch.object(G.os, "replace", second_refused):
            self.assertIn("could not be deleted", self.refused(500, self.g.delete, iid))
        self.assertEqual([(i["id"], sorted(i["fichiers"])) for i in self.g.list()["items"]], [(iid, ["image", "vignette"])])
        self.assertEqual(sorted(f.name for f in gal.glob(f"{iid}.*")), [f"{iid}.json", f"{iid}.png", f"{iid}.webp"])
        self.assertEqual(sorted(f.name for f in trash.glob(f"{iid}.*")), [])        # not even its time
        self.assertEqual(self.g.list()["deleted"], [])
        self.assertEqual(G.PageGallery(self.root, self.sw).list()["items"][0]["id"], iid)   # read again from the disk: whole
        self.g.delete(iid)
        calls.clear()
        with mock.patch.object(G.os, "replace", second_refused):
            self.assertIn("could not come back from the trash", self.refused(500, self.g.restore, iid))
        self.assertEqual(self.g.list()["items"], [])
        self.assertEqual(sorted(f.name for f in trash.glob(f"{iid}.*")), [f"{iid}.json", f"{iid}.png", f"{iid}.quand", f"{iid}.webp"])
        self.assertEqual(self.g.restore(iid)["restored"]["id"], iid)                 # and it comes back once Windows lets go

    def test_a_write_that_fails_leaves_no_file(self):
        self.sw.share(True)
        vrai = G._write

        def json_refused(path, body):
            if path.suffix == ".json" and path.parent.name == "galerie":
                raise OSError(28, "No space left on device")
            return vrai(path, body)
        with mock.patch.object(G, "_write", json_refused):
            self.assertIn("could not be written", self.refused(500, self.g.put, {"id": "img-9-1764540900-0", "cree": 1764540900000,
                                                                                "prompt": "x", "modele": "turbo"},
                                                              {"image": base64.b64encode(png(64, 64)).decode()}))
        self.assertEqual(sorted(f.name for f in (self.root / "galerie").glob("img-9-*")), [])
        self.assertEqual(self.g.list()["items"], [])

class ImagesHookTest(unittest.TestCase):
    """Images._finish: a completed job goes to on_completed before it is seen finished; a failure there never fails it."""

    def test_the_hook_runs_first_and_never_fails_the_job(self):
        from serve.images import Images
        im = Images.__new__(Images)
        seen = []
        im.on_completed = lambda job: seen.append((job.state, job.finished is not None))
        j = image_job()
        im._finish(j, "completed")
        self.assertEqual((seen, j.state), ([("queued", True)], "completed"))

        def boom(job):
            raise RuntimeError("disk full")
        im.on_completed = boom
        j2 = image_job()
        im._finish(j2, "completed")
        self.assertEqual(j2.state, "completed")
        im._finish(image_job(), "failed", "x")                              # not completed: no call
        self.assertEqual(len(seen), 1)


class RouteTest(unittest.TestCase):
    def setUp(self):
        from serve.engine.mock import MockEngine
        from serve.frontend import ChatTemplate
        from serve.handler import serve
        from serve.router import Router
        from serve.service import Service
        from serve.util.text import ByteTokenizer
        self.tmp = Path(tempfile.mkdtemp(prefix="lapilli-galerie-route-"))
        self.addCleanup(shutil.rmtree, self.tmp)
        tok = ByteTokenizer()
        tpl = ChatTemplate.from_file(ROOT / "serve/chat_template.jinja")
        self.router = Router([Service(MockEngine(tok, ["Hello."], max_context=4096), tok, tpl, model_name="main")])
        self.router.page_conversations = C.PageConversations(self.tmp / "lapilli-page")
        self.router.page_gallery = G.PageGallery(self.tmp / "lapilli-page", self.router.page_conversations)
        httpd = serve(self.router, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        self.base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(self, path, body, origin=None, raw=False):
        h = {"Content-Type": "application/json", **({"Origin": origin} if origin else {})}
        r = urllib.request.Request(self.base + path, data=json.dumps(body).encode(), headers=h)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                data = resp.read()
                return resp.status, (data, resp.headers.get("Content-Type")) if raw else json.loads(data)
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_routes(self):
        with urllib.request.urlopen(self.base + "/metrics", timeout=30) as resp:
            self.assertEqual(json.loads(resp.read())["galerie"]["n"], 0)
        self.assertEqual(self.post("/api/galerie/list", {})[0], 409)
        self.post("/api/conversations/share", {"on": True})
        self.router.page_gallery.add_job(image_job(n=1))
        iid = "img-3-1764540000-0"
        self.assertEqual(self.post("/api/galerie/list", {}, "http://evil.example")[0], 403)
        code, body = self.post("/api/galerie/list", {})
        self.assertEqual((code, [i["id"] for i in body["items"]]), (200, [iid]))
        code, (data, mime) = self.post("/api/galerie/fichier", {"id": iid, "kind": "vignette"}, raw=True)
        self.assertEqual((code, mime, data[:4]), (200, "image/webp", b"RIFF"))
        self.assertEqual(self.post("/api/galerie/fichier", {"id": iid, "kind": "image"}, "http://evil.example")[0], 403)
        code, body = self.post("/api/galerie/fichier", {"id": iid, "kind": "video"})
        self.assertEqual((code, body["error"]["message"]), (404, "this item has no video here"))
        item = {"id": "img-9-1764000000-0", "cree": 1764000005000, "prompt": "a cat", "modele": "base"}
        self.assertEqual(self.post("/api/galerie/put", {"item": item, "files": {"image": base64.b64encode(png(64, 64)).decode()}})[1]["kept"], "page")
        self.assertEqual(self.post("/api/galerie/delete", {"id": iid})[1]["deleted"]["id"], iid)
        self.assertEqual(self.post("/api/galerie/restore", {"id": iid})[1]["restored"]["id"], iid)
        with urllib.request.urlopen(self.base + "/metrics", timeout=30) as resp:
            self.assertEqual(json.loads(resp.read())["galerie"]["n"], 2)
        self.assertEqual(self.post("/api/galerie/nothing", {})[0], 404)


if __name__ == "__main__":
    unittest.main()
