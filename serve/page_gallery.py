"""(Lapilli) The Images tab's gallery, kept by the server while the page's switch is on (About > Page settings, "Keep
conversations and images on the server"; serve/page_conversations.py holds the switch): every device that opens the page
sees the same images and videos. Off, each browser keeps its own (the page's IndexedDB) and nothing is written here.

On disk, beside the conversations (<root>/galerie): for each item <id>.json (what the page shows: its prompt, model, size,
steps, guidance, seed, the job's time; a video's frames, fps and sound) and its files: <id>.png (an image), <id>.mp4 and
<id>.jpg (a video and its first frame), <id>.webp (the thumbnail the server makes, 480 px on its longest side, as the page
makes its own). An image the page makes goes in when its job finishes (Images.on_completed), before the page can see the job
finished; an item of a browser's own gallery joins once per period (put). A deleted item goes to the trash
(<root>/galerie/.corbeille) for an hour, for the page's Undo; past that it is gone. Every change moves `rev` (a time in
milliseconds, as the conversations')."""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path

from serve.page_conversations import ConversationError

ID_RE = re.compile(r"[a-z0-9-]{1,96}")
KINDS = {"image": (".png", "image/png"), "video": (".mp4", "video/mp4"), "affiche": (".jpg", "image/jpeg"),
         "vignette": (".webp", "image/webp")}
THUMB = 480                    # the thumbnail's longest side, as the page's (lapilli-images.js, faireVignette)
MAX_ITEMS = 5000
MAX_BYTES = 256 << 20          # one item's files together (a long video), as the server's request limit
TRASH_S = 3600                 # a deleted item stays in the trash this long, for the page's Undo
MAX_DELETED = 20000
TEXT_MAX = 4000                # a prompt, as serve/images.py takes it
META = {"travail": str, "index": int, "nombre": int, "cree": (int, float), "prompt": str, "negatif": str, "modele": str,
        "largeur": int, "hauteur": int, "etapes": (int, float), "guidage": (int, float), "graine": int, "refs": int,
        "duree": (int, float), "images": int, "fps": (int, float), "son": bool, "video": bool}


def _write(path: Path, body: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(body)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def thumbnail(data: bytes) -> bytes | None:
    """A WebP of at most THUMB px on its longest side (quality 86, as the page's), or None when Pillow cannot read it."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            im = im.convert("RGB")
            im.thumbnail((THUMB, THUMB), getattr(Image, "Resampling", Image).LANCZOS)   # Pillow 9.1+ and older ones
            out = io.BytesIO()
            im.save(out, "WEBP", quality=86)
            return out.getvalue()
    except Exception:                      # no thumbnail: the page shows the image itself, as its own fallback does
        return None


def _clean_meta(item) -> dict:
    """What the page sends about an item, checked: only the fields it shows, each of its type; ConversationError otherwise."""
    if not isinstance(item, dict):
        raise ConversationError(400, "item: a JSON object")
    iid = item.get("id")
    if not isinstance(iid, str) or not ID_RE.fullmatch(iid):
        raise ConversationError(400, "item.id: 1 to 96 lowercase letters, digits and dashes")
    out = {"id": iid}
    for k, t in META.items():
        v = item.get(k)
        if v is None:
            continue
        if isinstance(v, bool) and t is not bool:
            raise ConversationError(400, f"item.{k}: not a boolean")
        if not isinstance(v, t):
            raise ConversationError(400, f"item.{k}: of the wrong type")
        if isinstance(v, str) and len(v) > TEXT_MAX:
            raise ConversationError(400, f"item.{k}: {TEXT_MAX} characters at most")
        out[k] = v
    if not isinstance(out.get("cree"), (int, float)) or out["cree"] < 0:
        raise ConversationError(400, "item.cree: a time in milliseconds")
    return out


class PageGallery:
    def __init__(self, root, switch):
        self.root = Path(root)
        self.dir = self.root / "galerie"
        self.trash = self.dir / ".corbeille"
        self.switch = switch                 # serve/page_conversations.PageConversations: the switch, and its period
        self._lock = threading.Lock()
        self.rev = int(time.time() * 1000)
        self._index: dict[str, dict] | None = None
        state = self._read_state()
        d = state.get("deleted")
        self.deleted = {k: float(v) for k, v in d.items() if ID_RE.fullmatch(k) and isinstance(v, (int, float))
                        and not isinstance(v, bool)} if isinstance(d, dict) else {}
        self._purge()                        # at start, the trash's items past their hour go

    # ---- what /metrics publishes
    def view(self) -> dict:
        with self._lock:
            rows = self._rows() if self.switch.shared else {}
            return {"rev": self.rev, "n": len(rows), "videos": sum(1 for r in rows.values() if r.get("video")),
                    "octets": sum(r["octets"] for r in rows.values())}

    # ---- an image or a video the page made (Images.on_completed, before the job is seen finished)
    def add_job(self, job) -> int:
        """The finished job's images (or its video) into the gallery, as the page's own gallery keeps them; the number of
        items kept (0 while the switch is off, or for a job another program asked for)."""
        if not self.switch.shared or getattr(job, "source", "page") != "page":
            return 0
        from serve.images import MODELS
        p = job.params or {}
        m = MODELS.get(p.get("model") or "turbo", {})
        seed = p.get("seed")
        base = {"travail": job.id, "cree": int((job.finished or time.time()) * 1000), "prompt": p.get("prompt") or "",
                "negatif": p.get("negative_prompt") or "", "modele": p.get("model") or "turbo", "largeur": p.get("width"),
                "hauteur": p.get("height"), "etapes": p.get("steps") if p.get("steps") is not None else m.get("steps"),
                "guidage": p.get("cfg") if p.get("cfg") is not None else m.get("cfg"), "refs": len(p.get("refs") or []),
                "duree": round(job.finished - job.created, 1) if job.finished and job.created else None}
        items = []
        if job.video is not None:
            info = job.video_info or {}
            files = {"video": job.video}
            if job.poster:
                files["affiche"] = job.poster
            items.append(({**base, "id": f"{job.id}-0", "index": 0, "nombre": 1, "video": True,
                           "graine": seed if isinstance(seed, int) and seed >= 0 else None,
                           "images": info.get("frames") or p.get("frames"), "fps": info.get("fps") or m.get("fps") or 24,
                           "son": bool(info.get("audio"))}, files))
        else:
            for i, b64 in enumerate(job.images or []):
                try:
                    png = base64.b64decode(b64)
                except (binascii.Error, ValueError):
                    continue
                items.append(({**base, "id": f"{job.id}-{i}", "index": i, "nombre": len(job.images),
                               "graine": seed + i if isinstance(seed, int) and seed >= 0 else None}, {"image": png}))
        with self._lock:
            if not self.switch.shared:
                return 0
            for meta, files in items:
                self._store({k: v for k, v in meta.items() if v is not None}, files)
            if items:
                self._bump()
        return len(items)

    # ---- the routes (from the server's own page)
    def list(self) -> dict:
        with self._lock:
            self.switch._need_shared()
            rows = sorted(self._rows().values(), key=lambda r: (-r.get("cree", 0), r.get("travail", ""), r.get("index", 0)))
            return {"shared": True, "rev": self.rev, "items": rows, "deleted": sorted(self.deleted)}

    def fichier(self, iid, kind) -> tuple[bytes, str]:
        """One file of an item, and its type."""
        if not isinstance(iid, str) or not ID_RE.fullmatch(iid) or kind not in KINDS:
            raise ConversationError(400, "id and kind: " + ", ".join(KINDS))
        with self._lock:
            self.switch._need_shared()
            try:
                data = (self.dir / f"{iid}{KINDS[kind][0]}").read_bytes()
            except OSError:
                raise ConversationError(404, f"this item has no {kind} here") from None
            return data, KINDS[kind][1]

    def put(self, item, files) -> dict:
        """An item of a browser's own gallery joining the server's, with its files (base64). An item never changes (its id is
        its job's): one the server holds, or deleted here after it was made, changes nothing."""
        meta = _clean_meta(item)
        if not isinstance(files, dict) or not files or set(files) - set(KINDS):
            raise ConversationError(400, "files: an object of " + ", ".join(KINDS))
        raw = {}
        for k, v in files.items():
            if not isinstance(v, str):
                raise ConversationError(400, f"files.{k}: base64")
            try:
                raw[k] = base64.b64decode(v, validate=True)
            except (binascii.Error, ValueError):
                raise ConversationError(400, f"files.{k}: base64") from None
        if "image" not in raw and "video" not in raw:
            raise ConversationError(400, "files: an image or a video")
        if sum(len(v) for v in raw.values()) > MAX_BYTES:
            raise ConversationError(413, f"an item holds at most {MAX_BYTES >> 20} MB on the server")
        meta["video"] = "video" in raw
        with self._lock:
            self.switch._need_shared()
            rows = self._rows()
            iid = meta["id"]
            if iid in self.deleted and self.deleted[iid] >= meta["cree"]:
                return {"kept": "deleted", "rev": self.rev}
            if iid in rows:
                return {"kept": "server", "rev": self.rev}
            if iid not in rows and len(rows) >= MAX_ITEMS:
                raise ConversationError(409, f"the server keeps at most {MAX_ITEMS} images and videos: delete some first")
            self._store(meta, raw)
            self._bump()
            return {"kept": "page", "rev": self.rev}

    def delete(self, iid) -> dict:
        """Into the trash for an hour (restore brings it back), deleted for every device."""
        if not isinstance(iid, str) or not ID_RE.fullmatch(iid):
            raise ConversationError(400, "id: an item id")
        with self._lock:
            self.switch._need_shared()
            self._purge()
            rows = self._rows()
            row = rows.get(iid)
            if row is not None:
                try:
                    self.trash.mkdir(parents=True, exist_ok=True)
                    _write(self.trash / f"{iid}.quand", str(time.time()).encode())
                except OSError as e:
                    raise ConversationError(500, f"the item could not be deleted: {e}") from None
                self._move_all(self._files_of(iid), self.trash, "be deleted", self.trash / f"{iid}.quand")
                rows.pop(iid, None)                 # out of the list once its files are in the trash, not before
            self.deleted[iid] = max(time.time() * 1000, (row or {}).get("cree", 0) + 1)
            if len(self.deleted) > MAX_DELETED:
                for k in sorted(self.deleted, key=self.deleted.get)[:len(self.deleted) - MAX_DELETED]:
                    del self.deleted[k]
            self._bump()
            self._save_state()
            return {"deleted": row, "rev": self.rev}

    def restore(self, iid) -> dict:
        """Back from the trash (the page's Undo)."""
        if not isinstance(iid, str) or not ID_RE.fullmatch(iid):
            raise ConversationError(400, "id: an item id")
        with self._lock:
            self.switch._need_shared()
            files = [f for f in self.trash.glob(f"{iid}.*") if f.suffix != ".quand"] if self.trash.is_dir() else []
            if not any(f.name == f"{iid}.json" for f in files):
                raise ConversationError(404, "this item is no longer in the trash")
            self.dir.mkdir(parents=True, exist_ok=True)
            self._move_all(files, self.dir, "come back from the trash")
            try:
                (self.trash / f"{iid}.quand").unlink()
            except OSError:
                pass
            self._index = None                  # read again: its row comes back with its files
            self.deleted.pop(iid, None)
            self._bump()
            self._save_state()
            return {"restored": self._rows().get(iid), "rev": self.rev}

    # ---- inside
    def _store(self, meta: dict, raw: dict) -> None:
        source = raw.get("affiche") or raw.get("image")
        if "vignette" not in raw and source:
            t = thumbnail(source)
            if t:
                raw = {**raw, "vignette": t}
        written = []
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            for k, data in raw.items():
                written.append(self.dir / f"{meta['id']}{KINDS[k][0]}")
                _write(written[-1], data)
            body = json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            written.append(self.dir / f"{meta['id']}.json")
            _write(written[-1], body)
        except OSError as e:
            for f in written:                       # no file left without its item (a full disk, say)
                try:
                    f.unlink()
                except OSError:
                    pass
            raise ConversationError(500, f"the item could not be written: {e}") from None
        self._rows()[meta["id"]] = self._row(meta)

    def _move_all(self, files: list, dest: Path, what: str, also: Path | None = None) -> None:
        """Every file of an item into dest, or none: Windows refuses to move a file another program holds open (an antivirus
        reading a new file, say); the ones already moved go back, `also` (the trash's time) is removed, and the request fails
        with the reason. Never half an item in the gallery and half in the trash."""
        done = []
        try:
            for f in files:
                os.replace(f, dest / f.name)
                done.append(f)
        except OSError as e:
            for f in reversed(done):
                try:
                    os.replace(dest / f.name, f)
                except OSError:
                    pass
            if also is not None:
                try:
                    also.unlink()
                except OSError:
                    pass
            raise ConversationError(500, f"the item could not {what}: {e}") from None

    def _files_of(self, iid) -> list[Path]:
        return [self.dir / f"{iid}{ext}" for ext, _ in [*KINDS.values(), (".json", "")] if (self.dir / f"{iid}{ext}").is_file()]

    def _row(self, meta: dict) -> dict:
        iid = meta["id"]
        h = hashlib.sha256()
        size, have = 0, []
        for k, (ext, _) in KINDS.items():
            f = self.dir / f"{iid}{ext}"
            if f.is_file():
                st = f.stat()
                size += st.st_size
                have.append(k)
                h.update(f"{k}:{st.st_size}:{st.st_mtime_ns};".encode())
        return {**meta, "fichiers": have, "octets": size, "empreinte": h.hexdigest()[:16]}

    def _rows(self) -> dict:
        if self._index is None:
            rows = {}
            if self.dir.is_dir():
                for f in self.dir.glob("*.json"):
                    if not ID_RE.fullmatch(f.stem):
                        continue
                    try:
                        meta = json.loads(f.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue            # a file that cannot be read stays as it is, out of the list
                    if isinstance(meta, dict) and meta.get("id") == f.stem:
                        rows[f.stem] = self._row(meta)
            self._index = rows
        return self._index

    def _purge(self) -> None:
        """The trash's items older than TRASH_S go for good."""
        if not self.trash.is_dir():
            return
        now = time.time()
        for q in self.trash.glob("*.quand"):
            try:
                when = float(q.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                when = 0.0
            if now - when > TRASH_S:
                for f in self.trash.glob(f"{q.stem}.*"):
                    try:
                        f.unlink()
                    except OSError:
                        pass

    def _read_state(self) -> dict:
        try:
            s = json.loads((self.root / "galerie.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return s if isinstance(s, dict) else {}

    def _save_state(self) -> None:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            _write(self.root / "galerie.json", json.dumps({"deleted": self.deleted}).encode("utf-8"))
        except OSError as e:
            raise ConversationError(500, f"the gallery's state could not be written: {e}") from None

    def _bump(self) -> None:
        self.rev = max(int(time.time() * 1000), self.rev + 1)
