"""(Lapilli) The conversations of the server's own page, kept by the server when its switch is on (About > Page settings,
"Keep conversations and images on the server"; the Images tab's gallery follows the same switch, serve/page_gallery.py):
every device that opens the page then sees the same list and can go on with any of its conversations. Off, the default, each
browser keeps its own (the page's localStorage) and nothing is written here.

On disk, in the server's folder (serve.engine.modelfile.cache_root(), where the page's engine settings are kept per model):
  lapilli-page/state.json              the switch, the period it was turned on in, the conversations deleted
  lapilli-page/conversations/<id>.json  one file per conversation, as the page keeps it (its messages, the images attached
                                        to them)
  lapilli-page/galerie/…                the Images tab's gallery (serve/page_gallery.py)
Turned on, the switch starts a new period: each browser's own conversations join the server's list once in it (the newer
copy of a conversation wins). A conversation deleted here stays deleted: a browser that still holds it in its own list
cannot bring it back by sending it again; only a change made after its deletion, or the page's Undo, does. Every change
moves `rev` (a time in milliseconds, so it only grows, a restart included: a page drops a reading older than what it
knows), which /metrics publishes, so every open page reads the list again within a second; each row of the list carries
the conversation's `empreinte` (its content's SHA-256, 16 digits): a page reads again only the conversations that changed."""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path

ID_RE = re.compile(r"[a-z0-9]{1,64}")
MAX_CONVERSATIONS = 1000
MAX_BYTES = 64 << 20           # one conversation, the images attached to it included
MAX_GET = 100                  # conversations read in one request
MAX_DELETED = 5000             # deletions remembered; the oldest are forgotten first
TITLE_MAX = 200


class ConversationError(ValueError):
    """A request the store refuses; `status` is the HTTP status that answers it."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _write(path: Path, body: bytes) -> None:
    """`body` into `path` at once: a temporary file beside it, then a rename over it."""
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


def _print(body: bytes) -> str:
    """A conversation's content as the list shows it: the SHA-256 of its file, 16 digits."""
    return hashlib.sha256(body).hexdigest()[:16]


def _time(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0


class PageConversations:
    def __init__(self, root):
        self.root = Path(root)
        self.dir = self.root / "conversations"
        self._lock = threading.Lock()
        self.rev = int(time.time() * 1000)
        self._index: dict[str, dict] | None = None   # id -> its row of the list, read from the files on first use
        state = self._read_state()
        self.shared = state.get("shared") is True
        self.period = state["period"] if isinstance(state.get("period"), str) else None
        d = state.get("deleted")
        self.deleted = {k: float(v) for k, v in d.items() if ID_RE.fullmatch(k) and _time(v)} if isinstance(d, dict) else {}

    # ---- the switch
    def view(self) -> dict:
        """What /metrics publishes: whether the server keeps the conversations, the period, the list's revision; while it
        keeps them, how many and their bytes (About says it)."""
        with self._lock:
            return self._view()

    def _view(self) -> dict:                 # the lock held
        out = {"shared": self.shared, "period": self.period if self.shared else None, "rev": self.rev}
        if self.shared:
            rows = self._rows()
            out.update(n=len(rows), octets=sum(r["octets"] for r in rows.values()))
        return out

    def share(self, on) -> dict:
        """Turn the switch on or off, for every page of this server. On, a new period: each browser's own list joins once."""
        if not isinstance(on, bool):
            raise ConversationError(400, "on: true or false")
        with self._lock:
            if on != self.shared:
                before = (self.shared, self.period)
                self.shared, self.period = on, secrets.token_hex(6) if on else self.period
                try:
                    self._save_state()
                except ConversationError:
                    self.shared, self.period = before     # not kept on disk: not turned either
                    raise
                self._bump()
            return self._view()

    # ---- the conversations
    def list(self) -> dict:
        """Every conversation kept, the most recent first, without its messages; and the ids deleted here."""
        with self._lock:
            self._need_shared()
            rows = sorted(self._rows().values(), key=lambda r: (-r["modifie"], r["id"]))
            return {**self._view(), "conversations": rows, "deleted": sorted(self.deleted)}

    def get(self, ids) -> dict:
        """The conversations named, whole (those the server does not hold are left out), and the `empreinte` of each."""
        if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
            raise ConversationError(400, "ids: a list of conversation ids")
        if len(ids) > MAX_GET:
            raise ConversationError(400, f"at most {MAX_GET} conversations at a time")
        with self._lock:
            self._need_shared()
            out, prints = [], {}
            for cid in dict.fromkeys(ids):
                got = self._read_bytes(cid) if ID_RE.fullmatch(cid) else None
                if got is not None:
                    out.append(got[0])
                    prints[cid] = _print(got[1])
            return {"conversations": out, "empreintes": prints, "rev": self.rev}

    def put(self, conversation, merge=False) -> dict:
        """Keep `conversation` (the page's object: id, titre, modifie, messages...). With `merge` (a browser's own list joining
        the server's), a copy no newer than the server's, or than its deletion here, changes nothing."""
        if not isinstance(merge, bool):
            raise ConversationError(400, "merge: true or false")
        cid, when = self._check(conversation)
        body = json.dumps(conversation, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(body) > MAX_BYTES:
            raise ConversationError(413, f"a conversation holds at most {MAX_BYTES >> 20} MB on the server, its images included")
        with self._lock:
            self._need_shared()
            rows = self._rows()
            if merge and cid in self.deleted and self.deleted[cid] >= when:
                return {"kept": "deleted", "rev": self.rev}
            if merge and cid in rows and rows[cid]["modifie"] >= when:
                return {"kept": "server", "rev": self.rev}
            if cid not in rows and len(rows) >= MAX_CONVERSATIONS:
                raise ConversationError(409, f"the server keeps at most {MAX_CONVERSATIONS} conversations: delete some first")
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                _write(self.dir / f"{cid}.json", body)
            except OSError as e:
                raise ConversationError(500, f"the conversation could not be written: {e}") from None
            rows[cid] = self._row(cid, conversation, body)
            self._bump()
            if self.deleted.pop(cid, None) is not None:   # deleted, now sent back (Undo, or a change made after)
                self._save_state()
            return {"kept": "page", "rev": self.rev, "empreinte": rows[cid]["empreinte"]}

    def delete(self, cid) -> dict:
        """Delete a conversation; the answer holds it whole (the page's Undo sends it back)."""
        if not isinstance(cid, str) or not ID_RE.fullmatch(cid):
            raise ConversationError(400, "id: a conversation id")
        with self._lock:
            self._need_shared()
            gone = self._read(cid)
            try:
                (self.dir / f"{cid}.json").unlink()
            except FileNotFoundError:
                pass
            except OSError as e:
                raise ConversationError(500, f"the conversation could not be deleted: {e}") from None
            row = self._rows().pop(cid, None)
            # deleted after the newest change seen: no older copy brings it back
            newest = max((row or {}).get("modifie", 0), gone["modifie"] if gone and _time(gone.get("modifie")) else 0)
            self.deleted[cid] = max(time.time() * 1000, newest + 1)
            if len(self.deleted) > MAX_DELETED:
                for k in sorted(self.deleted, key=self.deleted.get)[:len(self.deleted) - MAX_DELETED]:
                    del self.deleted[k]
            self._bump()
            self._save_state()
            return {"deleted": gone, "rev": self.rev}

    # ---- inside
    def _need_shared(self):
        if not self.shared:
            raise ConversationError(409, "this server does not keep the page's conversations and images: each browser keeps "
                                         "its own (About > Page settings)")

    @staticmethod
    def _check(c) -> tuple[str, float]:
        if not isinstance(c, dict):
            raise ConversationError(400, "conversation: a JSON object")
        cid = c.get("id")
        if not isinstance(cid, str) or not ID_RE.fullmatch(cid):
            raise ConversationError(400, "conversation.id: 1 to 64 lowercase letters and digits")
        if not _time(c.get("modifie")):
            raise ConversationError(400, "conversation.modifie: a time in milliseconds")
        if not isinstance(c.get("messages"), list):
            raise ConversationError(400, "conversation.messages: a list")
        t = c.get("titre")
        if t is not None and (not isinstance(t, str) or len(t) > TITLE_MAX):
            raise ConversationError(400, f"conversation.titre: a text of at most {TITLE_MAX} characters")
        return cid, float(c["modifie"])

    @staticmethod
    def _row(cid, c, body: bytes) -> dict:
        t = c.get("titre")
        return {"id": cid, "titre": t if isinstance(t, str) else "", "modifie": c["modifie"] if _time(c.get("modifie")) else 0,
                "octets": len(body), "empreinte": _print(body)}

    def _read_bytes(self, cid) -> tuple[dict, bytes] | None:
        try:
            body = (self.dir / f"{cid}.json").read_bytes()
            c = json.loads(body.decode("utf-8"))
        except (OSError, ValueError):
            return None
        return (c, body) if isinstance(c, dict) else None

    def _read(self, cid) -> dict | None:
        got = self._read_bytes(cid)
        return got[0] if got else None

    def _rows(self) -> dict:
        if self._index is None:
            rows = {}
            if self.dir.is_dir():
                for f in self.dir.glob("*.json"):
                    got = self._read_bytes(f.stem) if ID_RE.fullmatch(f.stem) else None
                    if got is not None:          # a file that cannot be read is left as it is, out of the list
                        rows[f.stem] = self._row(f.stem, *got)
            self._index = rows
        return self._index

    def _read_state(self) -> dict:
        try:
            s = json.loads((self.root / "state.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return s if isinstance(s, dict) else {}

    def _save_state(self):
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            _write(self.root / "state.json", json.dumps({"shared": self.shared, "period": self.period,
                                                         "deleted": self.deleted}).encode("utf-8"))
        except OSError as e:
            raise ConversationError(500, f"the server's conversation state could not be written: {e}") from None

    def _bump(self):
        self.rev = max(int(time.time() * 1000), self.rev + 1)
