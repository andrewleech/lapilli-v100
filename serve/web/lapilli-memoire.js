/* (Lapilli, v0.18) What this browser keeps for the page, under "lapilli.": the conversations, the settings, the key.
 *
 * A browser that blocks storage (cookies refused) keeps nothing: what the page writes then lasts until it closes, in `bloquee`.
 */
"use strict";

const memoire = {
  bloquee: null,                                     // a Map, from the first reading such a browser refuses
  pleine: false,                                     // the last writing of the conversations found no room
  texte(k) {
    try { return localStorage.getItem("lapilli." + k); } catch (e) { return (this.bloquee ??= new Map()).get(k) ?? null; }
  },
  lire(k, d) {
    const v = this.texte(k);
    try { return v === null ? d : JSON.parse(v); } catch (e) { return d; }
  },
  /** The conversations, and whether a page of v0.17 or before wrote them (`vieille`): this one's text begins with a space, which JSON ignores.
   *  That page hears of no deletion: what was deleted here is left out of its list, unless it went on there since. */
  conversations() {
    const vieille = /^\S/.test(this.texte("conversations") || ""), liste = this.lire("conversations", []);
    if (!vieille || !Array.isArray(liste)) return {vieille, liste};
    const quand = new Map((this.lire("supprimee", null) || {}).toutes);
    return {vieille, liste: liste.filter((c) => !(c?.modifie <= quand.get(c?.id)))};
  },
  /** A conversation deleted here (or back, `oui` false): the browser's other tabs remove it too. */
  supprimee(id, oui = true) {
    const t = Date.now(), autres = ((this.lire("supprimee", null) || {}).toutes || []).filter((s) => s[0] !== id);
    this.ecrire("supprimee", {id: oui ? id : null, t, toutes: (oui ? [...autres, [id, t]] : autres).slice(-200)});
  },
  /** False when there is no room left. `tri` is JSON.stringify's: what is not written. */
  ecrire(k, v, tri) {
    let t, place = true;
    try { t = (k === "conversations" ? " " : "") + JSON.stringify(v, tri); localStorage.setItem("lapilli." + k, t); } catch (e) {
      if (this.bloquee && t !== undefined) this.bloquee.set(k, t); else place = false;
    }
    if (k === "conversations") this.pleine = !place;
    return place;
  },
  /** Where it is kept: `phrase`, unless this browser blocks storage. */
  dit(phrase) {
    return this.bloquee ? tr("Only until this page closes: this browser blocks storage.",
      "Jusqu'à la fermeture de la page seulement\u00a0: ce navigateur bloque le stockage.") : phrase;
  },
  /** What a reload does to the conversations. `serveur`: what the server keeps of them (lapilli.js's Partage). */
  rechargee(serveur) {
    if (serveur.manque()) return tr("Your last changes are not on the server: reloading loses them.",
      "Tes derniers changements ne sont pas sur le serveur\u00a0: en rechargeant, tu les perds.");
    if (serveur.actif() || serveur.attente()) return tr("Your conversations are kept by the server.", "Tes conversations sont gardées par le serveur.");
    return this.pleine || convs.some((c) => tropGrandes.has(c)) ? tr("Browser storage is full: reloading loses what it could not keep.",
      "Stockage du navigateur plein\u00a0: en rechargeant, tu perds ce qu'il n'a pas pu garder.")
      : this.bloquee ? tr("This browser blocks storage: reloading loses the conversations of this page.",
        "Ce navigateur bloque le stockage\u00a0: en rechargeant, tu perds les conversations de cette page.")
        : tr("Your conversations stay in this browser.", "Tes conversations restent dans ce navigateur.");
  },
};

/* (v0.19) What is typed and not sent yet: this tab keeps it when the page is reloaded (F5, a new version of it). */
try { document.getElementById("saisie").value = sessionStorage.getItem("lapilli.saisie") || ""; } catch (e) { /* this browser blocks storage */ }
addEventListener("pagehide", () => {
  try { sessionStorage.setItem("lapilli.saisie", $("saisie").value); } catch (e) { /* the same, or longer than there is room for */ }
});

/** False in a browser that hides from a page what it draws, against trackers (Firefox's resistFingerprinting, on in LibreWolf): what is
 *  read back is noise, and no error says so. An image is then used as its file is. */
const toileFidele = () => {
  const cx = document.createElement("canvas").getContext("2d");
  cx.fillStyle = "#404040"; cx.fillRect(0, 0, 4, 1);
  return cx.getImageData(0, 0, 4, 1).data.every((v, i) => i % 4 === 3 || Math.abs(v - 64) < 9);
};

/* (v0.19) A conversation that has no room here even alone, its images apart (a very long text; another program of this address, which takes
 * the room), with what this browser last kept of it, or null. The others keep their place: to remove them would not make enough. */
const tropGrandes = new WeakMap(), placees = () => convs.map((c) => (tropGrandes.has(c) ? tropGrandes.get(c) : c)).filter((c) => c);
function tropGrande(c) {
  const la = memoire.lire("conversations", []), sansImages = (cle, v) => (cle === "image" ? null : v);
  if (!c || JSON.stringify([c], sansImages).length <= JSON.stringify(la).length || memoire.ecrire("conversations", [c], sansImages)) return false;
  tropGrandes.set(c, la.find((x) => x.id === c.id) || null);
  return true;
}
/** The oldest one gives its place up: false when there is one left. */
function retirerAncienne() {
  const l = convs.filter((c) => tropGrandes.get(c) !== null), c = l.pop();
  if (!l.length) return false;
  if (tropGrandes.has(c)) tropGrandes.set(c, null); else convs.splice(convs.indexOf(c), 1);
  return true;
}

/** What another tab of this browser wrote joins this page's conversations. Each tab writes its whole list: the last one to write dropped
 *  what the others had begun. One this page is writing stays as it is here, and one missing there stays too: that tab may not know it (a
 *  deletion is told apart, below). */
function joindreConvs(autres) {
  if (Partage.actif() || Partage.attente() || !Array.isArray(autres)) return;                // the server keeps them
  const ici = new Map(convs.map((c) => [c.id, c])), ecrite = (enCours || compactage || {}).c;
  let change = false, ouverte = false;
  for (const a of autres) {
    const c = ici.get(a.id);
    if (c && (c === ecrite || !(a.modifie > c.modifie))) continue;
    nettoyerConv(a);
    if (c) Object.assign(c, a); else convs.push(a);
    change = true;
    if (a.id === courante) ouverte = true;
  }
  if (!change) return;
  convs.sort((a, b) => b.modifie - a.modifie);
  dessinerConvs();
  if (ouverte) dessinerFil();
}
/** A tab still open on the page of v0.17 writes its own list over the others': what was begun here since was gone from the browser. Both lists,
 *  joined, are then written again, whole or not at all (no room). This page's own writing is never answered: two tabs cannot go on so. */
function relireConvs() {
  const {vieille, liste} = memoire.conversations();
  joindreConvs(liste);
  if (vieille && !Partage.actif() && !Partage.attente()) memoire.ecrire("conversations", placees(), avertiImages && sansElles);   // (as garderConvs)
}
addEventListener("storage", (e) => {
  if (typeof convs === "undefined") return;          // lapilli.js, still on its way, reads them all as it starts
  if (e.key === "lapilli.conversations") relireConvs();
  if (e.key !== "lapilli.supprimee" || !e.newValue || Partage.actif() || Partage.attente()) return;
  const {id} = JSON.parse(e.newValue), i = convs.findIndex((c) => c.id === id);
  if (i < 0 || convs[i] === (enCours || compactage || {}).c) return;
  convs.splice(i, 1);
  if (courante === id) {
    courante = null; dessinerFil();
    annonce("info", tr("Conversation deleted in another tab", "Conversation supprimée dans un autre onglet"), "", 5000);
  }
  dessinerConvs();
});
addEventListener("pageshow", (e) => { if (e.persisted) relireConvs(); });    // left, then come back to: it heard nothing
