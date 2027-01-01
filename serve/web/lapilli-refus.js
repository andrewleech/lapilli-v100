/* (Lapilli) When the server says no.
 *
 * refus() is what the page says of a refused request: a known refusal in plain words, any other in the server's own.
 * Pause (v0.18) is a server that another program paused (POST /pause) or put to sleep (POST /sleep) to have the GPUs: it refuses what it
 * is asked until it is resumed (POST /wake), and /metrics says so ("given"). The page said "Idle", offered Load, and answered a message
 * with "The engine is starting or restarting: try again in a moment." The pill and the Monitor now say Paused, and About > Models says why,
 * with a Resume button.
 * Api (v0.18) is where the page finds the client APIs when it has a port of its own (--web-port), and what it says when they do not answer.
 */
"use strict";

/** Where the client APIs are: the chat, the figures, the tokenizer. With --web-port the page has its own port and they keep the server's,
 *  whose address the server writes in the page (window.BT_API_ORIGIN); without it they are beside the page. The page's own routes stay
 *  where it was opened: serve/web_port.py has the side of each. */
const Api = (() => {
  let avis = null;
  const ailleurs = () => (typeof window !== "undefined" && window.BT_API_ORIGIN) || "";
  const base = () => ailleurs().replace(/\/$/, "") || location.origin;
  /** No answer at all from the API while the page's own port answers: the pill's "Server unreachable" is half the truth. Its address is
   *  said, and what may keep it shut: a certificate this browser has not accepted there yet; else an address other devices cannot reach. */
  async function perdue(e) {
    if (!ailleurs() || avis || e.statut) return;
    try { if (!(await fetch("health", {cache: "no-store"})).ok) return; } catch (x) { return; }      // the whole server is away
    if (echecs < 3 || avis) return;
    avis = annonce("alerte", tr("The model does not answer this device", "Le modèle ne répond pas à cet appareil"),
      tr(`This page works, but messages go to ${base()}, which does not answer. `, `La page marche, mais les messages vont à ${base()}, qui ne répond pas. `) + (location.protocol === "https:"
        ? tr("Open that address once: the browser may ask you to accept its certificate there too.", "Ouvre cette adresse une fois\u00a0: le navigateur demande peut-être d'y accepter aussi le certificat.")
        : tr("The server may answer there on its own machine only, or a firewall is in the way.", "Le serveur n'y répond peut-être que sur sa propre machine, ou un pare-feu bloque.")),
      0, {libelle: tr("Open this address", "Ouvrir cette adresse"), dessous: true, faire: () => window.open(`${ailleurs()}health`, "_blank", "noopener")});
  }
  function retrouvee() { if (avis) { avis.remove(); avis = null; } }
  return { vers: (chemin) => ailleurs() + chemin, base, perdue, retrouvee };
})();

// the server's refusal, in plain words when it is a known one; otherwise its own message, as is
async function refus(r) {
  let code = "", message = "";
  try {
    const j = await r.json();
    const e = (j && j.error) || j || {};
    code = e.code || e.type || ""; message = e.message || e.detail || j.detail || "";
  } catch (e) { /* not JSON */ }
  const connus = {
    401: tr("This server requires an API key: add it under About.", "Ce serveur demande une clé d'API\u00a0: ajoute-la dans «\u00a0À propos\u00a0»."),
    403: tr("The server refuses requests coming from this page's address.", "Le serveur refuse les requêtes qui viennent de l'adresse de cette page."),
    503: Pause.phrase503(message),
  };
  let texte = connus[r.status] || "";
  if (code === "context_length_exceeded" || /context/i.test(message) && r.status === 400) texte = tr("The message is too long for the model's context.", "Le message est trop long pour le contexte du modèle.");
  if (code === "model_busy" || r.status === 409 && /busy/i.test(message)) texte = tr("The model is busy with another request.", "Le modèle est occupé par une autre requête.");
  if (code === "not_thinking") texte = tr("Thinking has already finished.", "La réflexion est déjà terminée.");
  if (code === "unknown_request") texte = tr("The server no longer knows this response.", "Le serveur ne connaît plus cette réponse.");
  const err = new Error(texte || tr(`The server returned ${r.status}${message ? `: ${sansPoint(message)}` : ""}.`, `Le serveur a répondu ${r.status}${message ? `\u00a0: ${sansPoint(message)}` : ""}.`));
  err.code = code; err.statut = r.status; err.detail = message; err.pause = r.status === 503 && Pause.refusee(message);
  err.generique = !texte;                         // (v0.16) the sentence is the server's own words (refusLu translates them)
  return err;
}

// (v0.16) a refusal's sentence as refus() made it, with the server's own words in the page's language (SERVEUR_FR) when the
// sentence is theirs: the reason is translated, not the sentence around it. The English page keeps the sentence as it was
function refusLu(e) {
  if (!e || LANGUE !== "fr" || !e.generique || !e.detail) return trServeur(String((e && e.message) || e));   // no answer: the browser's words
  return `Le serveur a répondu ${e.statut}\u00a0: ${sansPoint(trServeur(sansPoint(e.detail)))}.`;
}

/** (v0.19) A streamed answer says why it ends (finish_reason), then "[DONE]". Without either the link was cut, the server gone in the middle
 *  of a word, and the browser says nothing of it: what came is not all of the answer. */
const fluxCoupe = () => new Error(tr("The link to the server was cut before the end.", "La liaison avec le serveur a été coupée avant la fin."));

const Pause = (() => {
  let reprise = null;            // this page's Resume: {apres: null while it is asked, then the reading number at its answer}
  let avis = null;               // the toast of a message the pause refused
  const tenu = (m) => !!(m && m.given) && !(reprise && reprise.apres != null);
  const auRepos = (m) => tenu(m) && ["idle", "unloaded", "asleep"].includes((m.live || {}).state) && !((m.live || {}).queued > 0);
  const refusee = (message) => /^(the server is paused|GPU control is held|the model was put to sleep externally)/.test(message);
  /** A 503's sentence. A start only when the server says so, or says nothing: cards that another program uses, a model that did not start,
   *  a wait over --queue-timeout have their own words, and "try again in a moment" hid them ("" here: the server's are said). */
  const phrase503 = (message) => refusee(message)
    ? tr("This server is paused by another program. When it has finished, resume the server in About > Models.", "Un autre programme a mis ce serveur en pause. Quand il a fini, reprends le serveur dans À propos › Modèles.")
    : !message || /^the (engine|server) is (still )?(starting|checking)|; the next request restarts it$/.test(message)
      ? tr("The engine is starting or restarting: try again in a moment.", "Le moteur démarre ou se relance\u00a0: réessaie dans un instant.") : "";
  /** Why Load and Use wait, in About > Models; "" without a pause. */
  const raison = (m) => (tenu(m) ? tr("This server is paused: resume it first.", "Ce serveur est en pause\u00a0: reprends-le d'abord.") : "");

  // About > Models: what the pause means, and the way out of it. In the page from the first reading, so that a screen reader says it when it comes
  function dessiner(m) {
    if (!$("mo-pause")) {
      const el = document.createElement("div");
      el.className = "pause"; el.id = "mo-pause"; el.setAttribute("role", "status");
      el.innerHTML = `${ic("pause")}<span class="petit" id="mo-pause-texte"></span>` +
        `<button class="btn btn--doux btn--petit" id="mo-reprendre" type="button">${tr("Resume", "Reprendre")}</button>`;
      $("modeles-liste").before(el);
      $("mo-reprendre").onclick = reprendre;
    }
    const la = $("mo-pause").hidden = !tenu(m);
    if (la) return;
    const dit = reprise ? tr("Resuming…", "Reprise…") : tr("Another program paused this server: it refuses new messages. When that program has finished with the GPUs, resume the server here.",
      "Un autre programme a mis ce serveur en pause\u00a0: il refuse les nouveaux messages. Quand ce programme n'a plus besoin des cartes, reprends le serveur ici.");
    if ($("mo-pause-texte").textContent !== dit) $("mo-pause-texte").textContent = dit;      // said once by a screen reader, not every second
    $("mo-reprendre").disabled = !!reprise || echecs >= 3;
  }
  // POST /wake answers once the model that left the GPUs is back on them: a minute, sometimes
  async function reprendre() {
    const montrer = () => { if (mesures) { dessinerModeles(mesures); dessinerPastille(mesures); } };
    resultatModeles = null;
    reprise = {apres: null};
    montrer();
    let r = null, corps = null;
    try {
      r = await fetch("wake", {method: "POST", headers: entetes(true), body: "{}"});
      try { corps = await r.json(); } catch (e) { corps = null; }
    } catch (e) { r = null; }
    if (r && (r.ok || (corps && corps.status === "not loaded"))) {      // "not loaded": the pause was over before the click, nothing was held
      reprise.apres = releveNumero;      // held until a reading that starts after this answer
      resultatModeles = {genre: "ok", texte: tr("Resumed: this server answers again.", "C'est reparti\u00a0: ce serveur répond de nouveau.")};
    } else {
      reprise = null;
      const dit = corps && (corps.reason || (corps.error || {}).message);
      const msg = sansPoint(dit || (r && r.status === 409 ? tr("the engine is in use", "le moteur est occupé") : r ? `HTTP ${r.status}` : tr("the server cannot be reached", "le serveur est injoignable")));
      resultatModeles = {genre: "echec", texte: r && r.status === 401 ? tr("This server requires an API key: add it under Page settings.", "Ce serveur demande une clé d'API\u00a0: ajoute-la dans Réglages de la page.")
        : tr(`Still paused: ${msg}.`, `Toujours en pause\u00a0: ${sansPoint(trServeur(msg))}.`)};
    }
    montrer();
    relever();
  }
  /** The pill, when the pause is what there is to say. The toast of a refused message goes with the pause, or once About > Models says it. */
  function pastille(m) {
    if (avis && (!tenu(m) || Apropos.montre("modeles"))) { avis.remove(); avis = null; }
    if (!auRepos(m)) return false;
    poserPastille(reprise ? "chargement" : "attente", reprise ? tr("Resuming…", "Reprise…") : tr("Paused", "En\u00a0pause"));
    return true;
  }
  return {
    tenu, auRepos, refusee, phrase503, raison, dessiner, pastille,
    releve: (numero) => { if (reprise && reprise.apres != null && numero > reprise.apres) reprise = null; },
    garder: (el, oui) => { if (oui) avis = el; },
  };
})();

/** What a change of the engine's settings still waits for, as the server says it (/api/engine-settings "waiting_for"): the response
 *  being written, or the end of a pause (after POST /sleep nothing restarts before Resume, and the page said "Restarting the engine…"
 *  all along). "" when the restart is on. */
const attenteMoteur = (st) => (st.status !== "pending" ? ""
  : st.waiting_for === "response" ? tr("Waiting for the current response to finish…", "En attente de la fin de la réponse en cours…")
    : st.waiting_for === "wake" ? tr("This server is paused: this will be applied when you resume it, in Models.",
      "Ce serveur est en pause\u00a0: ce sera appliqué quand tu le reprendras, dans Modèles.") : "");

/** About > Models where the server keeps several models loaded at once (--max-loaded-models; /metrics "loaded_models"): the card's help,
 *  from how many models it lists; or what a switch to the model `etat` describes does (its row's state). */
function phrasePlusieurs(quoi, etat = null) {
  if (etat == null) return tr(`${quoi} models on this server; several can stay loaded, each on its own cards. Loading one unloads only those it replaces.`,
    `${quoi}\u00a0modèles sur ce serveur, plusieurs peuvent rester chargés, chacun sur ses cartes. En charger un ne décharge que ceux qu'il remplace.`);
  if (etat === "loaded" || etat === "asleep") return tr(`Switch to ${quoi}? It is loaded already.`, `Passer à ${quoi}\u00a0? Il est déjà chargé.`);
  return tr(`Switch to ${quoi}? The server loads it, and unloads only those it replaces.`,
    `Passer à ${quoi}\u00a0? Le serveur le charge, et ne décharge que ceux qu'il remplace.`);
}
