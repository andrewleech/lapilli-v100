# La voix

[Lapilli](../README.fr.md) · [English](voice-overview.md)

Cliquez sur le micro dans la discussion, et parlez. Elle entend quand vous avez fini, répond à voix haute, et se tait quand
vous l'interrompez. Ce qui est dit s'écrit dans la discussion comme une conversation au clavier, et vous pouvez continuer à y
écrire.

**[La voix, pas à pas](voice-tutorial.fr.md)** : de rien à une conversation, puis à votre téléphone, en dix minutes.

<p align="center"><img src="img/lapilli-voice-fr.png" alt="Une conversation à voix haute dans la discussion : trois questions entendues et leurs réponses, et l'orbe de la voix pendant qu'elle parle" width="860"></p>

Tout tourne sur votre machine, à côté du modèle, qui ne change pas : ce que vous dites lui arrive comme un message tapé.
Éteinte, ce qu'elle est au départ, la voix ne lance rien.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="img/voice/how-fr-dark.png"><img src="img/voice/how-fr-light.png" alt="Comment marche la voix : dans le navigateur, le micro et le haut-parleur ; sur la machine qui fait tourner Lapilli, à qui est la voix, si vous avez fini, l'oreille, votre modèle, la voix ; 0,7 s de votre dernier mot à son premier son" width="860"></picture></p>

| Partie | Ce que c'est | Où elle tourne |
|---|---|---|
| L'oreille | Cohere Transcribe 2.0 (Apache 2.0) | la grande sur une V100 dont le modèle ne se sert pas, sinon la petite sur le processeur |
| La voix | 27 voix de Pocket TTS (MIT ; chaque voix a sa licence) | le processeur |
| | ou 9 voix de Qwen3-TTS (Apache 2.0) | une V100 dont le modèle ne se sert pas |
| La fin d'une phrase | Silero VAD et Smart Turn pour le ton de la voix, les mots eux-mêmes pour le reste | le processeur |
| Qui elle écoute | VoxLock et CAM++ (Apache 2.0) : une voix, séparée des autres | le processeur |

- **Elle commence à répondre 0,7 s après votre dernier mot**, avec Qwen3.6-35B-A3B sur une V100, l'oreille sur l'autre et la
  voix sur le processeur : six questions, de la fin de la phrase au premier son de la réponse, 0,70 à 0,78 s, et 1,4 s pour
  une qui semblait inachevée.
- **Le modèle garde sa vitesse** : il écrit une conversation à 277 jetons/s sans la voix, et à 277 avec une oreille, une voix et
  le filtre ci-dessous, tous les trois au travail sans pause sur le processeur. Le Flash-Next, qui calcule lui aussi des experts
  sur le processeur, passe de 97 à 95 à côté du filtre seul, et à 94 à côté des trois. Sur la carte du modèle, une oreille et
  une voix lui prendraient la moitié de sa vitesse : le serveur ne les y met jamais de lui-même.
- **Elle vous écoute, vous, et pas la télé.** Un micro entend toute la pièce : avec une télé française, 12 dB plus faible que la
  personne, 116 de ses mots étaient écrits chaque minute, et la réponse attendait 8 s qu'elle se taise. Le mode vocal suit la voix
  qui commence la conversation, ou la vôtre une fois enregistrée dans la page (quelques phrases, gardées sur votre machine). Avec
  une voix enregistrée, les 60 phrases de 12 personnes ont toutes été entendues par-dessus cette télé, 12 % de leurs mots faux
  (2 % sans elle), et aucun message n'est venu de la télé. Dans une pièce calme, l'oreille reçoit votre micro tel quel.
- **Elle vous laisse réfléchir.** « Je voudrais, euh… » n'est pas une fin de phrase : elle attend. Sur 846 demandes de vraies
  personnes à une banque, elle n'a jamais pris une phrase finie pour une phrase en suspens.
- **Un éternuement n'est pas un message.** Sur 2 000 bruits de tous les jours, 27 ont fini en mots ; sur 944 phrases courtes (80
  de vraies personnes, les autres par des voix de synthèse), une perdue.
- **Elle ne se répond pas à elle-même.** Par un haut-parleur, sa voix lui revient dans le micro : elle la distingue de la vôtre,
  et vous pouvez l'interrompre sans casque. Essayé dans Chrome et Firefox, dans une pièce simulée.
- **Un Wi-Fi qui se fige ne l'arrête pas.** La page s'en aperçoit en dix secondes, ouvre d'elle-même une autre connexion, continue
  d'écouter la même voix, et la réponse reprend à la phrase qui a été coupée.
- **Français, anglais, ou les deux** : chaque réponse est lue par la voix de sa langue.
- **Depuis un téléphone** : les navigateurs ne donnent le micro qu'aux pages en https ; le serveur répond donc aussi en https, à
  la même adresse, par un interrupteur. Sur un iPhone, Safari refuse le WebSocket d'une page dont le serveur a fait le
  certificat : la conversation passe alors seule par de simples requêtes.
- **Pour vos programmes** : `/v1/audio/transcriptions` et `/v1/audio/speech` d'OpenAI.

<p align="center"><img src="img/voice/install-fr.png" alt="La rubrique Voix de la fenêtre À propos, la page en français : 1, son interrupteur ; 2, les licences à accepter ; 3, le téléchargement ; dessous, la langue parlée" width="600">&nbsp;&nbsp;<img src="img/voice/phone-fr.png" alt="Une conversation à voix haute sur un téléphone" width="160"></p>

À propos, **Voix**, l'allume et télécharge ce qu'il lui faut : 1,0 Go pour une langue, et 2,1 Go de plus pour la grande oreille.
Tout le reste, et les mesures de chaque partie : [docs/voice.md](voice.md) (en anglais).
