# Ce qui change par rapport à Basalt

[Lapilli](../README.fr.md) · [English](changed-from-basalt.md)

- **Compilation** : la compute capability 7.0 seulement, par défaut (toute autre est refusée, avec un renvoi vers
  Basalt), avec CUDA 12.6 à 12.9 (CUDA 13 a laissé tomber la V100).
- **Une couche de compatibilité** (`include/basalt/kernels/volta_compat.cuh`) : les instructions PTX récentes utilisées par le
  moteur (`cp.async`, `ldmatrix`, les formes `mma` de Turing et d'Ampere, conversions tf32 et bf16, réductions de warp d'Ampere)
  ont un équivalent juste en
  sm_70, et `griddepcontrol` et la lecture à l'avance dans le L2 ne font rien, donc les noyaux compilent et tournent juste sur
  une V100. Les noyaux qui ont besoin de groupes de blocs ont des versions V100 sans eux. Un noyau écrit pour une carte plus
  récente, qu'une V100 ne sait pas faire tourner, s'arrête sur une erreur de la carte s'il y est un jour lancé, au lieu de
  calculer faux.
- **Des chemins V100 pour les noyaux chauds** : le chemin dp4a de llama.cpp pour les produits quantifiés des messages, et sa
  version NVFP4 sur les cœurs tensoriels de Volta avec les mêmes bits ; des produits FP16 sur les cœurs tensoriels pour les
  longs messages du 27B ; l'attention int8 de lecture sur les cœurs tensoriels de la V100 (`mma.m8n8k4`, de Strata) ;
  l'attention de lecture du 27B, d'Inkling 2 Mini et de Hy4-flash sur WMMA ; les experts d'un message, ses produits courts et ses
  matrices de peu de lignes sur des noyaux à eux ; la lecture des hyper-connexions, le routeur,
  les experts du décodage et la récurrence GDN réécrits pour Volta ; les deux brouillons d'Inkling sur V100 ; l'indexeur du
  DeepSeek sans groupes de blocs ; l'échange d'experts entre deux cartes réglé pour la V100. Ce qui remplace quoi, pourquoi
  et ce que chaque partie a apporté : [How Lapilli runs on a V100](v100.md) (en anglais).
- **Les cartes** : toutes sont des V100, la carte principale comme les autres. Un modèle dont les autres cartes tiennent
  les experts (le Flash-Next, Qwen4-35B-A3B, Hy4-flash, le DeepSeek Coder et Mistral 5 Nano) tourne en `peer` sur une liste `gpu` sans
  `gpu-mode`, comme la v0.7 de Lapilli ([docs/configuration/gpus.md](configuration/gpus.md), en anglais).
- **Ce qu'une V100 ne sait pas faire est refusé au départ**, avec une phrase qui le dit : les paquets de
  Qwen4-35B-A3B de Basalt qui ont des lignes denses en int8, des hyper-connexions en FP8 ou une tête en int8 (sa révision la
  plus récente, et son paquet MXFP8 de 8 bits, à cause de sa tête en int8), le paquet natif de DeepSeek V4.1 Flash de Basalt
  (ses projections en MXFP8), son paquet de Gemma 4 31B (son MLP en NVFP4), le KV `nvfp4` du Flash-Next, du Qwen4 et
  d'Inkling 2 Mini, et `k8v5`.
- **Les brouillons** : le MTP de Qwen4-35B-A3B reste le brouillon par défaut à côté de son brouillon DFlash 2, comme en
  v0.16, et le brouillon DFlash 2 ne tourne pas sur une coupe en couches (la lecture du message de Lapilli ne garde pas les
  prises qu'il y lit).
- **Qwen3.6-35B-A3B reste dans la compilation par défaut** et dans l'archive : Basalt 0.12.0 le déconseille et le retire des deux.
- **Le convertisseur garde le brouillon DFlash 2 en Q8_0**, comme l'écrivait la v0.16 : Basalt 0.10.0 range ses
  projections en NVFP4, que le brouillon refuse sur une V100.
- **Sans la mémoire virtuelle du pilote** (une V100 sous Windows) : chaque place tient tout son contexte dès le départ,
  une demande à la fois sauf si `--max-running` en demande plus, et Inkling 2 Mini y tourne, là où Basalt refuse de le charger.
- **Gemma 4 26B-A4B garde les fenêtres de lot de la v0.16 sans la mémoire virtuelle du pilote** : Basalt 0.8.0 élargit les
  fenêtres qui vérifient les brouillons de plusieurs demandes sur un paquet à experts, de 16 lignes à 64 au plus, et Gemma 4
  26B-A4B écrivait alors huit réponses à la fois 11,5 % moins vite sur une V100 sous Windows (353 jetons/s contre 399,
  toutes les réponses ensemble). Lapilli garde les fenêtres de 16 lignes sur une carte sans la mémoire virtuelle du pilote :
  les mêmes réponses à la vitesse de la v0.16. `BASALT_GEMMA4_WIDE_WINDOWS=1` y rallume les plus larges, et `=0` garde
  celles de 16 lignes sur toute carte.
- **Un départ sur deux cartes garde la zone de prêt du message**, comme la v0.16 : Basalt 0.8.0 retire cette copie en RAM
  des experts qu'emprunte la lecture d'un message quand les experts tournent sur plus d'une carte, et chaque lecture les
  reprenait alors dans le fichier du paquet avant le premier mot (le Flash-Next et Tinfield-1 lisaient un message
  d'environ 4 200 jetons 10 % moins vite par le serveur). La zone rendue, ils le lisent à la vitesse de la v0.16 (le
  Flash-Next 0,7 % plus vite, Tinfield-1 0,7 % moins vite). Basalt 0.9.0 laisse aussi une partie de la zone sans copie en
  RAM, pour que les échanges adaptatifs aient toujours des experts à sortir (son quota de victimes) : ceux-là revenaient
  aussi du fichier, et `basalt-bench` mesurait encore le Flash-Next 25,5 % moins vite sur un message de 4K. Lapilli ne
  fait tourner ce quota qu'avec `BASALT_VICTIM_QUOTA=1`. Sous Windows, la zone reste sous le même plafond de 45 % de la
  RAM : une machine qui n'a pas la place pour toute la zone en garde ce qui tient, et le moteur le dit au départ.
- **Une conversation qui reprend n'attend pas que la mémoire libérée retourne au système**, comme la v0.16 : Basalt 0.9.0
  rend au système la mémoire que libèrent ses conversations rangées en RAM chaque fois qu'il en range ou en reprend une, et
  une reprise l'attend avant de lire le message (avec ce rendu, le Flash-Next reprenait une conversation 13 ms plus tard à
  chaque fois par le serveur). Lapilli ne le fait qu'avec `BASALT_PARK_HEAP_RELEASE=1`. Sans cette variable, comme la v0.16,
  un serveur au repos garde cette mémoire pour ses conversations suivantes, jusqu'à ce qu'un pool de segments se vide ou que
  la garde de RAM en ait besoin.
- **L'accès pair à pair est coupé par défaut sur Volta** : sur la machine d'essai, les copies directes entre les deux V100
  rendaient des données fausses. Les copies passent par l'hôte. `BASALT_PEER_NO_P2P=0` rallume l'accès pair à pair, à vos
  risques. Deux utilisateurs l'allument sur des paires PCIe, après un essai exact à l'octet réussi sur leurs cartes mères (voir
  les rapports de koldfrontier et de nkhaooat) : faites un tel essai avant de l'allumer. Pour un modèle réparti sur deux
  cartes, la branche d'Andrew Leech passe les activations d'une carte à l'autre directement, sans passer par l'hôte, à
  l'écriture et à la lecture du message, sur demande et avec l'accès pair à pair allumé (pull requests n° 29 et 30) :
  [sa branche](https://github.com/andrewleech/lapilli-v100/tree/anl/pr-peer-prefill-handoff), pas essayée ici.
- **Serveur** : la reprise exacte d'un tour suivant (`--exact-resume`) ; les déplacements de l'étage adaptatif des experts à
  des points fixes, comme jusqu'à la v0.11 (`--adapt-fixed`, éteinte par défaut) ; les conversations de la page et sa
  galerie gardées par le serveur quand on le demande (`/api/conversations/`, `/api/galerie/`) ; la carte des experts et les
  chiffres des créneaux sur `/metrics` et `/slots` ; `fit_max_tokens: true` dans une requête ramène son `max_tokens` à la
  place que laisse le contexte, et `calls_without_tools: true` rend comme un appel d'outil celui que le modèle écrit de lui-même quand la requête ne
  propose aucun outil ; une conversation qui finit par un message de l'assistant le continue ; les réglages du
  moteur de la page (`/api/engine-settings`), avec les réponses par défaut des requêtes qui n'en donnent pas,
  l'interrupteur des brouillons, les demandes servies à la fois et les adaptateurs LoRA ; les adaptateurs LoRA sur Gemma 4,
  et sur la tête de sortie de Qwen4-35B-A3B, du Flash-Next et de Tinfield-1, avec les options et le champ de requête de llama.cpp et les routes de vLLM ([docs/lora.md](lora.md), en anglais), à côté des
  adaptateurs de Basalt ([docs/configuration/adapters.md](configuration/adapters.md), en anglais) : une demande prend les uns ou les autres ; une fois par jour, la recherche d'une nouvelle version de Lapilli (`--no-update-check`
  l'éteint) ; images et vidéos par `sd-server` (`/api/images`, et `POST /v1/images/generations`) ; la voix (`/api/voice`, et
  `/v1/audio/transcriptions` et `/v1/audio/speech` d'OpenAI), et https à la même adresse (`--https`).
- **La page de Lapilli** à `/`, avec son onglet Images ; le tableau de bord de Basalt à `/dashboard`.

Les variables d'environnement `BASALT_*` ajoutées par le portage sont les interrupteurs A/B de ses mesures ; leurs valeurs par
défaut sont les meilleures mesurées sur V100, et ce ne sont pas des réglages. Quelques-unes peuvent aider : `BASALT_MMQ_HMMA=0`
et `BASALT_ATTN_PROMPT=i8` remettent les produits et l'attention de la lecture sur leurs voies de la v0.4 si une nouvelle voie
se comporte mal sur votre carte ; `BASALT_DENSE_HGEMM=0` remet les longs messages du 27B sur la voie de la v0.5, `BASALT_DENSE_DIRECT=0` les courts sur celle de la v0.14 ;
`BASALT_MULTI_V70=0` éteint la disposition Q5_K plus rapide du DeepSeek (et `auto` l'allume pour les autres modèles).
