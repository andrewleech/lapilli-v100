# Le détail des mesures

[Lapilli](../README.fr.md) · [English](measured-details.md)

Les chiffres ci-dessous sont ceux de la v0.16, mesurés du 19 au 21 décembre 2026, sur la même machine que [Les modèles](../README.fr.md#les-modèles), en
deux séances où la v0.14 tournait à côté, en alternance, l'ordre retourné pour la seconde : chaque vitesse est la moyenne des deux
(« v0.14 » : les mêmes nuits). Une seule séance a mesuré la justesse, l'écriture sans brouillon et le brouillon DFlash 2 de
Qwen4-35B-A3B. Par le serveur, la vitesse d'une réponse est la médiane de trois passages après une chauffe, de deux pour une longue ;
les vitesses de `basalt-bench` sont la moyenne de ses passages 2 et 3. D'autres consignes, d'autres longueurs, d'autres limites de
puissance et d'autres moteurs : [Benchmarks](benchmarks.md) (en anglais). La v0.17 contre la v0.16, mesurées les
mêmes nuits : [Nouveautés de la v0.17](whats-new/v0.17.fr.md#nouveautés-de-la-v017) ; la v0.18 contre la v0.17 : [Nouveautés de la
v0.18](whats-new/v0.18.fr.md#nouveautés-de-la-v018).

Une vitesse d'écriture dépend du texte écrit : un brouillon devine certains textes mieux que d'autres. Sur une carte, une
version écrit le même texte d'un passage à l'autre, mais la v0.16 et la v0.14 n'écrivent pas toujours le même : pour Qwen3.8-27B
et DaisyRose-27B en conversation et en prose, pour Qwen3.6-35B-A3B en prose et peut-être en conversation. Là, l'écart entre
leurs deux lignes, jusqu'à 15 % dans un sens ou dans l'autre, vient avec un changement de texte, et ces passages ne disent pas
ce que le moteur y ajoute. Sur deux cartes, le texte change d'un passage à l'autre (voir le Flash-Next et Tinfield-1).

<details>
<summary><b>Qwen4-35B-A3B sur une seule V100</b></summary>

Tout le modèle est sur une carte, ses experts NVFP4 décodés à mesure qu'ils sont lus et sa table n-gram lue dans le paquet à
chaque jeton. Son brouillon est la couche MTP du modèle, qui choisit son jeton dans un index de toute la tête. Deux paquets, le
même moteur : l'officiel et sa version GPTQ.

| Contre le BF16 (la suite de 417 conversations de l'amont) | KLD moyenne | Même 1er choix |
|---|---|---|
| Le paquet officiel | 0,08923 | 92,85 % |
| Sa version GPTQ | 0,07022 | 93,68 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| Le paquet officiel, son brouillon MTP (par défaut) | 147 | 186 | 135 |
| Le paquet officiel, v0.14, les mêmes nuits | 142 | 180 | 131 |
| Sa version GPTQ | 145 | 187 | 136 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| Le paquet officiel | 5 165 | 5 077 | 4 963 |
| Le paquet officiel, v0.14, les mêmes nuits | 2 945 | 3 197 | 3 165 |
| Sa version GPTQ | 5 170 | 5 079 | 4 979 |
| Le paquet officiel sur deux cartes (`--gpu 0,1`, que la v0.14 refuse) | 4 741 | 5 079 | 4 917 |

| Un message par le serveur, le premier mot | 200 jetons | 400 | 1 500 | 12 000 |
|---|---|---|---|---|
| v0.16 | 0,13 s | 0,18 s | 0,40 s | 2,66 s |
| v0.14, les mêmes nuits | 0,29 s | 0,39 s | 0,78 s | 4,13 s |

Le paquet officiel avec le brouillon DFlash 2 de RadixArk, le même moteur :

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| Son brouillon MTP (par défaut sur une V100) | 147 | 186 | 135 |
| `--drafter dflash2` | 151 | 298 | 128 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| Son brouillon MTP | 5 170 | 5 086 | 4 976 |
| `--drafter dflash2` | 4 815 | 5 023 | 4 960 |

</details>

<details>
<summary><b>Qwen3.6-35B-A3B sur une seule V100</b></summary>

Tout le modèle est sur une carte (19,3 Gio), ses experts NVFP4 et ses matrices Q8 décodés à mesure qu'ils sont lus ; les
experts d'une fenêtre sont lus une fois pour toutes les lignes qui s'en servent, ceux d'un message passent sur les cœurs
tensoriels de Volta. Son brouillon est la couche MTP du modèle : chaque jeton proposé est un pas d'une chaîne, qui continue
tant qu'un de plus vaut son coût, et choisit son jeton dans un index de toute la tête.

| | Lapilli, 1 × V100 | Chiffres de Basalt sur une RTX 5090 |
|---|---|---|
| KLD moyenne (la suite de 417 conversations de l'amont) | 0,01218 | 0,0119 |
| Même 1er choix | 96,79 % | 96,82 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.16, son brouillon MTP (par défaut) | 303 | 496 | 256 |
| v0.14, les mêmes nuits | 278 | 497 | 259 |
| Sans brouillon (`--spec 0`) | 143 | 139 | 143 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 7 059 | 6 113 | 5 063 |
| v0.14, les mêmes nuits | 6 468 | 5 626 | 4 705 |

| Un message par le serveur, le premier mot | 200 jetons | 400 | 1 500 | 12 000 |
|---|---|---|---|---|
| v0.16 | 0,10 s | 0,11 s | 0,25 s | 1,79 s |
| v0.14, les mêmes nuits | 0,13 s | 0,15 s | 0,28 s | 1,91 s |

</details>

<details>
<summary><b>Qwen3.8-27B sur une seule V100</b></summary>

Une V100 n'a de cœurs tensoriels ni FP4 ni FP8. Au chargement, les plans NVFP4 du paquet deviennent sur place les blocs
NVFP4 de ggml et la tête FP8 devient du Q8_0 ; les produits passent par le chemin dp4a et, pour les messages, par les cœurs tensoriels de Volta. Les produits d'un message lisent les blocs NVFP4 là où ils sont et les changent en FP16 sur le
chemin des cœurs tensoriels, jusqu'à un millier de jetons à la fois environ ; au-delà, les poids sont d'abord décodés en FP16
par tranches (exactement), avec un seul algorithme fixe. Les deux donnent à une ligne les mêmes bits, quelle que soit la
taille du morceau (`BASALT_DENSE_DIRECT=0` éteint la première, `BASALT_DENSE_HGEMM=0` la seconde). Les fenêtres de cinq lignes et plus passent aussi par les cœurs tensoriels, avec les bits du chemin dp4a. Sur le
chemin dp4a, les activations restent en 8 bits, là où Blackwell les arrondit à 4.

| | Lapilli, 1 × V100 | Chiffres de Basalt sur une RTX 5090 (contexte int8) |
|---|---|---|
| Perplexité (BF16 : 6,7411) | 6,8294 | 6,826 |
| KLD moyenne | 0,02286 | 0,0259 |
| Même 1er choix | 93,45 % | 92,89 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.16, ses deux brouillons (par défaut) | 93 | 234 | 72 |
| v0.14, les mêmes nuits | 81 | 234 | 74 |
| Sans brouillon (`--spec 0`) | 39 | 39 | 39 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 1 351 | 1 232 | 1 102 |
| v0.14, les mêmes nuits | 1 281 | 1 182 | 1 073 |

| Un message par le serveur, le premier mot | 200 jetons | 400 | 1 500 | 12 000 |
|---|---|---|---|---|
| v0.16 | 0,27 s | 0,40 s | 1,13 s | 9,24 s |
| v0.14, les mêmes nuits | 0,37 s | 0,51 s | 1,18 s | 9,54 s |

</details>

<details>
<summary><b>Inkling 2 Mini sur une seule V100</b></summary>

| | Lapilli, 1 × V100 | Chiffres de Basalt sur une RTX 5090 |
|---|---|---|
| Perplexité (BF16 : 7,0633) | 7,0727 | 7,0695 |
| KLD moyenne | 0,00290 | 0,00305 |
| Même 1er choix | 97,82 % | 97,76 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.16, le brouillon DSpark du paquet (par défaut) | 137 | 262 | 118 |
| v0.16, le brouillon DFlash 2 | 149 | 259 | 138 |
| v0.14, les mêmes nuits (DSpark) | 138 | 265 | 118 |
| v0.14, les mêmes nuits (DFlash 2) | 150 | 260 | 138 |
| Sans brouillon (`--spec 0`) | 106 | 102 | 106 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 3 038 | 2 707 | 2 448 |
| v0.14, les mêmes nuits | 3 005 | 2 693 | 2 439 |

L'attention d'un message, ses experts et ses projections 8 bits passent sur les cœurs tensoriels de Volta, ses contrôleurs de boucle en FP32. Sur V100, la lecture
à l'avance des experts dans le cache L2, faite pour le grand L2 de Blackwell, est coupée.

</details>

<details>
<summary><b>DaisyRose-27B sur une seule V100</b></summary>

| | DaisyRose-27B | Qwen3.8-27B, mêmes passages |
|---|---|---|
| Perplexité (son propre BF16 : 6,7646) | 6,8338 | 6,8294 |
| KLD moyenne | 0,02474 | 0,02286 |
| Même 1er choix | 92,24 % | 93,45 % |
| Écriture avec le brouillon, conversation / structurée / texte | 73 / 204 / 60 | 93 / 234 / 72 |
| De même, la v0.14, les mêmes nuits | 82 / 204 / 59 | 81 / 234 / 74 |
| Lecture du message à 4K / 16K / 32K | 1 360 / 1 236 / 1 101 | 1 351 / 1 232 / 1 102 |
| De même, la v0.14, les mêmes nuits | 1 282 / 1 183 / 1 066 | 1 281 / 1 182 / 1 073 |

| Un message par le serveur, le premier mot | 200 jetons | 400 | 1 500 | 12 000 |
|---|---|---|---|---|
| v0.16 | 0,27 s | 0,40 s | 1,13 s | 9,18 s |
| v0.14, les mêmes nuits | 0,37 s | 0,51 s | 1,19 s | 9,55 s |

</details>

<details>
<summary><b>Gemma 4 26B A4B sur une seule V100</b></summary>

Au chargement, les matrices FP8 du paquet deviennent des blocs Q8_0 (229 matrices, 2,79 Gio). Les produits d'une fenêtre les
lisent avec `dp4a`, ses experts NVFP4 lisent chaque matrice une fois pour toutes les lignes qui s'en servent ; l'attention,
les experts et les produits 8 bits d'un message passent sur les cœurs tensoriels de Volta. Mesuré sur une seule carte, avec
son cache fp16 (par défaut).

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.16, avec son brouillon (par défaut) | 221 | 351 | 174 |
| v0.14, les mêmes nuits | 221 | 352 | 174 |
| Sans brouillon (`--spec 0`) | 114 | 109 | 115 |

| Lecture du message, jetons/s | 4K | 16K | 32K |
|---|---|---|---|
| v0.16 | 4 596 | 3 880 | 3 202 |
| v0.14, les mêmes nuits | 4 592 | 3 874 | 3 192 |


Contre son BF16 sur la suite de conversations de l'amont (417 conversations, `--quality`) : KLD 0,03057 ± 0,0015, même 1er
choix 96,17 % (la v0.14 : 0,03057, 96,17 % ; Basalt sur une RTX 5090 : 0,0293, 96,25 %). Ses produits de fenêtre sont
vérifiés sur une V100 contre la double précision (`q8_cols_window_test`), chaque ligne d'une fenêtre de 64 donnant les
mêmes bits que seule.

</details>

<details>
<summary><b>DeepSeek-V4.1-Flash Coder sur deux V100</b></summary>

Écriture gloutonne, par le serveur (la médiane de trois passages après une chauffe) : 96 jetons/s sur du code (une classe
Python complète, 512 jetons), 64 sur du texte (256 jetons), avec le brouillon DSpark, les deux à peu près comme la v0.14, les mêmes
nuits. Ses experts se déplacent avec la conversation, et son texte et sa vitesse avec eux, d'un passage à l'autre. Sur douze textes écrits un par un contre la v0.14 : +10,2 %.

| Lecture du message par le serveur | 330 jetons | 1 500 | 5 700 |
|---|---|---|---|
| v0.18 | 1,1 s | 2,8 s | 7,1 s |
| v0.17, les mêmes jours | 2,4 s | 4,9 s | 9,7 s |
| v0.16 | 2,3 s | 4,8 s | 9,4 s |
| v0.14, les mêmes nuits | 2,4 s | 6,1 s | 12,3 s |

Il n'existe pas de référence BF16 pour ce paquet. Contre celle du DeepSeek-V4.1-Flash complet (384 experts,
`dsv41-bf16-base.kld` de Basalt, perplexité de base 2,7314), il obtient une perplexité de 5,4274, une KLD de 0,85421 et le
même 1er choix dans 70,37 % des cas sur les 100 morceaux de wikitext-2 (la v0.12 : 5,4213, 0,85408 et 70,29 %). Ces chiffres
mesurent ce que coûtent ensemble la moitié des experts retirés et l'IQ2_XXS sur un texte en prose, pas l'erreur propre du
paquet : il est fait pour le code.

Ce modèle garde une disposition plus rapide de ses produits Q5_K, propre à la V100, allumée par défaut pour lui seul : avec
elle, les bits d'une ligne dépendent de la largeur de sa fenêtre, mais son texte dépend déjà de l'endroit où vivent ses
experts (sur une carte ou en mémoire), d'un passage à l'autre. `BASALT_MULTI_V70=0` l'éteint.

</details>

<details>
<summary><b>Qwen3.8-Flash-Next et Tinfield-1 sur deux V100</b></summary>

| | Flash-Next | Tinfield-1 | Chiffres publiés par Basalt pour le paquet du Flash-Next (RTX 5090) |
|---|---|---|---|
| Perplexité (BF16 du Flash-Next : 3,2733) | 3,3234 | 3,2170 | 3,321 |
| KLD moyenne, contre le BF16 du Flash-Next | 0,04945 | 0,04867 | 0,0496 |
| Même 1er choix | 92,75 % | 92,82 % | 92,63 % |

La v0.14, repassée la même nuit avec la même commande : KLD 0,04963 et 0,04923, même 1er choix 92,68 % et 92,68 %.

| Jetons/s | Flash-Next, v0.16 | v0.14, les mêmes nuits | Tinfield-1, v0.16 | v0.14, les mêmes nuits |
|---|---|---|---|---|
| Écriture, réponse courte (256 jetons, température 0) | 103 | 102 | 103 | 97 |
| Écriture, longue réponse avec réflexion (1 500 jetons) | 145 | 135 | 147 | 138 |
| Écriture, conversation / structurée / texte (`basalt-bench`) | 102 / 200 / 95 | 95 / 185 / 91 | 102 / 199 / 93 | 95 / 186 / 90 |
| Lecture du message à 4K / 16K / 32K | 2 980 / 3 524 / 3 432 | 1 262 / 1 548 / 1 575 | 2 993 / 3 529 / 3 437 | 1 258 / 1 547 / 1 571 |

| Un message par le serveur, le premier mot | 200 jetons | 400 | 1 500 | 12 000 |
|---|---|---|---|---|
| v0.16 | 0,22 s | 0,32 s | 0,69 s | 3,57 s |
| v0.14, les mêmes nuits | 0,48 s | 0,70 s | 1,40 s | 7,75 s |

Une seule consigne dit peu sur deux cartes : là, le texte lui-même change d'un passage à l'autre, même à température 0, avec la
place des experts, et la vitesse avec lui. Entre deux passages d'une même version, la même nuit : jusqu'à 7 % sur les réponses
courte et longue, 10 % en conversation, 6 % sur le texte ; la sortie structurée garde sa longueur, et sa vitesse à 2 % près. Sur douze textes écrits un
par un contre la v0.14 : Tinfield-1 +17,4 %, le Flash-Next +19,2 %.

</details>

<details>
<summary><b>Hy4-flash sur deux V100</b></summary>

| | Lapilli, 2 × V100 | Chiffres de Basalt (RTX 5090 et RTX 5060 Ti) |
|---|---|---|
| KLD moyenne | 0,21097 | 0,201 |
| Même 1er choix | 86,20 % | 86,09 % |

La v0.14, repassée la même nuit avec la même commande et la même réserve : KLD 0,20848, même 1er choix 86,20 %.

Le NVFP4 coûte plus à ce modèle qu'aux autres, sur Blackwell comme ici. Écriture : 81 jetons/s sur une longue réponse avec
réflexion (1 500 jetons), 90 sur du code (une classe Python complète, 512 jetons), à peu près comme la v0.14, les mêmes nuits (son texte
change d'un passage à l'autre, et sa vitesse avec lui) ; lecture du message 502 jetons/s à 4K, 844 à 16K (502 et
800 avec la v0.14). Sur douze textes écrits un par un : à peu près la vitesse de la v0.14. Sa première carte garde 141 des 512 experts de chaque couche : sa réserve est de 856 Mio. Son attention de lecture (MLA) passe sur les cœurs tensoriels de Volta
(WMMA) ; les lignes d'experts de la seconde carte sont additionnées pour chaque jeton, en FP16, avant de passer le bus.

</details>

Sur une V100, 184 des 229 essais de parité GPU passent et 45 sont sautés : ils essaient des chemins que la V100 ne prend
pas, et le disent (des noyaux de Blackwell et de Hopper : FP8, FP4, TMA, cœurs tensoriels à échelles par blocs ; des groupes de blocs ; les cœurs tensoriels int8 ; une lecture fusionnée que la V100 ne fait pas ; les caches qu'elle refuse), ou veulent
un paquet de modèle ou une 2e carte que la séance ne leur donnait pas, ou la mémoire virtuelle du pilote. 0 échouent (10 en
v0.14). Ces dix-là étaient des empreintes relevées sur Blackwell, dont les bits s'additionnent dans un autre ordre sur Volta
(celles de la V100 sont maintenant gardées à côté), des tolérances de l'amont plus serrées que les chemins de la V100, et un
essai du partage du mélangeur GDN entre deux cartes qui écrivait la couche entière et ses moitiés dans le même tampon (le
partage lui-même était juste). L'essai de l'amont qui vérifie que les produits d'un message donnent les mêmes bits à toute largeur de
morceau (`prefill_width_test`), qu'une V100 manquait sur une forme sur quatre, passe avec le réglage qu'il demande,
`--exp prefill_narrow=2`. Par défaut, pour la vitesse, les formes pour lesquelles cuBLAS n'a pas d'algorithme de ce genre (640 × 2560
et plus petites) ne gardent ces bits que jusqu'à 1 024 lignes par morceau. Pour les
modèles d'une carte, chaque ligne d'un produit donne les mêmes bits quelle que soit la largeur de sa fenêtre : un brouillon
change la vitesse, jamais la réponse. À deux cartes, les experts ne se placent pas pareil avec et sans brouillon : la réponse
peut donc changer, sur la v0.16 comme sur la v0.17 (mesuré sur le Flash-Next et Tinfield-1). Quand les experts restent aux mêmes
places sur les deux cartes, dès le départ et sans mouvement, le brouillon ne change pas la réponse : le même texte et les mêmes
probabilités, jeton par jeton (mesuré sur la v0.16 et la v0.17 avec `--spec 2`). Par défaut, les experts bougent aussi pendant
l'écriture ; `--adapt-fixed` rend ces mouvements identiques d'un passage à l'autre, pour les mêmes demandes dans le même ordre.
De même sur une carte quand ses experts n'y tiennent pas tous, comme le Qwen4 à 1M de contexte (les trois quarts en RAM) : une
réponse peut alors changer d'un passage à l'autre, même avec la même graine, sauf si
**Même texte à chaque fois** est allumé (À propos, **Réglages du moteur**), ou `"adapt-fixed": true` dans la ligne du modèle du fichier de config.

**Conversations reprises** (mesurées avec les v0.8 et v0.9). Par défaut, une conversation reprise de son cache ne lit que
ses nouveaux jetons, le plus rapide : sa réponse peut différer dans les derniers bits de la même conversation lue depuis son
début (un message coupé autrement en morceaux arrondit autrement), et chaque façon redonne la même réponse quand on la
rejoue. Mesuré au deuxième tour d'une conversation de 8 000 à 9 300 jetons : elle diffère dès le 5e jeton pour le DeepSeek
Coder, le 23e pour le Flash-Next, le 25e pour Tinfield-1, le 31e pour Inkling 2 Mini, le 33e pour le 27B et le 44e pour
Gemma 4 ; Hy4-flash et DaisyRose-27B ont écrit les mêmes mots avec d'autres bits. Avec `--exact-resume`, Gemma 4, le 27B,
DaisyRose-27B et Inkling 2 Mini (sur une carte) coupent un message en morceaux de taille fixe comptés depuis son début, et
le serveur garde le point de reprise de chaque tour sur cette grille : une conversation reprise donne alors la même réponse,
au bit près, que la même conversation lue depuis le début (mesuré), avec un prix : chaque tour relit jusqu'à un morceau
(mesuré après environ 9 000 jetons : 1,3 s pour Gemma 4, 1,2 s pour le 27B et DaisyRose-27B, 0,5 s pour Inkling), et Inkling
lit un message de 10 000 jetons 1,2 % moins vite. L'option ne change rien pour le DeepSeek Coder, Hy4-flash, le Flash-Next
et Tinfield-1, et le serveur le dit au démarrage : ils gardent leurs experts les plus utilisés sur les cartes et calculent
les autres sur le processeur ou la deuxième carte, et ce placement suit la conversation ; le processeur n'arrondit pas comme
les cartes. Figé, ce placement leur coûterait de 13 à 43 % de leur vitesse d'écriture selon le modèle et la tâche (mesuré :
le Flash-Next -27 % sur une longue réponse, Tinfield-1 -28 %, le DeepSeek Coder et Hy4-flash -43 % sur une sortie
structurée) : ils le gardent. Qwen4-35B-A3B et Mistral 5 Nano n'ont pas cette grille non plus : l'option n'y change rien.
Qwen3.6-35B-A3B l'a, mais nous ne l'avons pas mesuré.

**Des demandes qui commencent pareil** (`--max-running`). Quand plusieurs demandes tenues en même temps commencent par
les mêmes 2 048 jetons ou plus, l'une les lit, les autres les copient, et chaque texte est coupé là où il quitte
l'autre. Une réponse peut alors différer dans les derniers bits de celle de la même demande jouée seule, pour la raison
ci-dessus. Avec `--exact-resume`, les modèles qui ont la grille gardent les coupes d'une demande seule, donc aussi sa
réponse ; ce que les textes ont en commun après la dernière de ces coupes est alors relu (lu dans le code, pas mesuré).

Depuis la v0.11, le point de reprise d'un tour se pose avant le début de la réponse quand le gabarit du modèle écrit ce
début autrement une fois la réponse finie (Qwen3.6-35B-A3B laisse la réflexion des réponses passées hors de l'historique,
Gemma 4 le canal de réflexion vide) : avant, ces deux-là relisaient toute la conversation à chaque tour
([mesuré](benchmarks.md#long-conversations)). Dans la boucle d'un agent, les points de reprise de ses étapes quittent
le cache avant celui du tour de l'utilisateur.
