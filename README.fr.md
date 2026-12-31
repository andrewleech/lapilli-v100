<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/lapilli-banner-dark.png">
    <img src="docs/img/lapilli-banner-light.png" alt="Lapilli : Basalt sur cartes NVIDIA V100. Qwen4-35B-A3B, Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Mistral 5 Nano, Qwen3.6-35B-A3B, Qwen3.8-27B, Hy4-flash, Inkling 2 Mini, Gemma 4 26B A4B, DaisyRose-27B, Tinfield-1, images et vidéo, voix" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/chris83-dev/lapilli-v100/releases"><img src="https://img.shields.io/github/v/release/chris83-dev/lapilli-v100?label=version&color=c2410c" alt="Dernière version"></a>
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20V100%20%C2%B7%20sm__70-76b900" alt="GPU : NVIDIA V100, sm_70">
  <img src="https://img.shields.io/badge/CUDA-12.6%20%C3%A0%2012.9-0b6bcb" alt="CUDA 12.6 à 12.9">
  <img src="https://img.shields.io/badge/syst%C3%A8me-Windows%20%7C%20Linux-57534e" alt="Systèmes : Windows et Linux">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-57534e" alt="Licence : MIT"></a>
  <a href="https://www.reddit.com/user/Fit-Blueberry-5390/"><img src="https://img.shields.io/badge/Reddit-Lapilli-ff4500?logo=reddit&logoColor=white" alt="Lapilli sur Reddit"></a>
</p>

<p align="center">
  <b>Votre V100 n'a pas dit son dernier mot.</b><br>
  Un portage de <a href="https://github.com/jesdga95/basalt">Basalt</a> pour Volta (compute capability 7.0), avec une page de
  discussion, une voix, des images et des vidéos, et un moniteur en direct.<br>
  Les nouvelles, vos questions et vos propres chiffres : <a href="https://www.reddit.com/user/Fit-Blueberry-5390/"><b>Lapilli sur Reddit</b></a>
</p>

<p align="center">
  <a href="#ce-qui-le-rend-rapide-sur-une-v100">Vitesse</a> ·
  <a href="#les-modèles">Modèles</a> ·
  <a href="#démarrage-rapide-windows">Démarrer</a> ·
  <a href="docs/recommended-models.fr.md">Téléchargements</a> ·
  <a href="#nouveautés-de-la-v018">Nouveautés</a> ·
  <a href="#images-et-vidéo">Images</a> ·
  <a href="#la-voix">Voix</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#essayé-par-la-communauté">Communauté</a> ·
  <a href="#compiler">Compiler</a> ·
  <a href="README.md">English</a>
</p>

Basalt ne vise que Blackwell (sm_120). Lapilli est pour les cartes V100 seulement (sm_70) : pour une carte Blackwell, prenez
Basalt. Un seul `basalt.exe` fait tourner huit des onze familles de modèles de Basalt sur des cartes V100, et leurs versions
réentraînées passées par le convertisseur de Basalt ; le serveur garde les API OpenAI et Anthropic de Basalt et sert la page
de Lapilli à `/` (le tableau de bord de Basalt passe à `/dashboard`). L'onglet **Images** (au paysage encadré) de la page
dessine, retouche et filme, avec le son, par le `sd-server` de [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), sur les
mêmes cartes. Et vous pouvez parler au modèle et l'entendre répondre ([La voix](docs/voice-overview.fr.md#la-voix)).

*Les lapilli sont les petits fragments que projette un volcan : de petits morceaux de basalte.*

> Fondé sur Basalt 0.11.0 (`14a54d72`, 22 décembre 2026). Fourni tel quel, sans assistance (voir [Assistance](#assistance)).

## Ce qui le rend rapide sur une V100

**Un vrai portage, pas une simple recompilation.** Basalt est écrit pour Blackwell. Une V100 n'a de cœurs tensoriels ni en FP4, ni en FP8,
ni en INT8, ni en BF16 : seulement en FP16, avec 6 Mo de cache L2. Les instructions récentes dont Basalt se sert ont ici un équivalent
juste, ou un noyau qui s'en passe, et les noyaux qui font la vitesse ont une version écrite pour cette carte. Sur une V100, 217 des 276
essais de parité passent et aucun n'échoue : les 59 autres visent des noyaux de cartes plus récentes, et sont sautés. Chaque version est
mesurée contre la précédente, en vitesse et en justesse, sur nos deux cartes.

**Le calcul**

- **Le NVFP4 sans cœurs FP4.** Les poids en 4 bits sont lus tels quels et décodés exactement, en FP16 pour les cœurs tensoriels ou en INT8
  pour les produits entiers.
- **Les messages lus par les cœurs tensoriels FP16** : produits, experts et attention. Le Qwen4-35B-A3B lit un message de 4K à
  5 166 jetons/s sur une carte.
- **Des experts lus une seule fois.** Sur une V100, lire les poids d'un expert est presque tout le coût : les jetons d'une fenêtre qui ont
  choisi le même expert partagent une seule lecture. Quand le Flash-Next lit un message, jusqu'à 192 experts d'une couche sont calculés en
  un seul lancement.
- **L'attention INT8 sur ces mêmes cœurs.** Avec un cache en INT8, Inkling 2 Mini a lu ses messages environ trois fois plus vite une fois
  son attention passée là (v0.13, le travail d'Andrew Leech).
- **L'état récurrent, seize jetons à la fois.** Quand un message est lu, les couches Gated DeltaNet mettent leur état à jour par des
  produits de matrices, pour les cœurs tensoriels. Avec cela et des produits qui lisent directement les blocs du paquet, le Qwen3.8-27B lit
  un message de 200 jetons en 215 ms au lieu de 310.
- **Des noyaux qui restent dans le cache.** Les poids sont lus avec une indication qui les fait sortir du L2 en premier : le code des noyaux
  suivants y reste. Inkling 2 Mini y a gagné 11 % sur une conversation.

**La mémoire et l'exécution**

- **Des brouillons qui rapportent.** Chaque modèle a son brouillon (MTP, DFlash 2, DSpark...), et une suite de mots devinés s'arrête quand
  un de plus ne vaut plus son temps. Sur huit messages, le Qwen4-35B-A3B écrit 146 jetons/s avec son brouillon et 98 sans. Avec les modèles
  d'une carte, le texte est celui qu'ils écrivent sans brouillon, à la lettre près ([mesuré](docs/benchmarks.md#the-answers-dont-change), en
  anglais).
- **Les graphes CUDA.** Les fenêtres d'écriture rejouent des graphes enregistrés. Avec le Qwen4-35B-A3B sur une carte, c'est la carte qui
  choisit les experts, sans aller-retour avec le processeur.
- **Des modèles plus grands que les cartes.** Les experts qui ne tiennent pas restent en RAM, où le processeur en calcule une partie, et une
  grande table de jetons reste sur le SSD. Le DeepSeek-V4.1-Flash Coder, un paquet de 192 Go dont environ 110 pour cette table, écrit du
  code à 103 jetons/s sur deux V100.
- **Une carte ou plusieurs.** Les autres cartes gardent des experts (`peer`), des couches (`split`) ou un moteur chacune (`pool`). Avec le
  Flash-Next sur deux cartes, un long message traverse les couches en deux moitiés, décalées d'un pas : l'une calcule pendant que les
  données de l'autre arrivent. Avec le reste de la v0.16, il lisait 2,0 à 2,3 fois plus vite qu'en v0.14.
- **Plusieurs réponses dans une même fenêtre**, si on le demande (`--max-running`, ou *Demandes servies à la fois* dans la page). Le
  Qwen4-35B-A3B sur une carte : environ 147 jetons/s pour une réponse, 220 en tout pour quatre. Il lit un long message par morceaux, entre
  les fenêtres des autres.
- **Un cache K/V qui grandit avec les conversations**, sous Linux. Sous Windows, le pilote d'une V100 ne gère pas la mémoire virtuelle :
  chaque conversation servie y a tout son contexte dès le départ.

**Ce qu'il ne fait pas :** pas de calcul d'une même couche partagé entre deux cartes, rien de propre à NVLink, rien de réglé pour quatre
cartes et plus, et pas de carte réservée à la lecture. Nos deux V100 sont en PCIe, sans NVLink : on travaille sur ce qu'on peut mesurer.

**[Comment Lapilli tourne sur une V100](docs/v100.md)** (en anglais) : tout le détail, ce que chaque partie a apporté, et ce qui a été
essayé puis laissé de côté.

## Les modèles

| | Cartes | Paquet | Vitesse d'écriture | Lecture du message | Justesse contre le BF16 |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B**<br><sub>mélange d'experts, 35B dont 3B actifs</sub> | **1&nbsp;×&nbsp;V100** | 45,4 Go, le paquet officiel, ou sa [version GPTQ](docs/recommended-models.fr.md#qwen4-35b-a3b-sur-une-seule-v100) | **147** jetons/s avec son brouillon sur une conversation, 186 sur une sortie structurée | 5 166 jetons/s à 4K, 5 071 à 16K, 4 946 à 32K | KLD 0,08923, même 1er choix 92,85 % (sa suite de conversations) ; GPTQ : 0,07022, 93,68 % |
| **Qwen3.6-35B-A3B**<br><sub>mélange d'experts, 35B dont 3B actifs</sub> | **1&nbsp;×&nbsp;V100** | 22,6 Go, le paquet officiel | **303** jetons/s avec son brouillon sur une conversation, 497 sur une sortie structurée | 7 047 jetons/s à 4K, 5 976 à 16K, 4 949 à 32K | KLD 0,01218, même 1er choix 96,79 % (sa suite de conversations) |
| **Qwen3.8-27B**<br><sub>dense, NVFP4</sub> | **1&nbsp;×&nbsp;V100** | 21 Go, le paquet officiel | **93** jetons/s avec ses brouillons sur une conversation, 233 sur une sortie structurée | 1 333 jetons/s à 4K, 1 225 à 16K, 1 096 à 32K | KLD 0,02286, même 1er choix 93,45 % |
| **Inkling 2 Mini**<br><sub>mélange d'experts, 26B</sub> | **1&nbsp;×&nbsp;V100** | 19,7 Go, le paquet officiel `DQ8` | **138** jetons/s avec son brouillon DSpark sur une conversation, 264 sur une sortie structurée ; **150** et 259 avec DFlash 2 | 2 979 jetons/s à 4K, 2 689 à 16K, 2 435 à 32K | KLD 0,00290, même 1er choix 97,82 % |
| **DaisyRose-27B**<br><sub>le 27B réentraîné</sub> | **1&nbsp;×&nbsp;V100** | 23,7 Go, [converti](docs/recommended-models.fr.md#daisyrose-27b-le-27b-réentraîné-sur-une-seule-v100) | **73** jetons/s avec son brouillon sur une conversation, 204 sur une sortie structurée | 1 343 jetons/s à 4K, 1 229 à 16K, 1 096 à 32K | KLD 0,02474, même 1er choix 92,24 % |
| **Gemma 4 26B A4B**<br><sub>mélange d'experts, entrée d'images</sub> | **1&nbsp;×&nbsp;V100** | 18,4 Go, le paquet officiel | **221** jetons/s avec son brouillon sur une conversation, 351 sur une sortie structurée | 4 592 jetons/s à 4K, 3 842 à 16K, 3 151 à 32K | KLD 0,03057, même 1er choix 96,17 % (sa suite de conversations) |
| **DeepSeek-V4.1-Flash Coder**<br><sub>192 experts, IQ2_XXS</sub> | 2&nbsp;×&nbsp;V100 | 192 Go, [converti](docs/recommended-models.fr.md#deepseek-v41-flash-coder-sur-deux-v100) | **103** jetons/s sur du code, 71 sur du texte, avec son brouillon DSpark | 719 jetons/s à 4K | pas de référence BF16 pour ce paquet ([le détail](docs/measured-details.fr.md#le-détail-des-mesures)) |
| **Qwen3.8-Flash-Next**<br><sub>mélange d'experts</sub> | 2&nbsp;×&nbsp;V100 | 115 Go, `UD-Q4_K_XL` | **152** jetons/s sur une longue réponse avec réflexion, 107 sur une courte | 3 008 jetons/s à 4K, 3 547 à 16K, 3 438 à 32K | KLD 0,04929, même 1er choix 92,73 % |
| **Tinfield-1**<br><sub>le Flash-Next réentraîné</sub> | 2&nbsp;×&nbsp;V100 | 115 Go, [converti](docs/recommended-models.fr.md#tinfield-1-le-flash-next-réentraîné-sur-deux-v100) | **151** jetons/s sur une longue réponse avec réflexion, 113 sur une courte | 3 012 jetons/s à 4K, 3 496 à 16K, 3 407 à 32K | contre le BF16 du Flash-Next : KLD 0,04900, même 1er choix 92,82 % |
| **Mistral 5 Nano**<br><sub>mélange d'experts, 95B dont 7B actifs, entrée d'images</sub> | 2&nbsp;×&nbsp;V100 | 59,2 Go, le paquet officiel | **142** jetons/s avec son brouillon sur une conversation, 559 sur une sortie structurée | 4 063 jetons/s à 4K, 4 057 à 16K, 3 917 à 32K | KLD 0,00539, même 1er choix 97,34 % (21 conversations de sa suite) |
| **Hy4-flash**<br><sub>220B, dont 12B actifs</sub> | 2&nbsp;×&nbsp;V100 | 159 Go, le paquet officiel | **81** jetons/s sur une longue réponse avec réflexion, 90 sur du code | 507 jetons/s à 4K, 837 à 16K | KLD 0,20921, même 1er choix 86,22 % |

Mesuré sur une seule machine : 2 × V100-SXM2 32 Go à leur limite de puissance d'origine, 300 W (sur des liens PCIe 3.0 x16 et
x4, [pair à pair coupé](docs/changed-from-basalt.fr.md)), Intel Core i9-14900K, 96 Go de mémoire, Windows 10, CUDA 12.6, pilote NVIDIA 561.17, les
paquets sur des SSD NVMe (ceux de DFlash 2 et de Mistral 5 Nano sur un SSD SATA). Mesuré les 27 et 28 décembre 2026, avec la
version de ce dépôt, un modèle après l'autre, la v0.17 à côté : les deux versions l'une après l'autre, tantôt l'une d'abord,
tantôt l'autre. Une seconde séance, dans l'autre ordre, a mesuré Qwen3.8-27B, DaisyRose-27B, l'écriture de Tinfield-1 et
l'écriture de Hy4-flash : ces vitesses sont la moyenne des deux, les autres viennent d'une séance. Les chiffres de
`basalt-bench` de la v0.17, des mêmes jours, sont dans [Nouveautés de la v0.18](docs/whats-new/v0.18.fr.md#nouveautés-de-la-v018). Mistral 5 Nano, nouveau
dans la v0.18, a été mesuré seul, sa justesse sur 21 conversations de sa suite. Les vitesses d'écriture du DeepSeek Coder, du
Flash-Next, de Tinfield-1 et de Hy4-flash sont mesurées par le serveur, après une chauffe : la médiane de trois réponses, de
deux pour une longue. Les autres vitesses sont celles de `basalt-bench` : la moyenne de ses passages 2 et 3, sans le premier, à
froid. La justesse est mesurée par le contrôle de Basalt (`basalt-bench --kld 100` : 100 morceaux par le chemin de décodage,
contre la référence BF16 ; pour Qwen4-35B-A3B, Qwen3.6-35B-A3B et Gemma 4, `--quality` sur la suite de 417 conversations de
l'amont). Pour le Flash-Next et Hy4-flash, ce passage fixe les déplacements de leurs experts (`--adapt-fixed`,
`--diag-tier-frozen`), pour que le chiffre se répète d'un passage à l'autre ; celui de Tinfield-1 bouge un peu. Tinfield-1 n'a
pas de référence BF16 à lui : contre celle du Flash-Next, son chiffre mesure son écart au Flash-Next en BF16, réentraînement
compris.

## La page

Le serveur a sa propre page, en français ou en anglais : des conversations, gardées dans votre navigateur ou, si vous le choisissez, sur le
serveur ; des images et des vidéos ; la voix ; un moniteur en direct ; et les principaux réglages du moteur.

<p align="center"><img src="docs/img/lapilli-chat.png" alt="La page de discussion de Lapilli : une question, la réflexion repliée et la réponse mise en forme, avec son tableau" width="720"></p>

<details><summary><b>Le Moniteur, un téléphone, À propos, les réglages du moteur et les experts</b></summary>

<p align="center"><img src="docs/img/lapilli-monitor.png" alt="Le Moniteur pendant l'écriture : l'état du modèle, la vitesse d'écriture, les deux V100 et le processeur" width="600">&nbsp;&nbsp;<img src="docs/img/lapilli-phone.png" alt="La page de discussion sur un téléphone" width="178"></p>
<p align="center"><img src="docs/img/lapilli-about-fr.png" alt="La fenêtre À propos : les réglages de la page, « Garder les conversations et les images sur le serveur » allumé, et ce que garde le serveur" width="860"></p>
<p align="center"><img src="docs/img/lapilli-settings.png" alt="La rubrique Réglages du moteur du Flash-Next : la longueur du contexte, la lecture des images, les brouillons et le même texte à chaque fois, gardés pour chaque modèle" width="600"></p>
<p align="center"><img src="docs/img/lapilli-experts.png" alt="L'onglet Experts : les 24 576 experts du Flash-Next, selon l'endroit où ils sont gardés et la fréquence de leurs lectures" width="860"></p>
<p align="center"><sub>La page de discussion et la même page sur un téléphone, avec le Qwen3.8-Flash-Next sur deux V100 ; une image faite par
Qwen Image 2.1 Turbo et une vidéo avec son son faite par LTX-2.3, dans l'onglet Images ; le Moniteur (l'onglet au tracé de pouls) et
l'onglet Experts (aux trois hexagones), les 24 576 experts du Flash-Next, pendant l'écriture d'un code ; la fenêtre À propos (le
bouton ⓘ au bout des onglets), avec les conversations et les images gardées par le serveur ; la rubrique Réglages du moteur du
Flash-Next. Captures de cette version. La page s'ouvre en anglais, et passe en français dans About, <b>Page settings</b>.</sub></p>

</details>

## Démarrage rapide (Windows)

1. Télécharger `lapilli-v100-v0.18.0-v100.1-windows-x64.zip` depuis les
[versions](https://github.com/chris83-dev/lapilli-v100/releases) et le décompresser. Il contient `bin\` (`basalt`,
`basalt-bench`, `basalt-device`, `basalt-vision`, `sd-server` et `sd-cli` pour l'onglet Images, `speech` pour la voix), le
serveur, la page, `data\`, `docs\`, `pyproject.toml` et `uv.lock`, et les licences, compilés pour les huit familles de modèles ; comme les archives de
Basalt, ni bibliothèques CUDA ni environnement Python.
2. Installer un pilote NVIDIA qui prend en charge CUDA 12.6 (essayé :
561.17), cuBLAS 12 dans le `PATH` (`cublas64_12.dll`, `cublasLt64_12.dll` : le CUDA Toolkit 12.6 à 12.9 l'installe ; la
bibliothèque d'exécution de CUDA est dans les programmes) et le Microsoft Visual C++ 2015-2022 Redistributable (x64) pour l'onglet Images et la voix.
3. Créer
l'environnement Python à la racine de l'archive avec [uv](https://docs.astral.sh/uv/getting-started/installation/) : `uv sync`
(il installe un Python 3.12 à 3.14 quand la machine n'en a pas), puis `bin\basalt doctor` vérifie le pilote, les cartes, cuBLAS et
les paquets Python.
4. Télécharger un paquet et lancer le serveur avec sa commande (voir [Modèles
recommandés](docs/recommended-models.fr.md#modèles-recommandés)), puis ouvrir `http://127.0.0.1:8080/`. L'onglet Images est là dès le départ :
installez-y un modèle. La voix s'allume dans À propos ([pas à pas](docs/voice-tutorial.fr.md)).

## Prérequis

- Une ou plusieurs cartes NVIDIA V100 : une carte de 32 Go pour Qwen4-35B-A3B, Qwen3.6-35B-A3B, le 27B, DaisyRose-27B,
  Inkling 2 Mini et Gemma 4 26B A4B ; deux pour le DeepSeek Coder, le Flash-Next, Tinfield-1, Mistral 5 Nano et Hy4-flash tels que mesurés.
  Essayé par des utilisateurs : des V100 PCIe 32 Go, seules et par paires, des V100-SXM2 32 Go par deux et par trois,
  une V100-SXM2 16 Go et quatre reliées par NVLink, avec le Flash-Next, Qwen4-35B-A3B, Gemma 4 ou Inkling 2 Mini (voir
  [Essayé par la communauté](#essayé-par-la-communauté)).
- Windows 10 ou 11 x64, ou Linux (lancé par des utilisateurs sous Docker avec CUDA 12.6 (une fois sous Linux Mint 22.3), sous
  Ubuntu 22.04, sous Ubuntu 26.04 avec CUDA 12.8 ou 12.9 et sous Debian 13 avec CUDA 12.9 ; les étapes de compilation ci-dessous sont pour Windows).
- CUDA Toolkit 12.6 à 12.9 (CUDA 13 a abandonné Volta), Visual Studio 2022 Build Tools (C++), CMake 3.24+, Ninja, et
  [uv](https://docs.astral.sh/uv/getting-started/installation/) pour l'environnement Python du serveur (il installe Python 3.12 à 3.14).
- De la mémoire vive et un SSD rapide pour les experts qui ne tiennent pas dans les cartes. Essayé avec 96 Go de mémoire.
  Le Qwen4, le Flash-Next, Tinfield-1, le DeepSeek Coder et Hy4-flash lisent aussi une table dans le paquet à chaque jeton
  (la table n-gram du Qwen4, la table de jetons par couche du Flash-Next, les tables engram du DeepSeek et de Hy4-flash).
  Sous Linux, le moteur la lit directement sur le disque, sans passer par le cache des fichiers (`--ple-io direct`, le
  défaut) : la vitesse du disque se voit à la lecture des messages ; `--ple-io ram` garde toute la table en mémoire dès le
  départ, si la mémoire peut la tenir. Sous Windows, les lectures passent par le cache des fichiers
  ([docs/platforms.md](docs/platforms.md#windows-limitations), en anglais).
- Pour l'onglet Images : de la place sur le disque pour ses modèles (13 à 40 Go chacun) ; l'archive Windows contient
  `sd-server`, et l'onglet installe `ffmpeg` pour les vidéos (sous Linux : compiler `sd-server` et installer `ffmpeg`, voir
  [docs/images.md](docs/images.md)).
- Pour la voix : 1 Go sur le disque pour une langue et 4 Go de mémoire libre, et un micro sur l'appareil dont le navigateur
  montre la page. Pas besoin d'une deuxième carte ([avant de commencer](docs/voice-tutorial.fr.md#avant-de-commencer)).

## Nouveautés de la v0.18

<a name="mettre-à-jour-depuis-la-v017"></a>Les mêmes réponses que la v0.17, à la même vitesse ou plus vite, et Basalt 0.11.0 dessous.

- **Mistral 5 Nano, sur deux V100** : un onzième modèle, 95 milliards de paramètres dont environ 7 actifs, avec la lecture d'images. Il écrit
  une conversation à 142 jetons/s.
- **Le Flash-Next et Tinfield-1 écrivent plus vite sur deux V100** : de 98 à 110 jetons/s sur une conversation pour le premier, de 98 à 109
  pour le second.
- **Le DeepSeek-V4.1-Flash Coder répond plus tôt** : le premier mot d'un message de 160 jetons en 0,6 s au lieu de 1,2, d'un message de
  5 800 jetons en 7,1 s au lieu de 9,7.
- **Des adaptateurs LoRA sur la tête de sortie** du Qwen4-35B-A3B, du Flash-Next et de Tinfield-1, écrits par duan78.
- **La page peut avoir son propre port** (`--web-port`), les images marchent avec plusieurs modèles chargés, et une pause posée par un autre
  programme se voit dans la page.
- **83 défauts réparés**, dont certains dans le moteur.

**[Toutes les nouveautés de la v0.18](docs/whats-new/v0.18.fr.md)**, avec la façon dont chaque chiffre a été mesuré, et
**[comment mettre à jour depuis la v0.17](docs/whats-new/v0.18.fr.md#mettre-à-jour-depuis-la-v017)**.

Les versions d'avant : <a name="nouveautés-de-la-v017"></a><a name="mettre-à-jour-depuis-la-v016"></a>[v0.17](docs/whats-new/v0.17.fr.md) · <a name="nouveautés-de-la-v016"></a><a name="mettre-à-jour-depuis-la-v014"></a>[v0.16](docs/whats-new/v0.16.fr.md) · <a name="nouveautés-de-la-v014"></a>[v0.14](docs/whats-new/v0.14.fr.md) · <a name="nouveautés-de-la-v013"></a>[v0.13](docs/whats-new/v0.13.fr.md) · <a name="nouveautés-de-la-v012"></a>[v0.12](docs/whats-new/v0.12.fr.md) · <a name="nouveautés-de-la-v011"></a>[v0.11](docs/whats-new/v0.11.fr.md) · <a name="nouveautés-de-la-v010"></a>[v0.10](docs/whats-new/v0.10.fr.md) · <a name="nouveautés-de-la-v09"></a>[v0.9](docs/whats-new/v0.9.fr.md) · <a name="nouveautés-de-la-v08"></a>[v0.8](docs/whats-new/v0.8.fr.md) · <a name="nouveautés-de-la-v07"></a>[v0.7](docs/whats-new/v0.7.fr.md) · <a name="nouveautés-de-la-v06"></a>[v0.6](docs/whats-new/v0.6.fr.md)

## Images et vidéo

L'onglet **Images** de la page dessine une image d'après une description, retouche vos propres images, et fait des vidéos
jusqu'à cinq secondes, avec leur son pour LTX-2.3. Il fait tourner le `sd-server` de stable-diffusion.cpp sur une carte, comme
un second moteur : les cartes ne portent par défaut qu'un moteur à la fois, donc une image décharge le modèle de discussion et démarre
`sd-server`, et le message de discussion suivant l'arrête et recharge le modèle de discussion. Pendant le dessin, la page
montre un aperçu grossier et le temps restant. Une vidéo revient en MP4, faite par `ffmpeg`, prête à jouer dans la page.

<p align="center"><img src="docs/img/lapilli-images.png" alt="L'onglet Images : une image faite par Qwen Image 2.1 Turbo d'après une description" width="390">&nbsp;&nbsp;<img src="docs/img/lapilli-video.png" alt="L'onglet Images avec LTX-2.3 Video : une vidéo avec son son, prête à jouer" width="462"></p>

| Dans la page | Ce qu'il fait | Sur une V100 | Licence du modèle |
|---|---|---|---|
| **Qwen Image 2.1 Turbo** | des images en 8 étapes, et des retouches d'après des images de référence | 11,4 s en 1024&nbsp;×&nbsp;1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image 2.1** | plus lent et plus fin, avec le guidage et une description négative | 101 s en 1024&nbsp;×&nbsp;1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image Edit 2511 Lightning** | retouche vos images en 8 étapes | 55 s en 1024&nbsp;×&nbsp;1024 | Apache 2.0 |
| **Qwen Image Edit 2511** | retouche vos images en gardant les visages, les objets et le texte tels quels | 229 s en 1024&nbsp;×&nbsp;1024 | Apache 2.0 |
| **Wan 2.2 Video** | une vidéo d'après une description, ou d'après une image de départ | 276 s pour 5 s en 832&nbsp;×&nbsp;480 | Apache 2.0 |
| **LTX-2.3 Video** | une vidéo **avec son son**, d'après une description ou une image de départ | 59 s pour 5 s en 768&nbsp;×&nbsp;512 | [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) |

Temps du clic au fichier fini dans la page, le modèle déjà chargé (le second travail d'affilée). Le premier travail après
un message de discussion, ou après un changement de modèle, démarre `sd-server` et lit d'abord les fichiers du modèle :
12 s de plus pour la Turbo, ses fichiers sur un SSD NVMe.

**L'onglet installe ses modèles lui-même.** L'archive Windows contient `sd-server`, compilé pour sm_70, et aucun modèle
d'image : choisissez un modèle dans l'onglet, acceptez ses licences, cliquez sur **Installer**. Le serveur télécharge ses
fichiers depuis Hugging Face, aux révisions mesurées ici, vérifie chacun par son SHA-256 et le met en place ; un
téléchargement coupé reprend là où il s'est arrêté. Chaque modèle a sa propre licence, comme les encodeurs de texte que
certains utilisent : lisez-les avant d'utiliser ce qu'ils produisent. Tailles, licences, l'installation à la main (Linux, vos
propres fichiers) et les options du serveur : [docs/images.md](docs/images.md) (en anglais).

## La voix

Cliquez sur le micro dans la discussion, et parlez. Elle entend quand vous avez fini, répond à voix haute, et se tait quand
vous l'interrompez. Ce qui est dit s'écrit dans la discussion comme une conversation au clavier, et vous pouvez continuer à y
écrire.

**[La voix, pas à pas](docs/voice-tutorial.fr.md)** : de rien à une conversation, puis à votre téléphone, en dix minutes.

<p align="center"><img src="docs/img/lapilli-voice-fr.png" alt="Une conversation à voix haute dans la discussion : trois questions entendues et leurs réponses, et l'orbe de la voix pendant qu'elle parle" width="860"></p>

Tout tourne sur votre machine, à côté du modèle, qui ne change pas. La réponse commence 0,7 s après votre dernier mot, avec le Qwen3.6-35B-A3B sur
une V100, l'oreille sur l'autre et la voix sur le processeur. Elle parle français et anglais, suit votre voix plutôt que la télévision, et
marche depuis un téléphone. **[Tout sur la voix](docs/voice-overview.fr.md)** : ses parties, leurs licences, et ce que chacune donne à la mesure.

## Benchmarks

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench/qwen4-dark.svg"><img src="docs/assets/bench/qwen4-light.svg" alt="Qwen4-35B-A3B sur une V100 : écriture et lecture, son paquet officiel et sa version GPTQ" width="860"></picture></p>
<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench/a3b-writing-dark.svg"><img src="docs/assets/bench/a3b-writing-light.svg" alt="Qwen3.6-35B-A3B sur une V100 : la vitesse d'écriture sur huit consignes, Lapilli v0.11 contre llama.cpp à 250 W et contre les chiffres publiés par NInfer à 200 W" width="860"></picture></p>

Les barres pleines ont été mesurées ici, sur la même carte, avec le même client et les mêmes consignes ; les barres
hachurées sont les chiffres publiés par un autre projet. La comparaison avec les autres moteurs a été mesurée avec la v0.11, le graphique des deux paquets de Qwen4-35B-A3B avec la v0.16 ; la v0.16 contre la v0.14, modèle par modèle : [contre la v0.14](docs/benchmarks.md#against-v014) (en anglais).
**[Tous les graphiques, leurs tableaux, leurs données et leurs conditions](docs/benchmarks.md)** (en anglais), y compris les consignes
où un autre moteur est devant · **[How Lapilli runs on a V100](docs/v100.md)** (en anglais) : ce qui remplace ce qu'a Blackwell, ce que chaque partie a apporté et ce qui n'a
pas aidé.

## Essayé par la communauté

**[Lapilli sur Reddit](https://www.reddit.com/user/Fit-Blueberry-5390/)** : les nouvelles de chaque version, vos questions et vos propres chiffres.

Des utilisateurs ont essayé Lapilli sur leurs propres machines et ont tout partagé. Leurs chiffres, tels qu'ils les ont
donnés :

| | Machine | Ce qu'ils ont fait tourner | Leurs résultats |
|---|---|---|---|
| **[nebod99](docs/community/one-v100-pcie-linux.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 Go, Linux (CUDA 12.6.3 sous Docker), i9-10940X, 96 Go | v0.4, Qwen3.8-Flash-Next `IQ3_S`, un message de 7 242 jetons, réflexion allumée | **100,9 jetons/s** à 128K de contexte (Strata : 55,6), premier jeton en **8,7 s** (22,6) ; sur plus de 2 500 questions, la même justesse que Strata |
| **[ildargiv](docs/community/v100-16gb-linux.md)** | 1&nbsp;×&nbsp;V100-SXM2 **16 Go**, Ubuntu 22.04, Ryzen 5 5600G, 96 Go | v0.4, Qwen3.8-Flash-Next `IQ3_XXS`, la première carte de 16 Go | **67,8 / 76,0 / 70,4 jetons/s** en écriture après des messages de 1K / 8K / 32K (Strata, un autre paquet avec son brouillon, une seule passe : 91,4 / 89,3 / 94,6) ; lecture 497 / 1 033 / 1 174 jetons/s ; un réglage stable pour 16 Go |
| **[Csavoldi](docs/community/inkling2-mini.md)** | 2&nbsp;×&nbsp;V100 PCIe 32 Go, une en service | **Inkling 2 Mini** porté sur Lapilli : Basalt v0.5.5 fusionné avec les chemins Volta | **69 jetons/s** en écriture (60,5 à 42K, 44,4 à 165K) ; lecture 850 jetons/s sur un message court (439 à 42K, 211 à 165K) ; contexte de 512K ; 5 sur 5 au premier choix contre llama.cpp |
| **[koldfrontier](docs/community/two-v100-pcie-linux.md)** | 2&nbsp;×&nbsp;V100 32 Go, les deux en service, Ubuntu 26.04, 2 × Xeon Gold 6138, 192 Go | v0.4 et v0.5, des versions réentraînées du Qwen3.8-Flash-Next en Q5_K, deux créneaux de 262K | v0.4 : deux demandes à la fois à **69,8 jetons/s chacune** (Strata : 52,0), plus long arrêt à côté d'un message de 109K **0,19 s** (7,0) ; une seule demande 76 (Strata : 86) ; la v0.5 à la même vitesse que la v0.4 ; accès pair à pair exact à l'octet sur cette carte mère |
| **[nkhaooat](docs/community/three-engines-two-v100-pcie.md)** | 2&nbsp;×&nbsp;V100 PCIe 32 Go (Gen3 x8, pair à pair allumé), Ryzen 9 7945HX3D, 96 Go, Linux | v0.5, Qwen3.8-Flash-Next `UD-Q4_K_XL`, contexte de 262K, deux créneaux, contre Strata et sFNX sur 966 essais notés | la même justesse que les deux autres (860 réussis ; Strata 864, sFNX 858) ; **146,2 jetons/s** sur des retouches et **117,6** sur du code (sFNX 107,7 / 101,3, Strata 59,5 / 77,1) ; lecture 1 453 jetons/s à 35,8K (sFNX 2 060) |
| **[igorxp5](docs/community/one-v100-avx-only-v0.12.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 Go, 2 × Xeon E5-2660 v2 (**sans AVX2**, sans FMA), 112 Go sur 2 nœuds NUMA (48 + 64 Go, 3 canaux sur 4 sur l'un), Linux | v0.12, les noyaux d'experts AVX1 du processeur dans le moteur, Qwen3.8-Flash-Next `UD-IQ3_XXS`, contexte int8, 66K de contexte | l'étage des experts sur le processeur tourne sur un processeur sans AVX2, désormais dans le moteur : **132,6 jetons/s** en écriture (conv 90,8 / struct 158,7 / prose 81,4), lecture 1 050 / 1 081 jetons/s à 16K / 64K, une carte à 250 W (v0.7 : 135,7) |
| **[themactep](docs/community/v100-16gb-avx-only-v0.11.md)** | 4&nbsp;×&nbsp;V100-SXM2 **16 Go** (paires NVLink), Xeon E5-2697 v2 (sans AVX2), 121 Gio, Linux | la v0.11 avec la disposition 16 Go de leur fork, Qwen3.8-Flash-Next `UD-IQ3_XXS`, sur une à quatre cartes | le pair à pair exact à l'octet entre les quatre cartes, dont deux paires par NVLink ; écriture **39,0 jetons/s** sur deux cartes et **57,2** sur trois (20,4 sur une, 31,1 sur quatre) ; lecture 833 et 882 jetons/s à 8K (307 sur quatre) |
| **[rolsch](docs/community/one-v100-qwen4-debian.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 Go à 250 W, Debian 13 (CUDA 12.9), 2 × Xeon E5-2673 v4, 512 Go | v0.14 (`5e0c7193e`), **Qwen4-35B-A3B** NVFP4-GPTQ, tous les experts sur la carte, le serveur d'images à côté | **de 110,5 à 175,5 jetons/s** en écriture, sur huit sortes de demandes (JSON structuré 175,5, code 140,7, conversation 127,8, prose 118,4, récit 110,5) ; lecture **2 725 / 2 975 / 2 950 / 2 795 jetons/s** à 4K / 16K / 32K / 64K |
| **[BumBee-dev](docs/community/three-v100-sxm2-flash-next.md)** | 3&nbsp;×&nbsp;V100-SXM2 32 Go, 192 Go, Ubuntu 26.04 | v0.11 (`e684ba17`), une variante de Qwen3.8-Flash-Next en `IQ4_XS`, ses couches réparties sur les trois cartes, contexte de 1M | tous les experts sur les cartes ; écriture **135,4 jetons/s** (prose 84,6, Python 143,4, JSON 178,2) ; lecture 1 327 / 1 440 / **2 352 jetons/s** à 7K / 27K / 91K (un autre moteur : 2 015 / 2 929 / 3 546), avant que la v0.16 n'accélère la lecture des cartes en ligne |
| **[SingingFrog7](docs/community/one-v100-pcie-qwen4-drives.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 Go à 180 W, puis 250 W, 2 × Xeon E5-2697A v4, 192 Go, Linux | v0.12 (`c9618b442`), **Qwen4-35B-A3B** NVFP4-GPTQ, contexte de 262K, depuis deux disques NVMe | le même message de 24K lu à 1 392 jetons/s depuis un disque et à **2 862 jetons/s** depuis un plus rapide (3 044 à 250 W) ; écriture **117,8 jetons/s** ; sur une V100 **16 Go**, 2 911 et 99,0 |
| **[SabaTech-dev](docs/community/two-v100-sxm2-qwen4-pool.md)** | 2&nbsp;×&nbsp;V100-SXM2 32 Go à 200 W et 1 275 MHz, sans NVLink, 61 Go, Linux (CUDA 12.9) | v0.14 (`5e0c719`), **Qwen4-35B-A3B** NVFP4 sur une carte, puis sur deux avec un moteur par carte (`pool`), contre 1Cat-vLLM 1.6.1 sur les deux cartes | une réponse : **139,0 jetons/s** sur une carte (1Cat-vLLM : 113,6) ; six à la fois : **330,6** sur deux (266,8) ; lecture 3 292 jetons/s à 24K (4 510, sur deux cartes) ; 39 réponses justes sur 40 (40) |
| **[nebod99](docs/community/one-v100-gemma4-lora.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 Go, Linux (CUDA 12.6.3) | v0.16, **Gemma 4 26B A4B** avec un **adaptateur LoRA**, que nebod99 avait demandé, contexte de 128K | 37 demandes sur 37 répondues comme il faut ; écriture **206 jetons/s** avec l'adaptateur chargé mais pas utilisé (205 sans lui), **189** avec lui ; 174 et 164 après un message de 7K ; les mêmes réponses avec et sans brouillon |
| **[863944536](docs/community/two-v100-sxm2-x8-x16.md)** | 2&nbsp;×&nbsp;V100-SXM2 32 Go à 249 W, sans NVLink, une en PCIe x8 et une en x16, Xeon E5-2696 v3, 123 Gio, Ubuntu 26.04 (CUDA 12.9) | v0.16 et v0.17, Qwen3.8-Flash-Next `UD-Q4_K_XL`, contexte de 262K, chaque carte à son tour en carte principale | 3 à 9 % plus vite avec la carte en x16 d'abord : **151,6 / 142,8 / 106,9 jetons/s** (réflexion, code, conversation), un message de 26K lu à **3 785 jetons/s** ; environ 145 jetons/s dans deux séances d'essai d'un agent, 120 en moyenne dans ses vraies tâches ; `split` aussi rapide que `peer`, ou plus lent |
| **[Factual6672](docs/community/two-v100-pcie-qwen4-q8.md)** | 4&nbsp;×&nbsp;V100 PCIe 32 Go à 250 W, deux en service, i5-7600K, 64 Go, Linux Mint 22.3 (Docker) | v0.16 et v0.17, **Qwen4-35B-A3B** depuis son propre GGUF Q8_0, ses couches réparties sur deux cartes, contexte de 262K, contre Ollama 0.40.25 (trois cartes, contexte de 1M) | v0.17 : **137 jetons/s** en moyenne sur quatre sortes de demandes (Ollama : 83), lecture **6 219 / 6 641 jetons/s** à 13K / 28K (1 587 / 1 377), 21 réponses connues justes sur 21 (19 ; trop peu de questions pour comparer) ; la même vitesse que la v0.16 |
| **[huh-admin](docs/community/one-v100-qwen4-fine-tune.md)** | 1&nbsp;×&nbsp;V100-SXM2 32 Go (CUDA 12.8) | une version réentraînée de **Qwen4-35B-A3B** (`CVLTAI/Eleutheria`), convertie sur place depuis ses poids BF16, avec le brouillon DFlash 2 du modèle d'origine, contexte de 16K, quatre places | écriture **95 à 109 jetons/s** en prose et **138 à 146** en JSON structuré (85 à 90 et 90 à 95 sans brouillon) ; la conversion qu'une V100 sait lire |
| **[Factual6672](docs/community/two-v100-pcie-mistral5-nano.md)** | 2&nbsp;×&nbsp;V100 PCIe 32 Go à 250 W, i5-7600K, 64 Go, Linux Mint 22.3 (Docker) | v0.18, **Mistral 5 Nano**, le premier retour hors de notre machine, jusqu'à un message de 961 319 jetons | écriture à **144 jetons/s** en conversation, 530 en sortie structurée, et **318** avec quatre demandes à la fois ; lecture **3 748 / 3 636 / 3 487 jetons/s** à 4K / 16K / 32K ; les codes cachés retrouvés à 124K, 226K et 961K ; une seule carte avec ce processeur à 4 cœurs : 79 jetons/s |
| **[nebod99](docs/community/one-v100-deepseek-1214.md)** | 1&nbsp;×&nbsp;V100 PCIe 32 Go, Linux (Docker), i9-10940X, 192 Go | v0.18, le **DeepSeek-V4.1-Flash 1214** entier (384 experts par couche, GSQ-RCO `IQ2_XXS`, 258,6 Go), ses 123 Gio d'experts en RAM, contexte de 128K, un seul passage ; et **Mistral 5 Nano** sur la même carte | le premier retour du DeepSeek entier sur une seule V100 : écriture à **38,8 jetons/s** après un message court et **34,8** après un message de 7K, lu à 476 jetons/s ; Mistral 5 Nano : **129 jetons/s** |
| **[penink-WH](docs/community/six-v100-power9.md)** | 6&nbsp;×&nbsp;V100-SXM2 **16 Go**, IBM AC922 (**POWER9**), CUDA 12.4 | v0.18 avec son propre portage pour ppc64le, le **DeepSeek-V4.1-Flash 1214** entier en `UD-IQ1_M` sur six cartes | le premier Lapilli sur un processeur qui n'est pas x86 : écriture à **60,8 jetons/s**, lecture **882 / 1 105 jetons/s** à 8K / 32K ; `numactl` y est indispensable |

Merci à nebod99, ildargiv, Csavoldi, koldfrontier, nkhaooat, igorxp5, themactep, rolsch, BumBee-dev, SingingFrog7, SabaTech-dev, 863944536, Factual6672, huh-admin et penink-WH. Lapilli n'avait jamais tourné
que sur une seule machine ; vous l'avez emmené sous Linux, sur une seule carte, sur une V100 de 16 Go, vers un nouveau
modèle, sur des paires PCIe avec le pair à pair allumé, sur un processeur sans AVX2 et sur quatre cartes reliées par NVLink,
en le mesurant avec soin contre d'autres moteurs et en écrivant ce qu'il faut pour refaire la même chose. Chaque
propriétaire de V100 profite de votre travail.

## Compiler

Depuis une *x64 Native Tools Command Prompt for VS 2022* :

```bat
git clone https://github.com/chris83-dev/lapilli-v100 lapilli && cd lapilli
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build70
```

Les exécutables arrivent dans `bin\`, compilés pour les huit familles des onze modèles de [Les modèles](#les-modèles)
(DaisyRose-27B et Tinfield-1 sont le 27B et le Flash-Next réentraînés). Une liste en compile moins :
`"-DBASALT_MODELS=qwen4exp;qwen35"` ([leurs noms](docs/building.md#building-only-some-models)). Trois modèles de Basalt sont
laissés de côté : ERNIE-5.5-Flash, qui ne compile pas pour une V100 (un défaut de Basalt, voir le
[fil 47](https://github.com/chris83-dev/lapilli-v100/issues/47)) ; GLM-5.3-Flash, jamais essayé sur une V100 ;
Muse Glimmer 1.5, dont les noyaux utilisent des instructions qu'une V100 n'a pas. Leurs pages restent dans `docs\`, comme dans les
archives de Basalt. Une compilation complète des huit familles de la v0.18, essais compris, a pris 13 min
sur un i9-14900K de 24 cœurs avec 14 travaux en parallèle. La compilation fait aussi l'environnement Python du serveur
(`.venv`) avec uv, pris dans le `PATH` ou téléchargé à la configuration ; `-DBASALT_PYTHON_ENV=OFF` vous le laisse (`uv sync`). `-DBUILD_TESTING=ON` ajoute les essais de parité (`ctest --test-dir build70 -L
gpu`). Sous Linux, des utilisateurs l'ont compilé avec les mêmes options CMake (voir leurs rapports).

## Pour aller plus loin

- <a name="modèles-recommandés"></a><a name="qwen4-35b-a3b-sur-une-seule-v100"></a><a name="qwen36-35b-a3b-sur-une-seule-v100"></a><a name="qwen38-27b-sur-une-seule-v100"></a><a name="inkling-2-mini-sur-une-seule-v100"></a><a name="daisyrose-27b-le-27b-réentraîné-sur-une-seule-v100"></a><a name="gemma-4-26b-a4b-sur-une-seule-v100"></a><a name="deepseek-v41-flash-coder-sur-deux-v100"></a><a name="qwen38-flash-next-sur-deux-v100"></a><a name="tinfield-1-le-flash-next-réentraîné-sur-deux-v100"></a><a name="mistral-5-nano-sur-deux-v100"></a><a name="hy4-flash-sur-deux-v100"></a>[Les modèles recommandés](docs/recommended-models.fr.md) : pour chaque modèle, le paquet à télécharger, la commande qui le lance et ses réglages.
- <a name="le-détail-des-mesures"></a>[Le détail des mesures](docs/measured-details.fr.md) : la mémoire, les longs contextes et la justesse, derrière les chiffres.
- [Comment Lapilli tourne sur une V100](docs/v100.md) (en anglais) : ce qui remplace ce que Blackwell possède, ce que chaque partie a apporté.
- <a name="ce-qui-change-par-rapport-à-basalt"></a>[Ce qui change par rapport à Basalt](docs/changed-from-basalt.fr.md) : ce que ce portage ajoute, remplace et laisse de côté.
- [Toutes les versions](docs/whats-new/index.fr.md) : les nouveautés et les mises à jour, version par version.
- [Lancer le serveur](docs/running.md), [son API](docs/api.md), [chaque réglage](docs/configuration/index.md) (en anglais) : la référence.

## Pas essayé

NVLink avec l'accès pair à pair allumé (un utilisateur l'a fait tourner sur quatre cartes de 16 Go : voir son rapport) ;
les modèles autres que le Flash-Next, Qwen4-35B-A3B et Gemma 4, et l'onglet Images, sous Linux ; la voix sur une V100 sous Linux, et sur un iPhone ; d'autres paquets que ceux ci-dessus (et `IQ3_S`,
`IQ3_XXS` et des versions réentraînées du Flash-Next, lancés par des utilisateurs) ;
ERNIE-5.5-Flash et les autres modèles de l'amont absents ci-dessus ; les paquets NVFP4 de la famille du Flash-Next ; le
partage du mélangeur GDN entre deux cartes qui ne sont pas pareilles ; un processeur sans AVX2 (le chemin AVX1, celui
d'Igorxp5, lancé par son auteur sur la v0.12) ; une compilation avec CUDA 12.8 (deux utilisateurs l'ont faite, sous Linux).

## Assistance

Ce fork est partagé tel quel, dans l'espoir qu'il aide d'autres propriétaires de V100. Il n'y a aucune promesse d'assistance
ni de mise à jour. Les tickets peuvent être lus, mais peuvent rester sans réponse.

## Remerciements et licence

MIT, comme Basalt ([LICENSE](LICENSE)). Lapilli repose sur le travail d'autres personnes :

- [Basalt](https://github.com/jesdga95/basalt) de Jesús Gulfo (MIT) : le moteur, ses familles de modèles et la console de la
  carte des experts, et le correctif de l'étage des experts à deux cartes de la v0.12 (`a8c99e072`) ; le correctif de
  l'amont de TrigrD3 pour une réponse entre guillemets, dans la v0.13 (`149d900ed`) ; dans la v0.16, ses versions 0.7.0 à
  0.7.3, avec le travail des contributeurs que leurs notes nomment, et 57 de ses commits suivants
  (jusqu'à `aaec0942`), avec le travail de leurs auteurs ; dans la v0.17, ses versions 0.8.0 à 0.10.0, avec le travail des
  contributeurs que leurs notes nomment ; dans la v0.18, sa version 0.11.0, avec le travail des contributeurs que ses
  notes nomment, et des réparations de ses commits suivants, avec le travail de leurs auteurs.
- Andrew Leech : les experts d'Inkling 2 sur la seconde carte, espacés d'un nombre entier de blocs de poids (pull
  request n° 4), la note de `batch_identity` sur la place des experts (pull request n° 9), la lecture des messages INT8
  sur les cœurs tensoriels de la V100 (pull request n° 11), l'arrêt d'un moteur dont le verrou du pilote est incertain
  (pull request n° 6), tous les noyaux chargés au départ en mode peer (pull request n° 8), le numéro de la requête
  d'un créneau (pull request n° 10) et l'attention du brouillon du Qwen4 sur les cœurs tensoriels (pull request n° 15) ;
  Paul Philippov : le rapport sur quatre V100 de 16 Go reliées par NVLink (pull
  request n° 5). b89703001 : la priorité d'une demande (pull request n° 17) ;
  duan78 : les adaptateurs LoRA sur la tête de sortie de la famille du Qwen4 (pull request n° 50).
- [Strata](https://github.com/Niko1221/Strata) de Niko1221 et des contributeurs de Strata (MIT) : l'origine de Basalt, et le
  noyau d'attention de lecture pour V100 utilisé ici.
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT) : les produits dp4a des messages ; le résumé de conversation
  et le **Continue** de sa page, que la page de Lapilli suit.
- [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast) de ddominet (Apache 2.0, d'après ninfer-v100 de geoffwatts
  et ninfer de Neroued) : l'idée des produits FP16 des longs messages du 27B.
- [NInfer](https://github.com/ashalliants/ninfer-3090) d'ashalliants (Apache 2.0, d'après ninfer de Neroued) : que la liste
  du brouillon du Flash-Next laisse de côté des jetons des langues européennes, et que le brouillon DFlash 2 rapporte sur
  Inkling ; sa page de chiffres pour la V100, que [Benchmarks](docs/benchmarks.md) cite.
- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) de leejet (MIT) : le `sd-server` de l'onglet Images.
- La voix : [speech.cpp](https://github.com/nyosegawa/speech.cpp) de nyosegawa (MIT), qui fait tourner les oreilles et
  Qwen3-TTS ; [Pocket TTS](https://github.com/kyutai-labs/pocket-tts) de Kyutai (MIT) et les personnes qui ont prêté leur
  voix ; [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) de Cohere Labs et
  [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) de l'équipe Qwen (Apache 2.0) ;
  [Silero VAD](https://github.com/snakers4/silero-vad) (MIT) et
  [Smart Turn](https://huggingface.co/pipecat-ai/smart-turn-v3) de Pipecat (BSD 2-Clause) ;
  [VoxLock](https://huggingface.co/arbazsiddiqui/voxlock) d'Arbaz Siddiqui et
  [CAM++](https://github.com/modelscope/3D-Speaker) de 3D-Speaker (Apache 2.0), qui reconnaissent votre voix parmi les
  autres. Mesurée sur MInDS-14 (PolyAI), FLEURS (Google), MLS (Vineel Pratap et d'autres) et MediaSpeech (Rostislav
  Kolobov et d'autres), tous CC BY 4.0, et ESC-50 (Karol J. Piczak, CC BY-NC 3.0) : aucun n'est dans la version publiée.
- Les auteurs des modèles (Qwen, Google, DeepSeek, Tencent, Mistral AI, Thinking Machines Lab, RadixArk, badtheorylabs, Wan-AI,
  Lightricks), et les paquets et fichiers : [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) (le Coder à 192 experts),
  [Unsloth](https://huggingface.co/unsloth) (le brouillon DSpark, LTX-2.3 et d'autres fichiers en GGUF),
  [z-lab](https://huggingface.co/z-lab) (DFlash 2), [incoai](https://huggingface.co/incoai) (le DFlash 2 d'Inkling),
  lightx2v (le LoRA Lightning), leejet, QuantStack, city96 et mradermacher (des fichiers GGUF), jesdga (les paquets de
  Basalt).
- [marked](https://github.com/markedjs/marked) (MIT) : la mise en forme du texte de la page ;
  [highlight.js](https://github.com/highlightjs/highlight.js) (BSD 3-Clause) : les couleurs de ses blocs de code. Police
  Geist (SIL Open Font License).

Toutes les mentions sont dans [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Le README de Basalt, avec ses modèles et sa
documentation, est sur [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt) ; le dossier `docs/` de ce dépôt est
la documentation de Basalt, écrite pour Blackwell, où des notes disent ce que fait une V100, avec les pages propres à Lapilli (les modèles recommandés, ce que chaque version a apporté, les bancs, comment il tourne sur une
V100, l'onglet Images, la voix, les adaptateurs LoRA, les rapports de la communauté).

English: [README.md](README.md).
