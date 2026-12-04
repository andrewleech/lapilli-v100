<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/lapilli-banner-dark.png">
    <img src="docs/img/lapilli-banner-light.png" alt="Lapilli : Basalt sur cartes NVIDIA V100. Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, Qwen3.6-35B-A3B, Qwen3.8-27B, Hy4-flash, Inkling 2 Mini, Gemma 4 26B A4B, DaisyRose-27B, Tinfield-1, images et vidéo" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/chris83-dev/lapilli-v100/releases"><img src="https://img.shields.io/github/v/release/chris83-dev/lapilli-v100?label=version&color=c2410c" alt="Dernière version"></a>
  <img src="https://img.shields.io/badge/GPU-NVIDIA%20V100%20%C2%B7%20sm__70-76b900" alt="GPU : NVIDIA V100, sm_70">
  <img src="https://img.shields.io/badge/CUDA-12.6%20%C3%A0%2012.9-0b6bcb" alt="CUDA 12.6 à 12.9">
  <img src="https://img.shields.io/badge/syst%C3%A8me-Windows%20%7C%20Linux-57534e" alt="Systèmes : Windows et Linux">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-57534e" alt="Licence : MIT"></a>
</p>

<p align="center">
  <b>Votre V100 n'a pas dit son dernier mot.</b><br>
  Un portage de <a href="https://github.com/jesdga95/basalt">Basalt</a> pour Volta (compute capability 7.0), avec une page de
  discussion, des images et des vidéos, et un moniteur en direct.
</p>

<p align="center">
  <a href="#les-modèles">Modèles</a> ·
  <a href="#images-et-vidéo">Images et vidéo</a> ·
  <a href="#modèles-recommandés">Téléchargements</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#nouveautés-de-la-v011">Nouveautés</a> ·
  <a href="#essayé-par-la-communauté">Communauté</a> ·
  <a href="#démarrage-rapide-windows">Démarrage rapide</a> ·
  <a href="#compiler">Compiler</a> ·
  <a href="README.md">English</a>
</p>

Basalt ne vise que Blackwell (sm_120). Lapilli est pour les cartes V100 seulement (sm_70) : pour une carte Blackwell, prenez
Basalt. Un seul `basalt.exe` fait tourner sept des neuf familles de modèles de Basalt sur des cartes V100, et leurs versions
réentraînées passées par le convertisseur de Basalt ; le serveur garde les API OpenAI et Anthropic de Basalt et sert la page
de Lapilli à `/` (le tableau de bord de Basalt passe à `/dashboard`). L'onglet **Images** de la page dessine, retouche et
filme, avec le son, par le `sd-server` de [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), sur les
mêmes cartes.

*Les lapilli sont les petits fragments que projette un volcan : de petits morceaux de basalte.*

<p align="center"><img src="docs/img/lapilli-chat.png" alt="La page de discussion de Lapilli : une question, la réflexion repliée et la réponse mise en forme, avec son tableau" width="860"></p>
<p align="center"><img src="docs/img/lapilli-images.png" alt="L'onglet Images : une image faite par Qwen Image 2.1 Turbo d'après une description" width="390">&nbsp;&nbsp;<img src="docs/img/lapilli-video.png" alt="L'onglet Images avec LTX-2.3 Video : une vidéo avec son son, prête à jouer" width="462"></p>
<p align="center"><img src="docs/img/lapilli-monitor.png" alt="Le Moniteur pendant l'écriture : l'état du modèle, la vitesse d'écriture, les deux V100 et le processeur" width="600">&nbsp;&nbsp;<img src="docs/img/lapilli-phone.png" alt="La page de discussion sur un téléphone" width="178"></p>
<p align="center"><img src="docs/img/lapilli-about.png" alt="About : les réglages de la page, Keep conversations and images on the server allumé, et ce que garde le serveur" width="600"></p>
<p align="center"><img src="docs/img/lapilli-settings.png" alt="La carte Engine settings : la longueur du contexte et la lecture des images, gardées pour chaque modèle" width="600"></p>
<p align="center"><img src="docs/img/lapilli-experts.png" alt="L'onglet Experts : les 24 576 experts du Flash-Next, selon l'endroit où ils sont gardés et la fréquence de leurs lectures" width="860"></p>
<p align="center"><sub>La page de discussion et la même page sur un téléphone, avec le Qwen3.8-Flash-Next sur deux V100 ; une image faite par
Qwen Image 2.1 Turbo et une vidéo avec son son faite par LTX-2.3, dans l'onglet Images ; le Moniteur et l'onglet Experts, les
24 576 experts du Flash-Next, pendant l'écriture d'un code ; About, avec les conversations et les images gardées par le serveur ; la carte Engine
settings. Captures de cette version. La page est
en anglais.</sub></p>

> Fondé sur Basalt 0.6.0 et les 469 commits qui le suivent (`main` à `c4556f21`, 30 novembre 2026). Fourni tel quel, sans
> assistance (voir [Assistance](#assistance)).

## Les modèles

| | Cartes | Paquet | Vitesse d'écriture | Lecture du message | Justesse contre le BF16 |
|---|---|---|---|---|---|
| **Qwen3.6-35B-A3B**<br><sub>mélange d'experts, 35B dont 3B actifs</sub> | **1 × V100** | 22,6 Go, le paquet officiel | **278** jetons/s avec son brouillon sur une conversation, 496 sur une sortie structurée | 6 057 jetons/s à 4K, 5 373 à 16K, 4 570 à 32K | KLD 0,01220, même 1er choix 96,77 % (sa suite de conversations) |
| **Qwen3.8-27B**<br><sub>dense, NVFP4</sub> | **1 × V100** | 21 Go, le paquet officiel | **86** jetons/s avec ses brouillons sur une conversation, 235 sur une sortie structurée, 93 sur 32 consignes | 1 201 jetons/s à 16K, 1 078 à 32K | KLD 0,02280, même 1er choix 93,32 % |
| **Inkling 2 Mini**<br><sub>mélange d'experts, 26B</sub> | **1 × V100** | 19,7 Go, le paquet officiel `DQ8` | **137** jetons/s avec son brouillon DSpark sur une conversation, 264 sur une sortie structurée ; **149** et 259 avec DFlash 2 | 2 892 jetons/s à 16K, 2 567 à 32K | KLD 0,00290, même 1er choix 97,82 % |
| **DaisyRose-27B**<br><sub>le 27B réentraîné</sub> | **1 × V100** | 23,7 Go, converti (voir plus bas) | **87** jetons/s avec son brouillon sur une conversation, 205 sur une sortie structurée | 1 207 jetons/s à 16K, 1 086 à 32K | KLD 0,02475, même 1er choix 92,31 % |
| **Gemma 4 26B A4B**<br><sub>mélange d'experts, entrée d'images</sub> | **1 × V100** | 18,4 Go, le paquet officiel | **221** jetons/s avec son brouillon sur une conversation, 350 sur une sortie structurée | 3 855 jetons/s à 16K, 3 170 à 32K | KLD 0,03057, même 1er choix 96,17 % (sa suite de conversations) |
| **DeepSeek-V4.1-Flash Coder**<br><sub>192 experts, IQ2_XXS</sub> | 2 × V100 | 192 Go, converti (voir plus bas) | **97** jetons/s sur du code, 63 sur du texte, avec son brouillon DSpark | | pas de référence BF16 pour ce paquet ([voir plus bas](#le-détail-des-mesures)) |
| **Qwen3.8-Flash-Next**<br><sub>mélange d'experts</sub> | 2 × V100 | 115 Go, `UD-Q4_K_XL` | **133** jetons/s sur une longue réponse avec réflexion, 100 sur une courte | 1 187 jetons/s à 4K, 1 448 à 16K | KLD 0,04900, même 1er choix 92,67 % |
| **Tinfield-1**<br><sub>le Flash-Next réentraîné</sub> | 2 × V100 | 115 Go, converti (voir plus bas) | **139** jetons/s sur une longue réponse avec réflexion, 103 sur une courte | 1 182 jetons/s à 4K, 1 447 à 16K | contre le BF16 du Flash-Next : KLD 0,04850, même 1er choix 92,62 % |
| **Hy4-flash**<br><sub>220B, dont 12B actifs</sub> | 2 × V100 | 159 Go, le paquet officiel | **80** jetons/s sur une longue réponse avec réflexion, 81 sur du code | 819 jetons/s à 16K | KLD 0,20753, même 1er choix 86,01 % |

Mesuré sur une seule machine : 2 × V100-SXM2 32 Go à leur limite de puissance d'origine, 300 W (sur des liens PCIe 3.0 x16
et x4, pair à pair coupé : voir plus bas), Intel Core i9-14900K, 96 Go de mémoire, Windows 10, CUDA 12.6, pilote NVIDIA
561.17, les paquets sur un SSD NVMe. Mesuré les 3 et 4 décembre 2026, avec la version de ce dépôt, un modèle après l'autre
pendant toute une nuit : les cartes sont alors à 80 à 84 °C, où leur pilote baisse leurs horloges (la limite d'une V100 est
83 °C), et consomment environ 200 W sur leurs 300. Sur des cartes plus fraîches, chaque vitesse est un peu plus haute ; la
v0.10 mesurée la même nuit, en alternance, est sur la [page des bancs](docs/benchmarks.md#against-v010). Les vitesses
mesurées par le serveur sont la médiane de trois passages ; celles de `basalt-bench` sont sa moyenne de trois passages. La
justesse est la porte de Basalt (`basalt-bench --kld 100` : 100 morceaux par le chemin de décodage, contre la référence BF16
; pour Qwen3.6-35B-A3B et Gemma 4, `--quality` sur la suite de 417 conversations de l'amont). Tinfield-1 n'a pas de
référence BF16 à lui : contre celle du Flash-Next, son chiffre mesure son écart au Flash-Next en BF16, réentraînement
compris.

## Benchmarks

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench/a3b-writing-dark.svg"><img src="docs/assets/bench/a3b-writing-light.svg" alt="Qwen3.6-35B-A3B sur une V100 : la vitesse d'écriture sur huit consignes, Lapilli contre llama.cpp à 250 W et contre les chiffres publiés par NInfer à 200 W" width="860"></picture></p>
<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench/gemma4-dark.svg"><img src="docs/assets/bench/gemma4-light.svg" alt="Gemma 4 26B A4B sur une V100 : écriture et lecture, Lapilli v0.11 contre v0.10" width="860"></picture></p>

Les barres pleines ont été mesurées ici, sur la même carte, avec le même client et les mêmes consignes ; les barres
hachurées sont les chiffres publiés par un autre projet. **[Tous les graphiques, leurs tableaux, leurs données et leurs
conditions](docs/benchmarks.md)** (en anglais), y compris les consignes où un autre moteur est devant · **[How Lapilli runs
on a V100](docs/v100.md)** (en anglais) : ce qui remplace ce qu'a Blackwell, ce que chaque partie a apporté et ce qui n'a
pas aidé.

## Images et vidéo

L'onglet **Images** de la page dessine une image d'après une description, retouche vos propres images, et fait des vidéos
jusqu'à cinq secondes, avec leur son pour LTX-2.3. Il fait tourner le `sd-server` de stable-diffusion.cpp sur une carte, comme
un second moteur : les cartes ne portent qu'un moteur à la fois, donc une image décharge le modèle de discussion et démarre
`sd-server`, et le message de discussion suivant l'arrête et recharge le modèle de discussion. Pendant le dessin, la page
montre un aperçu grossier et le temps restant. Une vidéo revient en MP4, faite par `ffmpeg`, prête à jouer dans la page.

| Dans la page | Ce qu'il fait | Sur une V100 | Licence du modèle |
|---|---|---|---|
| **Qwen Image 2.1 Turbo** | des images en 8 étapes, et des retouches d'après des images de référence | 11,4 s en 1024 × 1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image 2.1** | plus lent et plus fin, avec le guidage et une description négative | 101 s en 1024 × 1024 | [Qwen Research License](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) |
| **Qwen Image Edit 2511 Lightning** | retouche vos images en 8 étapes | 55 s en 1024 × 1024 | Apache 2.0 |
| **Qwen Image Edit 2511** | retouche vos images en gardant les visages, les objets et le texte tels quels | 229 s en 1024 × 1024 | Apache 2.0 |
| **Wan 2.2 Video** | une vidéo d'après une description, ou d'après une image de départ | 276 s pour 5 s en 832 × 480 | Apache 2.0 |
| **LTX-2.3 Video** | une vidéo **avec son son**, d'après une description ou une image de départ | 59 s pour 5 s en 768 × 512 | [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) |

Temps du clic au fichier fini dans la page, le modèle déjà chargé (le second travail d'affilée). Le premier travail après
un message de discussion, ou après un changement de modèle, démarre `sd-server` et lit d'abord les fichiers du modèle :
12 s de plus pour la Turbo, ses fichiers sur un SSD NVMe.

**L'onglet installe ses modèles lui-même.** L'archive Windows contient `sd-server`, compilé pour sm_70, et aucun modèle
d'image : choisissez un modèle dans l'onglet, acceptez ses licences, cliquez sur **Install**. Le serveur télécharge ses
fichiers depuis Hugging Face, aux révisions mesurées ici, vérifie chacun par son SHA-256 et le met en place ; un
téléchargement coupé reprend là où il s'est arrêté. Chaque modèle a sa propre licence, comme les encodeurs de texte que
certains utilisent : lisez-les avant d'utiliser ce qu'ils produisent. Tailles, licences, l'installation à la main (Linux, vos
propres fichiers) et les options du serveur : [docs/images.md](docs/images.md) (en anglais).

## Modèles recommandés

Les paquets avec lesquels tous les chiffres ci-dessus ont été mesurés, et où les télécharger. Chaque paquet a sa propre
licence, sur sa page Hugging Face.

La longueur du contexte et la lecture des images se règlent dans la page (About, **Engine settings**) et se gardent pour
chaque fichier de modèle : sans choix, 65 536 jetons, et les images allumées quand le paquet porte un encodeur d'images. Les
commandes ci-dessous les laissent à la page ; `--max-context N` ou `--vision` sur la ligne de commande passent devant elle.
Plusieurs paquets peuvent partager un serveur : on les liste dans un fichier de configuration et on passe de l'un à l'autre
dans la page (About, **Models**), comme dans [docs/configuration/models.md](docs/configuration/models.md#on-two-v100s).

### Qwen3.6-35B-A3B, sur une seule V100

Un mélange d'experts de 35 milliards de paramètres, dont 3 milliards actifs : 40 couches (30 Gated DeltaNet, 10 d'attention
à porte), 256 experts dont 8 choisis pour chaque jeton et un expert partagé à côté, réflexion et outils, entrée d'images, un
contexte jusqu'à 262 144 jetons, et le brouillon MTP du modèle lui-même dans le paquet.

- **Paquet** : `Qwen3.6-35B-A3B-NVFP4.basalt`, 22,6 Go : le paquet officiel de Basalt
- **Téléchargement** : [jesdga/Qwen3.6-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) (révision
  `6db0622a`) · [lien
  direct](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt/resolve/6db0622af0e2027f6537c9e5d48ee537d429d63c/Qwen3.6-35B-A3B-NVFP4.basalt)
- **Il faut** : une V100 de 32 Go

```bat
hf download jesdga/Qwen3.6-35B-A3B-Basalt Qwen3.6-35B-A3B-NVFP4.basalt --revision 6db0622af0e2027f6537c9e5d48ee537d429d63c --local-dir models
bin\basalt.exe serve models\Qwen3.6-35B-A3B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Conversations reprises** : un tour repris de son cache lit la réponse d'avant et son nouveau message. Le gabarit du modèle
lui-même laisse la réflexion des réponses passées hors de l'historique : ces jetons-là ne sont jamais gardés.

### Qwen3.8-27B, sur une seule V100

Un modèle dense de 27 milliards de paramètres : 64 couches (48 Gated DeltaNet, 16 d'attention à porte), réflexion et outils,
un contexte jusqu'à 262 144 jetons, et deux brouillons dans le paquet, qui écrivent plusieurs jetons à la fois : le
brouillon par blocs DFlash 2 et la couche MTP du modèle lui-même. Le moteur prend celui qui garde le plus de jetons sur le
texte en cours.

- **Paquet** : `Qwen3.8-27B-QUASAR-NVFP4.basalt`, 21,1 Go : le paquet officiel de Basalt (poids NVFP4, depuis le checkpoint
  de QUASAR)
- **Téléchargement** : [jesdga/Qwen3.8-27B-Basalt](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) · [lien
  direct](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/resolve/main/Qwen3.8-27B-QUASAR-NVFP4.basalt)
- **Il faut** : une V100 de 32 Go

```bat
hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-27B-QUASAR-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Conversations reprises** : un tour repris de son cache ne lit que ses nouveaux jetons (1,6 s pour un tour après 9 038
jetons, 2,7 s en v0.8) ; sa réponse peut différer dans les derniers bits de la même conversation lue depuis le début. Avec
`--exact-resume`, le serveur garde le point de reprise de chaque tour là où une lecture depuis le début coupe un morceau (tous
les 4 096 jetons, sur une carte) : la même réponse, au bit près (mesuré), pour jusqu'à 4 095 jetons relus (1,2 s de plus dans
le cas mesuré).

### Inkling 2 Mini, sur une seule V100

Le mélange d'experts de Thinking Machines Lab : 26,2 milliards de paramètres, dont 3,4 milliards actifs (128 experts, 8
choisis pour chaque jeton), ses 12 couches du milieu jouées trois fois pour chaque jeton, la lecture d'images, un contexte
jusqu'à 1 048 576 jetons, et un brouillon DSpark dans le paquet. Le brouillon de Basalt pour ce modèle est écrit pour
Blackwell ; Lapilli lui donne un chemin V100, allumé par défaut, avec le même texte que sans lui.

- **Paquet** : `Inkling-2-Mini-NVFP4-DQ8.basalt`, 19,7 Go, le paquet officiel à la révision `3d27b47c` : les experts routés de
  ses quatre dernières couches, en MXFP8 dans la version publiée, y gardent les mêmes valeurs en Q8_0, qu'une V100 fait tourner
  sur son chemin dp4a. Le paquet plus récent `MX8` les garde en MXFP8 ; il n'est pas essayé sur V100.
- **Téléchargement** :
  [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/tree/3d27b47c40f290ecfbf3ae70265bddb65c2635c1)
  · [lien
  direct](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/resolve/3d27b47c40f290ecfbf3ae70265bddb65c2635c1/Inkling-2-Mini-NVFP4-DQ8.basalt)
- **Il faut** : une V100 de 32 Go

```bat
hf download jesdga/Inkling-2-Mini-Basalt Inkling-2-Mini-NVFP4-DQ8.basalt --revision 3d27b47c40f290ecfbf3ae70265bddb65c2635c1 --local-dir models
bin\basalt.exe serve models\Inkling-2-Mini-NVFP4-DQ8.basalt --gpu 0 --kv fp16 --vram-reserve-mib 700 --port 8080
```

**Le brouillon DFlash 2** : le [brouillon par blocs d'incoai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) pour
Inkling, ajouté au paquet ci-dessus en quelques secondes, dans la page (About, **Models**, *Inkling 2 Mini, DFlash 2*) ou à
la main ([comment](docs/configuration/models.md#downloading-models-from-the-page)). Le même texte, plus vite en prose et en
conversation : 149 / 259 / 139 jetons/s (conversation / structurée / texte) contre 137 / 264 / 119 avec DSpark.

**Conversations reprises** : un tour repris de son cache ne lit que ses nouveaux jetons ; sa réponse peut continuer autrement
que la même conversation lue depuis le début (dès le 31e jeton dans le cas mesuré). Avec `--exact-resume` (sur une carte),
Inkling lit un message en morceaux fixes de 4 096 jetons comptés depuis son début et le serveur garde le point de reprise de
chaque tour sur eux : la même réponse, au bit près (mesuré), pour environ 0,5 s de plus par tour, et un message de 10 000
jetons lu 1,2 % moins vite.

### DaisyRose-27B, le 27B réentraîné, sur une seule V100

[DaisyRose-27B](https://huggingface.co/RadixArk/DaisyRose-27B), de RadixArk, est le Qwen3.8-27B réentraîné par renforcement
(Apache 2.0), meilleur que sa base sur les tâches d'agent selon ses auteurs. Il a l'architecture et le tokenizer du 27B : le
convertisseur de Basalt fabrique donc son paquet depuis le checkpoint NVFP4 de RadixArk, avec le brouillon DFlash 2 du 27B, en
deux minutes environ. Une V100 n'a pas de FP8 : ses poids d'attention et de Gated DeltaNet en FP8 deviennent du Q8_0 au
chargement ; il prend donc 2,8 Gio de plus sur la carte que le 27B et lit 17 % d'octets de plus pour chaque jeton.

- **Checkpoint** : [RadixArk/DaisyRose-27B-NVFP4](https://huggingface.co/RadixArk/DaisyRose-27B-NVFP4) (révision `d7a48599`,
  6 fichiers)
- **Brouillon** : [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (révision `50307d4c`)
- **Il faut** : une V100 de 32 Go

```bat
hf download RadixArk/DaisyRose-27B-NVFP4 --revision d7a485994f1cc0c756efb9f157a9842b2df703fc --local-dir checkpoints\daisyrose-nvfp4
hf download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 --local-dir checkpoints\dflash2
.venv\Scripts\python tools\convert\convert.py --checkpoint checkpoints\daisyrose-nvfp4 --drafter checkpoints\dflash2 --name "DaisyRose-27B NVFP4" --out models\DaisyRose-27B-NVFP4.basalt
bin\basalt.exe serve models\DaisyRose-27B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

Le paquet fini fait 23 749 973 433 octets. Basalt ne publie pas de référence BF16 pour lui : celle qui a servi à mesurer sa
justesse a été faite comme celles de Basalt, depuis le GGUF BF16
([bartowski](https://huggingface.co/bartowski/RadixArk_DaisyRose-27B-GGUF)), par `llama-perplexity` de llama.cpp.

**Conversations reprises** : comme pour le 27B : 1,6 s pour un tour repris de son cache (2,8 s en v0.8) ; la même réponse, au
bit près, avec `--exact-resume` (mesuré ; 1,2 s de plus dans le cas mesuré).

### Gemma 4 26B A4B, sur une seule V100

Le mélange d'experts de Google : 26 milliards de paramètres, dont 4 milliards actifs, 30 couches (25 lisent une fenêtre
glissante de 1 024 jetons), entrée d'images, jusqu'à 262 144 jetons de contexte, et un brouillon dans le paquet. Une V100
n'a pas le FP8 : au chargement, ses matrices FP8 deviennent des blocs Q8_0. Depuis la v0.11, son attention, les experts de
ses messages et ses matrices 8 bits passent par des noyaux propres à la V100 au lieu de produits BF16 émulés, et son
brouillon choisit dans un index de tout le vocabulaire qui connaît les jetons de la conversation.

- **Paquet** : `Gemma-4-26B-A4B-it-NVFP4-F8.basalt`, 18,4 Go, le paquet officiel à la révision `aec7c37c`.
- **Téléchargement** :
  [jesdga/Gemma-4-Basalt](https://huggingface.co/jesdga/Gemma-4-Basalt/tree/aec7c37c4ed2c0066d56d8597aa064f0114c81e6) ·
  [lien
  direct](https://huggingface.co/jesdga/Gemma-4-Basalt/resolve/aec7c37c4ed2c0066d56d8597aa064f0114c81e6/Gemma-4-26B-A4B-it-NVFP4-F8.basalt)
- **Il faut** : une V100 de 32 Go

```bat
hf download jesdga/Gemma-4-Basalt Gemma-4-26B-A4B-it-NVFP4-F8.basalt --revision aec7c37c4ed2c0066d56d8597aa064f0114c81e6 --local-dir models
bin\basalt.exe serve models\Gemma-4-26B-A4B-it-NVFP4-F8.basalt --gpu 0 --port 8080
```

**Conversations reprises** : sur une V100, un message lu coupé à un autre endroit donne à certaines de ses lignes d'autres
bits. Par défaut, un tour repris de son cache ne lit que ses nouveaux jetons (1,9 s pour un tour après 9 290 jetons, 3,2 s en
v0.8), et sa réponse peut continuer autrement que la même conversation lue depuis le début (dès le 44e jeton dans le cas
mesuré). Avec `--exact-resume`, le serveur garde le point de reprise de chaque tour là où une lecture depuis le début coupe un
morceau (tous les 2 048 jetons) : le tour suivant lit à partir de là, dans les mêmes morceaux, et donne la même réponse, au
bit près (mesuré), pour jusqu'à 2 047 jetons relus (1,3 s de plus dans le cas mesuré).

### DeepSeek-V4.1-Flash Coder, sur deux V100

DeepSeek-V4.1-Flash est un mélange d'experts : 40 couches de 384 experts, 6 choisis pour chaque jeton plus un expert partagé.
Le Coder GSQ-RCO d'ISTA-DASLab est une version pour le code qui garde 192 des 384 experts de chaque couche, en IQ2_XXS ; le
brouillon DSpark d'Unsloth écrit plusieurs jetons à la fois. Il n'existe pas de paquet Basalt tout fait : on le fabrique à
partir des fichiers GGUF (environ 184 Go à télécharger, 192 Go une fois fabriqué).

- **Modèle** :
  [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)
  (révision `54229d38`) : les cinq morceaux de `IQ2_XXS/` (72,1 Go), la table Engram
  `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (110,6 Go) et `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` (1,0 Go)
- **Brouillon** : [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)
  (révision `dfcee0ec`) : `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (8,0 Go)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire dont 20 Go gardés libres (son étage en mémoire est verrouillé), un SSD
  NVMe rapide

1. Mettre les cinq morceaux `IQ2_XXS`, le fichier `mmproj` et la table Engram dans un même dossier, la table Engram renommée
   en sixième morceau : `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00006-of-00006.gguf`.
2. Convertir, puis ajouter le brouillon (le convertisseur lit les GGUF projetés en mémoire : une dizaine de minutes depuis un
   SSD NVMe), puis lancer le serveur :

```bat
.venv\Scripts\python tools\convert\convert.py --gguf <dossier>\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf --mmproj <dossier>\mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf --out models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt
.venv\Scripts\python tools\convert\convert.py --dspark dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --into models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt --undo-dir models\dspark-undo
bin\basalt.exe serve models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 700 --ram-reserve-mib 20480 --port 8080
```

Le paquet fini fait 192 059 655 012 octets, en 14 sections. Son classement des experts pour 192 experts, tiré de celui du
modèle de base par `tools/profiles/derive_pruned_profile.py`, est dans `data/profiles/`. Une V100 n'a pas de FP8 : le contexte
est en fp16.

### Qwen3.8-Flash-Next, sur deux V100

Un mélange d'experts : 48 couches (36 Gated DeltaNet, 12 d'attention QSA) de 512 experts, 10 choisis pour chaque jeton, un
brouillon MTP dans le paquet, et la lecture d'images. Les experts qui ne tiennent pas dans les cartes sont lus depuis la
mémoire, et sa table de jetons par couche est lue dans le paquet à chaque jeton : gardez le paquet sur un SSD NVMe.

- **Paquet** : `Qwen3.8-FN-UD-Q4_K_XL.basalt`, 115 Go (K-quants : les paquets NVFP4 de ce modèle demandent du matériel FP4)
- **Téléchargement** : [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) · [lien
  direct](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/resolve/main/Qwen3.8-FN-UD-Q4_K_XL.basalt)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire, un SSD NVMe rapide
- **Plus petit** : `Qwen3.8-FN-UD-IQ3_XXS.basalt` (87,6 Go, même page), lancé par un utilisateur sur une seule V100 de 16 Go
  : voir [son rapport](docs/community/v100-16gb-linux.md)

```bat
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-Q4_K_XL.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-FN-UD-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

### Tinfield-1, le Flash-Next réentraîné, sur deux V100

[Tinfield-1](https://huggingface.co/badtheorylabs/Tinfield-1), de badtheorylabs, est le Flash-Next réentraîné pour le travail
au terminal et les longues tâches de programmation (Qwen Community License 1.0). Seuls ses poids d'attention, de Gated
DeltaNet et d'hyper-connexions ont changé : ses experts, ses routeurs, sa tête, ses plongements, son encodeur d'images et sa
couche MTP sont ceux du Flash-Next. Son paquet est donc son propre GGUF, avec le brouillon et les sections d'images du paquet
du Flash-Next, et il tourne à la vitesse du Flash-Next.

- **Modèle** : [badtheorylabs/Tinfield-1-Q4_K_XL-GGUF](https://huggingface.co/badtheorylabs/Tinfield-1-Q4_K_XL-GGUF)
  (révision `ea53c4c6`, six morceaux, 111 Go)
- **Paquet de base** : le paquet du Flash-Next ci-dessus (son brouillon et ses sections d'images sont recopiés dans le
  nouveau paquet)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire, un SSD NVMe rapide

```bat
hf download badtheorylabs/Tinfield-1-Q4_K_XL-GGUF --revision ea53c4c66cff9efdd08c96423838d9a221cca53e --local-dir checkpoints\tinfield
.venv\Scripts\python tools\convert\convert.py --gguf checkpoints\tinfield\tinfield-1-Q4_K_XL-00001-of-00006.gguf --sections-from models\Qwen3.8-FN-UD-Q4_K_XL.basalt --compat-bf16 --name "Tinfield-1 Q4_K_XL" --out models\Tinfield-1-Q4_K_XL.basalt
bin\basalt.exe serve models\Tinfield-1-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

`--compat-bf16` met en BF16, la forme que lit le moteur, les petites matrices que ce GGUF range en Q8_0. Le paquet fini fait
115 250 943 691 octets ; `convert.py --verify` le relit contre le GGUF : chaque tenseur est le même, octet pour octet, sauf
les 483 passés en BF16. `--dry-run` ne marche pas avec `--sections-from` : lancez la conversion elle-même.

### Hy4-flash, sur deux V100

Le mélange d'experts de Tencent : 220 milliards de paramètres, dont 12 milliards actifs, une table Engram lue dans le paquet au
fil de l'écriture, la lecture d'images, et un contexte jusqu'à 1 048 576 jetons (Tencent Hy License 1.0).

- **Paquet** : `Hy4-flash-NVFP4.basalt`, 159 Go : le paquet officiel de Basalt
- **Téléchargement** : [jesdga/Hy4-flash-Basalt](https://huggingface.co/jesdga/Hy4-flash-Basalt) · [lien
  direct](https://huggingface.co/jesdga/Hy4-flash-Basalt/resolve/main/Hy4-flash-NVFP4.basalt)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire, un SSD NVMe rapide. Chaque expert doit tenir sur une carte ou en
  mémoire : avec 96 Go, gardez la réserve à 10 Go comme ci-dessous.

```bat
hf download jesdga/Hy4-flash-Basalt Hy4-flash-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Hy4-flash-NVFP4.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 700 --ram-reserve-mib 10240 --port 8080
```

Choisissez le contexte dont vous avez besoin : sans la gestion de mémoire virtuelle de CUDA (les V100 de la machine d'essai,
sous Windows, ne l'ont pas), le moteur réserve tout le contexte au départ. Là, 262 144 jetons prennent 3,6 Gio de la première
carte ; 1 048 576 en prennent 14,3, ce qui laisse moins d'experts sur la carte et ralentit l'écriture d'un tiers environ.

## Le détail des mesures

Les chiffres ci-dessous sont ceux de la v0.11, mesurés les 3 et 4 décembre 2026 (les conditions sont sous [Les
modèles](#les-modèles)) ; « v0.10 » est la v0.10 mesurée la même nuit, en alternance. D'autres consignes, d'autres
longueurs, d'autres limites de puissance et d'autres moteurs : [Benchmarks](docs/benchmarks.md) (en anglais).

<details>
<summary><b>Qwen3.6-35B-A3B sur une seule V100</b></summary>

Tout le modèle est sur une carte (19,3 Gio), ses experts NVFP4 et ses matrices Q8 décodés à mesure qu'ils sont lus ; les
experts d'une fenêtre sont lus une fois pour toutes les lignes qui s'en servent, ceux d'un message passent sur les cœurs
tensoriels de Volta. Son brouillon est la couche MTP du modèle : chaque jeton proposé est un pas d'une chaîne, qui continue
tant qu'un de plus vaut son coût, et choisit son jeton dans un index de toute la tête.

| | Lapilli, 1 × V100 | Chiffres de Basalt sur une RTX 5090 |
|---|---|---|
| KLD moyenne (la suite de 417 conversations de l'amont) | 0,01220 | 0,0119 |
| Même 1er choix | 96,77 % | 96,82 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| Avec son brouillon MTP (par défaut) | 278 | 496 | 261 |
| Sans brouillon (`--spec 0`) | 143 | 140 | 143 |

| Lecture du message, jetons/s | 4K | 16K | 32K | 64K |
|---|---|---|---|---|
| À 300 W | 6 057 | 5 373 | 4 570 | 3 479 |
| À 200 W | 5 932 | 5 301 | 4 516 | 3 455 |

Il écrit aussi vite à 200 W qu'à 300 : ce qu'il attend, c'est la mémoire.

</details>

<details>
<summary><b>Qwen3.8-27B sur une seule V100</b></summary>

Une V100 n'a de cœurs tensoriels ni FP4 ni FP8. Au chargement, les plans NVFP4 du paquet deviennent sur place les blocs
NVFP4 de ggml et la tête FP8 devient du Q8_0 ; les produits passent par le chemin dp4a et, pour les longs messages, par les
cœurs tensoriels de Volta. Les produits d'un message décodent les poids NVFP4 en FP16 par tranches (exactement) et passent
en produits FP16 sur les cœurs tensoriels, avec un seul algorithme fixe, pour que le résultat d'une ligne ne dépende pas de
la taille du morceau ; cette voie est prise là où elle prend moins de temps que la voie entière (`BASALT_DENSE_HGEMM=0`
l'éteint). Les fenêtres de cinq lignes et plus passent aussi par les cœurs tensoriels, avec les bits du chemin dp4a. Sur le
chemin dp4a, les activations restent en 8 bits, là où Blackwell les arrondit à 4.

| | Lapilli, 1 × V100 | Chiffres de Basalt sur une RTX 5090 (contexte int8) |
|---|---|---|
| Perplexité (BF16 : 6,7411) | 6,8298 | 6,826 |
| KLD moyenne | 0,02280 | 0,0259 |
| Même 1er choix | 93,32 % | 92,89 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.11, ses deux brouillons (par défaut) | 86 | 235 | 75 |
| v0.10, la même nuit (DFlash 2) | 88 | 186 | 66 |
| Sans brouillon (`--spec 0`) | 39 | 38 | 39 |

Une consigne seule dit peu (le texte de la v0.11 se sépare de celui de la v0.10 à une quasi-égalité, et garde plus ou moins
de brouillons) : sur trente-deux consignes, 93,2 jetons/s contre 80,2, 16,4 % ± 1,9 plus vite ([par
langue](docs/benchmarks.md#against-v010)).

| Lecture du message, jetons/s | 16K | 32K | 64K |
|---|---|---|---|
| v0.11 | 1 201 | 1 078 | 897 |
| v0.10, la même nuit | 996 | 896 | 740 |

Écriture après un long message, sans brouillon, à 200 W : 37,6 jetons/s après 4K, 33,8 après 43K, 25,0 après 172K
(`basalt-bench --depth-decode`).

</details>

<details>
<summary><b>Inkling 2 Mini sur une seule V100</b></summary>

| | Lapilli, 1 × V100 | Chiffres de Basalt sur une RTX 5090 |
|---|---|---|
| Perplexité (BF16 : 7,0633) | 7,0727 | 7,0695 |
| KLD moyenne | 0,00290 | 0,00305 |
| Même 1er choix | 97,82 % | 97,76 % |

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.11, le brouillon DSpark du paquet (par défaut) | 137 | 264 | 119 |
| v0.11, le brouillon DFlash 2 | 149 | 259 | 139 |
| v0.10, la même nuit (DSpark) | 120 | 215 | 105 |
| Sans brouillon (`--spec 0`) | 106 | 102 | 106 |

Lecture du message : 2 892 jetons/s à 16K jetons, 2 567 à 32K (v0.10, le même matin : 1 566 et 1 459) : son attention, ses
experts et ses projections 8 bits sur les cœurs tensoriels de Volta, ses contrôleurs de boucle en FP32. Sur V100, la lecture
à l'avance des experts dans le cache L2, faite pour le grand L2 de Blackwell, est coupée.

</details>

<details>
<summary><b>DaisyRose-27B sur une seule V100</b></summary>

| | DaisyRose-27B | Qwen3.8-27B, mêmes passages |
|---|---|---|
| Perplexité (son propre BF16 : 6,7646) | 6,8337 | 6,8298 |
| KLD moyenne | 0,02475 | 0,02280 |
| Même 1er choix | 92,31 % | 93,32 % |
| Écriture avec le brouillon, conversation / structurée / texte | 87 / 205 / 59 | 86 / 235 / 75 |
| De même, la v0.10, la même nuit | 86 / 175 / 61 | 88 / 186 / 66 |
| Lecture du message à 16K / 32K | 1 207 / 1 086 | 1 201 / 1 078 |
| De même, la v0.10, la même nuit | 834 / 756 | 996 / 896 |

</details>

<details>
<summary><b>Gemma 4 26B A4B sur une seule V100</b></summary>

Au chargement, les matrices FP8 du paquet deviennent des blocs Q8_0 (229 matrices, 2,79 Gio). Les produits d'une fenêtre les
lisent avec `dp4a`, ses experts NVFP4 lisent chaque matrice une fois pour toutes les lignes qui s'en servent ; l'attention,
les experts et les produits 8 bits d'un message passent sur les cœurs tensoriels de Volta. Mesuré sur une seule carte, avec
son cache fp16 (par défaut).

| Écriture (`basalt-bench -t conv,struct,prose`, graine 7) | conversation | structurée | texte |
|---|---|---|---|
| v0.11, avec son brouillon (par défaut) | 221 | 350 | 173 |
| v0.10, la même nuit | 107 | 109 | 96 |
| v0.11, sans brouillon (`--spec 0`) | 115 | 110 | 115 |

| Lecture du message, jetons/s | 1K | 4K | 16K | 32K |
|---|---|---|---|---|
| v0.11 | 4 486 | 4 433 | 3 855 | 3 170 |
| v0.10, la même nuit | | | 700 | 551 |

Contre son BF16 sur la suite de conversations de l'amont (417 conversations, `--quality`) : KLD 0,03057 ± 0,0015, même 1er
choix 96,17 % (les noyaux de la v0.10 : 0,03042, 96,19 % ; Basalt sur une RTX 5090 : 0,0293, 96,25 %). Ses produits de
fenêtre sont vérifiés sur une V100 contre la double précision (`q8_blocks_window_test`), chaque ligne d'une fenêtre de 16
donnant les mêmes bits que seule.

</details>

<details>
<summary><b>DeepSeek-V4.1-Flash Coder sur deux V100</b></summary>

Écriture gloutonne, par le serveur (la médiane de trois passages après une chauffe) : 97 jetons/s sur du code (une classe
Python complète, 512 jetons), 63 sur du texte (256 jetons), avec le brouillon DSpark (v0.10, la même nuit : 97 et 65 ; ses
experts se déplacent avec la conversation, et sa vitesse avec eux, de 4 % d'un passage à l'autre). Sur trente-deux consignes
: 71,1 jetons/s, la v0.10 69,0.

Il n'existe pas de référence BF16 pour ce paquet. Contre celle du DeepSeek-V4.1-Flash complet (384 experts,
`dsv41-bf16-base.kld` de Basalt, perplexité de base 2,7314), il obtient une perplexité de 5,4245, une KLD de 0,85501
et le même 1er choix dans 70,32 % des cas sur les 100 morceaux de wikitext-2 (la v0.6 : 5,4196, 0,85367 et
70,27 %). Ces chiffres mesurent ce que coûtent ensemble la moitié des experts retirés et l'IQ2_XXS sur un texte en prose,
pas l'erreur propre du paquet : il est fait pour le code.

Ce modèle garde une disposition plus rapide de ses produits Q5_K, propre à la V100, allumée par défaut pour lui seul : avec
elle, les bits d'une ligne dépendent de la largeur de sa fenêtre, mais son texte dépend déjà de l'endroit où vivent ses
experts (sur une carte ou en mémoire), d'un passage à l'autre. `BASALT_MULTI_V70=0` l'éteint.

</details>

<details>
<summary><b>Qwen3.8-Flash-Next et Tinfield-1 sur deux V100</b></summary>

| | Flash-Next | Tinfield-1 | Chiffres publiés par Basalt pour le paquet du Flash-Next (RTX 5090) |
|---|---|---|---|
| Perplexité (BF16 du Flash-Next : 3,2733) | 3,3245 | 3,2172 | 3,321 |
| KLD moyenne, contre le BF16 du Flash-Next | 0,04900 | 0,04850 | 0,0496 |
| Même 1er choix | 92,67 % | 92,62 % | 92,63 % |

| | Flash-Next, v0.11 | v0.10, la même nuit | Tinfield-1, v0.11 | v0.10, la même nuit |
|---|---|---|---|---|
| Écriture, réponse courte (256 jetons, température 0) | 100 jetons/s | 92 | 103 jetons/s | 91 |
| Écriture, longue réponse avec réflexion (1 500 jetons) | 133 jetons/s | 129 | 139 jetons/s | 128 |
| Lecture du message, ~4 200 / ~16 000 jetons | 1 187 / 1 448 | 1 176 / 1 447 | 1 182 / 1 447 | 1 174 / 1 448 |

</details>

<details>
<summary><b>Hy4-flash sur deux V100</b></summary>

| | Lapilli, 2 × V100 | Chiffres de Basalt (RTX 5090 et RTX 5060 Ti) |
|---|---|---|
| KLD moyenne | 0,20753 | 0,201 |
| Même 1er choix | 86,01 % | 86,09 % |

Le NVFP4 coûte plus à ce modèle qu'aux autres, sur Blackwell comme ici. Écriture : 80 jetons/s sur une longue réponse avec
réflexion (1 500 jetons), 81 sur du code (une classe Python complète, 512 jetons) ; lecture du message 628 jetons/s à 4K,
819 à 16K (v0.10, la même nuit : 79 et 82 ; le même matin : 629 et 819). Avec le budget plus récent de l'amont, sa carte
principale garde 143 copies d'experts par couche, contre 139 en v0.7. Son attention de lecture (MLA) passe sur les cœurs
tensoriels de Volta (WMMA) ; les lignes d'experts de la seconde carte sont additionnées pour chaque jeton, en FP16, avant de
passer le bus.

</details>

Sur une V100, 152 des 193 essais de parité GPU passent et 32 sont sautés : ils essaient des chemins que la V100 ne prend
pas, et le disent (des noyaux de Blackwell et de Hopper : FP8, FP4, TMA, cœurs tenseurs à échelles par blocs ; des groupes
de blocs ; les cœurs tenseurs int8 ; une lecture fusionnée que la V100 ne fait pas ; les caches qu'elle refuse), ou veulent
un paquet de modèle ou une 2e carte que la séance ne leur donnait pas, ou la mémoire virtuelle du pilote. 9 échouent (11 en
v0.10) : cinq empreintes relevées sur Blackwell, dont les bits s'additionnent dans un autre ordre sur Volta (leurs contrôles
numériques passent) ; trois tolérances de l'amont, plus serrées que les chemins de la V100 (de 6 × 10⁻⁵ au plus) ; et une
différence sur une V100 : le partage du mélangeur GDN entre deux cartes, faux dans certains cas et jamais pris avec deux
cartes pareilles. Pour les modèles d'une carte et le Flash-Next, chaque ligne d'un produit donne les mêmes bits quelle que
soit la largeur de sa fenêtre : un brouillon change la vitesse, jamais la réponse.

**Conversations reprises.** Par défaut, une conversation reprise de son cache ne lit que ses nouveaux jetons, le plus
rapide : sa réponse peut différer dans les derniers bits de la même conversation lue depuis son début (un message coupé
autrement en morceaux arrondit autrement), et chaque façon redonne la même réponse quand on la rejoue. Mesuré au deuxième tour
d'une conversation de 8 000 à 9 300 jetons : elle diffère dès le 5e jeton pour le DeepSeek Coder, le 23e pour le Flash-Next,
le 25e pour Tinfield-1, le 31e pour Inkling 2 Mini, le 33e pour le 27B et le 44e pour Gemma 4 ; Hy4-flash et DaisyRose-27B
ont écrit les mêmes mots avec d'autres bits. Avec `--exact-resume`, Gemma 4, le 27B, DaisyRose-27B et Inkling 2 Mini (sur une
carte) coupent un message en morceaux de taille fixe comptés depuis son début, et le serveur garde le point de reprise de
chaque tour sur cette grille : une conversation reprise donne alors la même réponse, au bit près, que la même conversation lue
depuis le début (mesuré), avec un prix : chaque tour relit jusqu'à un morceau (mesuré après environ 9 000 jetons : 1,3 s pour
Gemma 4, 1,2 s pour le 27B et DaisyRose-27B, 0,5 s pour Inkling), et Inkling lit un message de 10 000 jetons 1,2 % moins vite.
L'option ne change rien pour le DeepSeek Coder, Hy4-flash, le Flash-Next et Tinfield-1, et le serveur le dit au démarrage :
ils gardent leurs experts les plus utilisés sur les cartes et calculent les autres sur le processeur ou la deuxième carte, et
ce placement suit la conversation ; le processeur n'arrondit pas comme les cartes. Figé, ce placement leur coûterait de 13 à
43 % de leur vitesse d'écriture selon le modèle et la tâche (mesuré : le Flash-Next -27 % sur une longue réponse, Tinfield-1
-28 %, le DeepSeek Coder et Hy4-flash -43 % sur une sortie structurée) : ils le gardent.

Depuis la v0.11, le point de reprise d'un tour se pose avant le début de la réponse quand le gabarit du modèle écrit ce
début autrement une fois la réponse finie (Qwen3.6-35B-A3B laisse la réflexion des réponses passées hors de l'historique,
Gemma 4 le canal de réflexion vide) : avant, ces deux-là relisaient toute la conversation à chaque tour
([mesuré](docs/benchmarks.md#long-conversations)). Dans la boucle d'un agent, les points de reprise de ses étapes quittent
le cache avant celui du tour de l'utilisateur.

## Nouveautés de la v0.11

- **Qwen3.6-35B-A3B sur une V100**, le neuvième modèle : 278 jetons/s en conversation, 496 en sortie structurée, 5 373 en
  lecture à 16K, avec la justesse de Blackwell (KLD 0,01220 contre 0,0119, même 1er choix 96,77 % contre 96,82 %). Sur la
  même carte à 250 W, il écrit 1,8 fois plus vite que llama.cpp avec sa tête MTP (moyenne géométrique de huit consignes) et
  lit un message de 16K 3,3 fois plus vite ; à 200 W, il est devant les chiffres publiés par NInfer pour une V100 sur chaque
  consigne et chaque longueur qu'ils donnent. Chaque chiffre, chaque condition : [Benchmarks](docs/benchmarks.md) (en
  anglais).
- **Gemma 4 26B A4B, deux à trois fois plus rapide** : 221 jetons/s en conversation (v0.10 : 107), 350 en sortie structurée
  (109), 173 en prose (96), et ses messages lus cinq fois plus vite (3 855 jetons/s à 16K, 700 en v0.10). Il tournait sur
  des noyaux qu'une V100 devait émuler ; il a les siens.
- **Le 27B écrit 16 % plus vite** sur trente-deux consignes ([Benchmarks](docs/benchmarks.md#against-v010)) : il a deux
  brouillons, son brouillon par blocs et la couche MTP du modèle, meilleure en prose et dans les langues que le premier
  connaît peu ; le moteur prend celui qui garde le plus de jetons sur le texte en cours.
- **Le tour suivant d'une conversation ne lit que ce qui est nouveau, sur tous les modèles** : Qwen3.6-35B-A3B et Gemma 4
  écrivent autrement, dans l'historique, le début d'une réponse finie ; le point de reprise du tour d'avant n'était donc
  plus le début du message suivant, et toute la conversation était relue à chaque tour. Le point de reprise se pose
  maintenant avant ces jetons : un tour court après 16 700 jetons prend 61 ms sur l'A3B au lieu de 2,9 s, après 133 000
  jetons, 97 ms au lieu de 57,5 s ; sur Gemma 4, après 16 700 jetons, 112 ms au lieu de 23,9 s en v0.10.
- **Inkling 2 Mini avec le brouillon DFlash 2** : celui d'incoai, ajouté au paquet officiel en quelques secondes (About,
  **Models**, *Inkling 2 Mini, DFlash 2*), 149 jetons/s en conversation, 259 en sortie structurée, 139 en prose. Plusieurs
  demandes à la fois (`--parallel 2`) marchent avec lui comme avec DSpark : les versions d'avant échouaient.
- **Les messages sont lus plus vite** : 1 201 jetons/s à 16K pour le 27B (996), 1 207 pour DaisyRose-27B (834), 2 892 pour
  Inkling 2 Mini (1 566), et un tour court sur un long contexte répond plus tôt : 70 jetons neufs après 133 000 sur le 27B,
  251 ms au lieu de 672 ms.
- **Le brouillon du Flash-Next peut proposer tous les jetons** : il choisissait dans une liste où manque un dixième des
  jetons d'un texte français ; il choisit maintenant dans un index de tout le vocabulaire (français +7,9 %, code +4,7 %).
- **Les réponses ne changent pas** : sur les huit consignes du banc, le texte avec brouillon est le texte sans brouillon,
  lettre pour lettre, pour les cinq modèles d'une carte (Inkling avec ses deux brouillons) ; la justesse contre le BF16 est
  celle de la v0.10, au bruit de chaque porte près ([les tableaux](docs/benchmarks.md#the-answers-dont-change)).
- **Comment ça marche**, ce que chaque partie a apporté et ce qui n'a pas aidé : [How Lapilli runs on a V100](docs/v100.md)
  (en anglais).
- **Lapilli 0.11.0** dans About et `/metrics`.

Les versions précédentes, [v0.9.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.9.0-v100.1),
[v0.8.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.8.0-v100.1),
[v0.7.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.7.0-v100.1),
[v0.6.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.6.0-v100.1),
[v0.5.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.5.0-v100.1) et
[v0.4.0-v100.1](https://github.com/chris83-dev/lapilli-v100/releases/tag/v0.4.0-v100.1), restent disponibles.

## Nouveautés de la v0.10

La v0.10 n'a pas eu de release à elle : ces changements arrivent avec la v0.11.

- **Basalt du 30 novembre** (`main` à `c4556f21`) : les 409 commits de l'amont depuis la base de la v0.9, dont des
  corrections pour les modèles partagés entre deux cartes (Hy4-flash et le Flash-Next : bornes, fuites, courses), le
  pré-découpage de Hy4-flash et la grammaire de ses appels d'outils ; dans le serveur, une réflexion qui atteint son budget se
  conclut, un appel d'outil écrit dans la réflexion y met fin, et des commandes de veille et de réveil ; et le brouillon par
  recopie pour le DeepSeek Coder, qui reprend des passages déjà présents dans la conversation (`--suffix-draft`).
- **Lapilli est pour les cartes V100 seulement** : la compilation vise la compute capability 7.0 et refuse toute autre en
  renvoyant vers Basalt, qui tourne sur Blackwell ; le serveur vérifie la carte avant de lancer le serveur d'images.
- **Les mêmes vitesses** : contre la v0.9 sur la même machine, en passages alternés (neuf de chaque côté quand c'était serré),
  le 27B, DaisyRose-27B, Gemma 4, Inkling 2 Mini, le Flash-Next, Tinfield-1 et le DeepSeek Coder écrivent et lisent aussi vite
  (à 1 % près, ou plus vite), et Hy4-flash écrit ses longues réponses 4 % plus vite. Deux nouveaux défauts de Basalt coûtent
  sur la V100 et restent éteints :
  - Basalt lit un long message par morceaux de 65 536 jetons au plus : pour le Flash-Next et Tinfield-1, le plus grand
    morceau garde environ 7 Go de mémoire verrouillée en plus, pour une lecture plus rapide de 1,4 % seulement au-delà de
    32 768 jetons. Lapilli garde 32 768 ; `--prefill auto:65536` demande le plus grand morceau.
  - Hy4-flash garde le brouillon de la v0.9 : sans le brouillon par recopie de Basalt, il écrit le code 2,9 % et les longues
    réponses 3,9 % plus vite ; `--suffix-draft 3` l'allume. Le DeepSeek Coder le garde : il ne le ralentit pas.
- **Les mêmes réponses** : la porte de justesse de Basalt (100 morceaux contre la référence BF16) redonne les chiffres de la
  v0.9 au dernier chiffre près pour le 27B, DaisyRose-27B, Gemma 4, Inkling 2 Mini, le Flash-Next et Tinfield-1 ; Hy4-flash
  une KLD moyenne de 0,20753 au lieu de 0,21130 (même 1er choix 86,01 % au lieu de 86,40 %) ; le DeepSeek Coder reste dans
  son écart d'un passage à l'autre.
- **Les caches que la V100 n'a pas reçus sont refusés** au démarrage : le nouveau `--kv k8v5` de Basalt (le 27B et
  DaisyRose-27B, le Flash-Next et Tinfield-1) et le nouveau `--kv nvfp4` du Flash-Next. Ni la page ni le serveur ne les
  proposent.

## Nouveautés de la v0.9

- **Vos conversations et vos images sur tous vos appareils.** About, **Page settings**, **Keep conversations and images on
  the server** : éteint par défaut (chaque navigateur garde les siennes, comme avant) ; allumé, le serveur garde les
  conversations de la page et la galerie de l'onglet Images, et le PC, le téléphone, tout appareil qui ouvre la page voit les
  mêmes en une seconde : il peut continuer n'importe quelle conversation, ouvrir, enregistrer ou supprimer n'importe quelle
  image ou vidéo (le serveur garde chacune de celles faites depuis la page dès la fin de son travail, avec une vignette qu'il
  fait). Celles de chaque navigateur rejoignent le serveur quand on l'allume ; éteint, chaque navigateur retrouve les siennes
  et le serveur garde ses fichiers
  ([docs/running.md](docs/running.md#the-pages-conversations-and-images-in-each-browser-or-kept-by-the-server)).
- **Une conversation reprise redevient rapide par défaut** : un tour repris de son cache ne lit que ses nouveaux jetons, 1,2 à
  1,4 s plus vite qu'en v0.8 après environ 9 000 jetons (Gemma 4 1,9 s au lieu de 3,2, le 27B 1,6 s au lieu de 2,7,
  DaisyRose-27B 1,6 s au lieu de 2,8) ; sa réponse peut alors différer dans les derniers bits de la même conversation lue depuis
  le début. La reprise au bit près de la v0.8 devient une option, `--exact-resume`, maintenant aussi pour Inkling 2 Mini (voir
  [Le détail des mesures](#le-détail-des-mesures)).
- **Retirer un modèle depuis la page** : About, **Models**, **Remove** efface un paquet du dossier des modèles après avoir
  demandé, une fois que le serveur l'a lâché
  ([docs/configuration/models.md](docs/configuration/models.md#downloading-models-from-the-page)).
- **Les mêmes vitesses** : contre la v0.8 le même jour, en passages alternés, Gemma 4, le 27B, DaisyRose-27B, Hy4-flash et le
  DeepSeek Coder écrivent leur premier tour aussi vite, Inkling 2 Mini 3,5 % plus vite (la copie du point de reprise d'un tour
  vers la RAM attend maintenant la fin de la réponse), et tous lisent un message complet aussi vite ; le Flash-Next et
  Tinfield-1 gardent le chemin de la v0.8.
- **About ne dit que ce que le serveur a dit** : la lecture des images affichait « no » une seconde au démarrage de la page ;
  elle affiche « reading… » jusqu'à la réponse du serveur.
- **Lapilli 0.9.0** dans About et `/metrics`.

## Nouveautés de la v0.8

- **Gemma 4 26B A4B sur une V100**, le huitième modèle : le mélange d'experts de Google avec entrée d'images, tout son contexte
  de 262 144 jetons sur une carte de 32 Go. **106** jetons/s avec son brouillon sur une conversation, 109 sur une sortie
  structurée ; 699 jetons/s en lecture à 16K. Ses matrices FP8 tournent en blocs Q8_0 (une V100 n'a pas le FP8), son attention
  à fenêtre et son prompt par des chemins pour Volta. Voir [Gemma 4 26B A4B](#gemma-4-26b-a4b-sur-une-seule-v100).
- **Une conversation reprise de son cache donne la même réponse que lue depuis le début**, au bit près, pour Gemma 4, le 27B
  et DaisyRose-27B : le serveur garde le point de reprise de chaque tour là où une lecture depuis le début coupe un morceau ;
  un tour relit donc jusqu'à un morceau (2 048 ou 4 096 jetons ; environ 1,2 s de plus dans le cas mesuré). Les cinq autres
  peuvent encore continuer autrement : voir [Le détail des mesures](#le-détail-des-mesures).
- **Télécharger les modèles depuis la page.** About, **Models**, liste les huit paquets mesurés par ce fork. **Download** en
  récupère un, le construit quand il se fait ici (DaisyRose-27B, Tinfield-1, le DeepSeek Coder), le vérifie octet pour octet
  contre le paquet mesuré, et l'ajoute à la liste sans redémarrer ; chaque étape dit sa vitesse et le temps restant. Voir
  [Télécharger les modèles depuis la page](docs/configuration/models.md#downloading-models-from-the-page).
- **L'adresse de l'API des images** dans About, à côté de celle de la conversation.
- **Les processeurs sans AVX2** : l'étage processeur des experts tourne sur un processeur qui n'a que l'AVX, grâce à la
  demande de fusion d'Igorxp5. Pas essayé ici (cette machine a l'AVX2) ; ses essais vérifient chaque point d'entrée sur un tel
  processeur.
- **Basalt 0.6.0 et la suite** (`main` à `148bc449`, 437 commits de l'amont depuis la base de la v0.7) : le fork suit de nouveau
  l'amont, chaque chemin Volta gardé, avec les choix de la v0.7 sur deux V100 (plus besoin de `--gpu-mode` ; le prompt du
  Flash-Next partage ses experts avec la deuxième carte comme en v0.7).
- **Inkling 2 Mini** refuse `--kv nvfp4` au démarrage sur une V100 : ses fenêtres de deux lignes ou plus y sortaient non finies.
- **Les mêmes résultats** : le 27B, DaisyRose-27B, le Flash-Next et Tinfield-1 donnent les chiffres de justesse de la v0.6
  au dernier chiffre ; Inkling 2 Mini, Hy4-flash et le DeepSeek Coder bougent de quelques millièmes avec les changements de
  l'amont. Contre la v0.7 le même jour, trois passages chacun, les vitesses sont les mêmes à ±2 % ; Inkling 2 Mini écrit 1 à
  2 % moins vite.
- **Les essais de parité qu'une V100 ne peut pas faire le disent** : dix essais GPU de l'amont y sont sautés avec leur raison au
  lieu d'échouer, et un nouvel essai vérifie les produits de fenêtre de Gemma 4 sur une V100 (voir
  [Le détail des mesures](#le-détail-des-mesures)).
- **Lapilli 0.8.0** dans About et `/metrics`.

## Nouveautés de la v0.7

<p align="center"><img src="docs/img/lapilli-models.png" alt="La carte Models d'About : les sept paquets recommandés sur un même serveur, le Flash-Next chargé, Use à côté de chacun des autres" width="600"></p>

- **Changer de modèle depuis la page.** Un serveur lancé avec un fichier de configuration qui liste plusieurs paquets
  ([docs/configuration/models.md](docs/configuration/models.md#on-two-v100s)) les montre dans About, dans la nouvelle carte
  **Models**, une ligne chacun : son état, son contexte et ce qu'il lit. **Use** passe à un modèle : le serveur décharge celui
  qui tourne, puis charge l'autre, et les demandes attendent pendant ce temps. **Unload** libère la mémoire du modèle sur les
  cartes ; **Load** le recharge. Load et Unload sont une idée du fork d'Igorxp5, adaptée ici.
- **La page en anglais ou en français.** En anglais par défaut ; **Français**, dans About, **Page settings**, la passe en
  français, et le navigateur garde le choix. Environ 900 textes dans les deux langues ; ce qu'écrit le modèle n'est pas traduit.
- **Une longue conversation garde son texte.** Le réglage **Room kept for the next response** de la page vaut maintenant
  **Longest response, text only** par défaut : la réflexion s'adapte à la place qui reste, et la conversation n'est résumée
  que quand son texte ne tient plus.
- **Une image de conteneur pour la V100**, de wzcl1 : le `Dockerfile` compile sur CUDA 12.6.3 pour sm_70 (CUDA 13 ne compile
  plus pour Volta).
- **Le même moteur que la v0.6** : les programmes de l'archive sont ceux de la v0.6.0-v100.1, ses chiffres de justesse et de
  vitesse restent valables. About et `/metrics` donnent Lapilli 0.7.0.

## Nouveautés de la v0.6

- **Deux nouvelles familles de modèles sur Volta.** **Hy4-flash** sur deux V100 : son attention de lecture (MLA) sur les cœurs
  tensoriels, les lignes d'experts de la seconde carte additionnées en FP16 avant de passer le bus, la lecture à l'avance des
  experts dans le cache L2 coupée sur une carte au petit L2. **Inkling 2 Mini** sur une seule V100 : son brouillon DSpark sur
  V100, son attention de lecture sur les cœurs tensoriels, la même justesse que Basalt sur une RTX 5090.
- **Des modèles réentraînés, convertis en quelques minutes** par le convertisseur de Basalt : DaisyRose-27B depuis son
  checkpoint NVFP4, Tinfield-1 depuis son GGUF avec le brouillon et les images du paquet du Flash-Next.
- **Le 27B lit les longs messages plus vite** : +43 % à 16K, par des produits FP16 sur les cœurs tensoriels (une idée
  de [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast), Apache 2.0). Au bout de son contexte, il arrête
  maintenant d'écrire au lieu d'échouer.
- **Images et vidéo** : l'onglet Images, avec `sd-server` comme second moteur sur les mêmes cartes, et ses modèles installés
  depuis l'onglet en un clic (voir [Images et vidéo](#images-et-vidéo)).
- **Les réglages du moteur dans la page** (About) : la longueur du contexte et la lecture des images, gardées pour chaque
  fichier de modèle et appliquées en relançant le moteur.
- **Une longue conversation continue** : près du bout du contexte, la page laisse de côté la réflexion des tours passés, ou
  remplace les plus anciens tours par un résumé ; une réponse coupée par le contexte continue dans sa bulle (**Continue**),
  comme dans la page de llama.cpp. Le serveur continue une conversation qui finit par un message de l'assistant
  (`--prefill-assistant`, allumé par défaut).
- **« This page was updated »** : la page prévient quand les fichiers du serveur sont plus récents que ceux qu'elle fait
  tourner.
- **Basalt 0.5.6** : le fork suit de nouveau `main` (515 commits de Basalt depuis la base de la v0.5), avec tous les chemins
  Volta gardés.
- **De la communauté** : les deux correctifs de koldfrontier, un essai de vision qui compile avec CUDA 12.8 et gcc 14.3,
  et le passage à blanc du convertisseur qui ne s'arrête plus à la section `hc8`.
- **Le numéro de Lapilli** : l'onglet About et `/metrics` donnent celui de Lapilli (0.6.0) à côté de celui de Basalt (0.5.6).

## Essayé par la communauté

Des utilisateurs ont essayé Lapilli sur leurs propres machines et ont tout partagé. Leurs chiffres, tels qu'ils les ont
donnés :

| | Machine | Ce qu'ils ont fait tourner | Leurs résultats |
|---|---|---|---|
| **[nebod99](docs/community/one-v100-pcie-linux.md)** | 1 × V100 PCIe 32 Go, Linux (CUDA 12.6.3 sous Docker), i9-10940X, 96 Go | v0.4, Qwen3.8-Flash-Next `IQ3_S`, un message de 7 242 jetons, réflexion allumée | **100,9 jetons/s** à 128K de contexte (Strata : 55,6), premier jeton en **8,7 s** (22,6) ; sur plus de 2 500 questions, la même justesse que Strata |
| **[ildargiv](docs/community/v100-16gb-linux.md)** | 1 × V100-SXM2 **16 Go**, Ubuntu 22.04, Ryzen 5 5600G, 96 Go | v0.4, Qwen3.8-Flash-Next `IQ3_XXS`, la première carte de 16 Go | **67,8 / 76,0 / 70,4 jetons/s** en écriture après des messages de 1K / 8K / 32K ; lecture 497 / 1 033 / 1 174 jetons/s ; un réglage stable pour 16 Go |
| **[Csavoldi](docs/community/inkling2-mini.md)** | 2 × V100 PCIe 32 Go, une en service | **Inkling 2 Mini** porté sur Lapilli : Basalt v0.5.5 fusionné avec les chemins Volta | **69 jetons/s** en écriture (60,5 à 42K, 44,4 à 165K) ; lecture 850 jetons/s ; contexte de 512K ; 5 sur 5 au premier choix contre llama.cpp |
| **[koldfrontier](docs/community/two-v100-pcie-linux.md)** | 2 × V100 32 Go, les deux en service, Ubuntu 26.04, 2 × Xeon Gold 6138, 192 Go | v0.4 et v0.5, des versions réentraînées du Qwen3.8-Flash-Next en Q5_K, deux créneaux de 262K | v0.4 : deux demandes à la fois à **69,8 jetons/s chacune** (Strata : 52,0), plus long arrêt à côté d'un message de 109K **0,19 s** (7,0) ; une seule demande 76 (Strata : 86) ; la v0.5 à la même vitesse que la v0.4 ; accès pair à pair exact à l'octet sur cette carte mère |
| **[nkhaooat](docs/community/three-engines-two-v100-pcie.md)** | 2 × V100 PCIe 32 Go (Gen3 x8, pair à pair allumé), Ryzen 9 7945HX3D, 96 Go, Linux | v0.5, Qwen3.8-Flash-Next `UD-Q4_K_XL`, contexte de 262K, deux créneaux, contre Strata et sFNX sur 966 essais notés | la même justesse que les deux autres (860 réussis ; Strata 864, sFNX 858) ; **146,2 jetons/s** sur des retouches et **117,6** sur du code (sFNX 107,7 / 101,3, Strata 59,5 / 77,1) ; lecture 1 453 jetons/s à 35,8K (sFNX 2 060) |

Merci à nebod99, ildargiv, Csavoldi, koldfrontier et nkhaooat. Lapilli n'avait jamais tourné que sur une seule machine ; vous
l'avez emmené sous Linux, sur une seule carte, sur une V100 de 16 Go, vers un nouveau modèle et sur des paires PCIe avec le
pair à pair allumé, en le mesurant avec soin contre d'autres moteurs et en écrivant ce qu'il faut pour refaire la même chose.
Chaque propriétaire de V100 profite de votre travail.

## Démarrage rapide (Windows)

1. Télécharger `lapilli-v100-v0.11.0-v100.1-windows-x64.zip` depuis les
[versions](https://github.com/chris83-dev/lapilli-v100/releases) et le décompresser. Il contient `bin\` (`basalt`,
`basalt-bench`, `basalt-probe`, `basalt-vision`, et `sd-server`, `sd-cli` pour l'onglet Images), le serveur, la page,
`data\`, `docs\`, `requirements.txt` et les licences, compilés pour les sept familles de modèles ; comme les archives de
Basalt, ni bibliothèques CUDA ni environnement Python. 2. Installer un pilote NVIDIA qui prend en charge CUDA 12.6 (essayé :
561.17), les bibliothèques d'exécution de CUDA 12 dans le `PATH` (`cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll`
: le CUDA Toolkit 12.6 à 12.9 les installe) et le Microsoft Visual C++ 2015-2022 Redistributable (x64). 3. Créer
l'environnement Python à la racine de l'archive : `py -3 -m venv .venv` puis `.venv\Scripts\pip install -r
requirements.txt`. 4. Télécharger un paquet et lancer le serveur avec sa commande (voir [Modèles
recommandés](#modèles-recommandés)), puis ouvrir `http://127.0.0.1:8080/`. L'onglet Images est là dès le départ :
installez-y un modèle.

## Prérequis

- Une ou plusieurs cartes NVIDIA V100 : une carte de 32 Go pour Qwen3.6-35B-A3B, le 27B, DaisyRose-27B, Inkling 2 Mini et
  Gemma 4 26B A4B ; deux pour le DeepSeek Coder, le Flash-Next, Tinfield-1 et Hy4-flash tels que mesurés. Essayé par des
  utilisateurs : des V100 PCIe 32 Go, seules et par paires, et une V100-SXM2 16 Go avec le Flash-Next (voir [Essayé par la
  communauté](#essayé-par-la-communauté)).
- Windows 10 ou 11 x64, ou Linux (lancé par des utilisateurs avec CUDA 12.6.3 sous Docker, sous Ubuntu 22.04, et sous Ubuntu
  26.04 avec CUDA 12.8 ; les étapes de compilation ci-dessous sont pour Windows).
- CUDA Toolkit 12.6 à 12.9 (CUDA 13 a abandonné Volta), Visual Studio 2022 Build Tools (C++), CMake 3.24+, Python 3.10+.
- De la mémoire vive et un SSD rapide pour les experts qui ne tiennent pas dans les cartes. Essayé avec 96 Go de mémoire.
- Pour l'onglet Images : de la place sur le disque pour ses modèles (13 à 40 Go chacun) ; l'archive Windows contient
  `sd-server`, et l'onglet installe `ffmpeg` pour les vidéos (sous Linux : compiler `sd-server` et installer `ffmpeg`, voir
  [docs/images.md](docs/images.md)).

## Compiler

Depuis une *x64 Native Tools Command Prompt for VS 2022* :

```bat
git clone https://github.com/chris83-dev/lapilli-v100 lapilli && cd lapilli
cmake -S . -B build70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_RUNTIME_LIBRARY=Shared ^
  "-DBASALT_MODELS=qwen4exp;deepseek41;qwen35;qwen35moe;hy4flash;inkling2;gemma4"
cmake --build build70
py -3 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

Les exécutables arrivent dans `bin\`, compilés pour les sept familles des neuf modèles de [Les modèles](#les-modèles)
(DaisyRose-27B et Tinfield-1 sont le 27B et le Flash-Next réentraînés). `-DBASALT_MODELS` est obligatoire depuis Basalt
0.6.0 : une liste plus courte comme `qwen4exp;qwen35` en compile moins, et `all` compile en plus ERNIE-5.5-Flash et
GLM-5.3-Flash, pas essayés sur V100. Une compilation complète des sept familles de modèles, essais compris, a pris 1 h 18
min sur un i9-14900K de 24 cœurs avec 8 travaux en parallèle. `-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared` évite un `cudart` en
double à l'édition des liens sous Windows. `-DBUILD_TESTING=ON` ajoute les essais de parité (`ctest --test-dir build70 -L
gpu`). Sous Linux, des utilisateurs l'ont compilé avec les mêmes options CMake (voir leurs rapports).

## Ce qui change par rapport à Basalt

- **Compilation** : la compute capability 7.0 seulement, par défaut (toute autre est refusée, avec un renvoi vers
  Basalt), avec CUDA 12.6 à 12.9 (CUDA 13 a laissé tomber la V100).
- **Une couche de compatibilité** (`include/basalt/kernels/volta_compat.cuh`) : les instructions PTX récentes utilisées par le
  moteur (`cp.async`, `ldmatrix`, les formes `mma` de Turing et d'Ampere, conversions tf32 et bf16) ont un équivalent juste en
  sm_70, et `griddepcontrol` et la lecture à l'avance dans le L2 ne font rien, donc les noyaux compilent et tournent juste sur
  une V100. Les noyaux qui ont besoin de groupes de blocs ont des versions V100 sans eux.
- **Des chemins V100 pour les noyaux chauds** : le chemin dp4a de llama.cpp pour les produits quantifiés des messages, et sa
  version NVFP4 sur les cœurs tensoriels de Volta avec les mêmes bits ; des produits FP16 sur les cœurs tensoriels pour les
  longs messages du 27B ; l'attention int8 de lecture sur les cœurs tensoriels de la V100 (`mma.m8n8k4`, de Strata) ;
  l'attention de lecture du 27B, d'Inkling 2 Mini et de Hy4-flash sur WMMA ; la lecture des hyper-connexions, le routeur,
  les experts du décodage et la récurrence GDN réécrits pour Volta ; les deux brouillons d'Inkling sur V100 ; l'indexeur du
  DeepSeek sans groupes de blocs ; l'échange d'experts entre deux cartes réglé pour la V100. Ce qui remplace quoi, pourquoi
  et ce que chaque partie a apporté : [How Lapilli runs on a V100](docs/v100.md) (en anglais).
- **L'accès pair à pair est coupé par défaut sur Volta** : sur la machine d'essai, les copies directes entre les deux V100
  rendaient des données fausses. Les copies passent par l'hôte. `BASALT_PEER_NO_P2P=0` rallume l'accès pair à pair, à vos
  risques. Deux utilisateurs l'allument sur des paires PCIe, après un essai exact à l'octet réussi sur leurs cartes mères (voir
  les rapports de koldfrontier et de nkhaooat) : faites un tel essai avant de l'allumer.
- **Serveur** : la reprise exacte d'un tour suivant (`--exact-resume`) ; les conversations de la page et sa galerie gardées
  par le serveur quand on le demande (`/api/conversations/`, `/api/galerie/`) ; la carte des experts et les chiffres des
  créneaux sur `/metrics` et `/slots` ; `fit_max_tokens: true` dans une requête ramène son `max_tokens` à la place que
  laisse le contexte ; une conversation qui finit par un message de l'assistant le continue ; les réglages du moteur de la
  page (`/api/engine-settings`) ; images et vidéos par `sd-server` (`/api/images`, et `POST /v1/images/generations`).
- **La page de Lapilli** à `/`, avec son onglet Images ; le tableau de bord de Basalt à `/dashboard`.

Les variables d'environnement `BASALT_*` ajoutées par le portage sont les interrupteurs A/B de ses mesures ; leurs valeurs par
défaut sont les meilleures mesurées sur V100, et ce ne sont pas des réglages. Quelques-unes peuvent aider : `BASALT_MMQ_HMMA=0`
et `BASALT_ATTN_PROMPT=i8` remettent les produits et l'attention de la lecture sur leurs voies de la v0.4 si une nouvelle voie
se comporte mal sur votre carte ; `BASALT_DENSE_HGEMM=0` remet les longs messages du 27B sur la voie de la v0.5 ;
`BASALT_MULTI_V70=0` éteint la disposition Q5_K plus rapide du DeepSeek (et `auto` l'allume pour les autres modèles).

## Pas essayé

NVLink avec l'accès pair à pair allumé ; les modèles autres que le Flash-Next, et l'onglet Images, sous Linux ; d'autres
paquets que ceux ci-dessus (et `IQ3_S`, `IQ3_XXS` et des versions réentraînées du Flash-Next, lancés par des utilisateurs) ;
le paquet `MX8` d'Inkling 2 Mini ; ERNIE-5.5-Flash et les autres modèles de l'amont absents ci-dessus ; les paquets NVFP4 de
la famille du Flash-Next ; le partage du mélangeur GDN entre deux cartes qui ne sont pas pareilles ; un processeur sans AVX2
(le chemin AVX1, celui d'Igorxp5).

## Assistance

Ce fork est partagé tel quel, dans l'espoir qu'il aide d'autres propriétaires de V100. Il n'y a aucune promesse d'assistance
ni de mise à jour. Les tickets peuvent être lus, mais peuvent rester sans réponse.

## Remerciements et licence

MIT, comme Basalt ([LICENSE](LICENSE)). Lapilli repose sur le travail d'autres personnes :

- [Basalt](https://github.com/jesdga95/basalt) de Jesús Gulfo (MIT) : le moteur, ses familles de modèles et la console
  de la carte des experts.
- [Strata](https://github.com/Niko1221/Strata) de Niko1221 et des contributeurs de Strata (MIT) : l'origine de Basalt, et le
  noyau d'attention de lecture pour V100 utilisé ici.
- [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (MIT) : les produits dp4a des messages ; le résumé de conversation
  et le **Continue** de sa page, que la page de Lapilli suit.
- [ninfer-v100-fast](https://github.com/ddominet/ninfer-v100-fast) de ddominet (Apache 2.0, d'après ninfer-v100 de geoffwatts
  et ninfer de Neroued) : l'idée des produits FP16 des longs messages du 27B.
- [NInfer](https://github.com/ashalliants/ninfer-3090) d'ashalliants (Apache 2.0, d'après ninfer de Neroued) : que la liste
  du brouillon du Flash-Next laisse de côté des jetons des langues européennes, et que le brouillon DFlash 2 rapporte sur
  Inkling ; sa page de chiffres pour la V100, que [Benchmarks](docs/benchmarks.md) cite.
- [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) de leejet (MIT) : le `sd-server` de l'onglet Images.
- Les auteurs des modèles (Qwen, Google, DeepSeek, Tencent, Thinking Machines Lab, RadixArk, badtheorylabs, Wan-AI,
  Lightricks), et les paquets et fichiers : [ISTA-DASLab](https://huggingface.co/ISTA-DASLab) (le Coder à 192 experts),
  [Unsloth](https://huggingface.co/unsloth) (le brouillon DSpark, LTX-2.3 et d'autres fichiers en GGUF),
  [z-lab](https://huggingface.co/z-lab) (DFlash 2), [incoai](https://huggingface.co/incoai) (le DFlash 2 d'Inkling),
  lightx2v (le LoRA Lightning), leejet, QuantStack, city96 et mradermacher (des fichiers GGUF), jesdga (les paquets de
  Basalt).
- [marked](https://github.com/markedjs/marked) (MIT) : la mise en forme du texte de la page. Police Geist (SIL Open Font
  License).

Toutes les mentions sont dans [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES). Le README de Basalt, avec ses modèles et sa
documentation, est sur [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt) ; le dossier `docs/` de ce dépôt est
la documentation de Basalt, écrite pour Blackwell, avec les pages propres à Lapilli (les bancs, comment il tourne sur une
V100, l'onglet Images, les rapports de la communauté).

English: [README.md](README.md).
