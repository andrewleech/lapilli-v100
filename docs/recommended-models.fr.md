# Modèles recommandés

[Lapilli](../README.fr.md) · [English](recommended-models.md)

Les paquets avec lesquels tous les chiffres du [README](../README.fr.md#les-modèles) ont été mesurés, et où les télécharger. Chaque paquet a sa propre
licence, sur sa page Hugging Face. La commande `hf`, plus bas, est l'outil de Hugging Face ; s'il n'est pas installé, écrivez
`uv tool run --from huggingface-hub hf` à la place de `hf`.

La longueur du contexte, la lecture des images et les réglages que seuls certains modèles ont se règlent dans la page
(À propos, **Réglages du moteur**) et se gardent pour chaque fichier de modèle : sans choix, 65 536 jetons, et les images allumées
quand le paquet porte un encodeur d'images. Les commandes ci-dessous les laissent à la page ; `--max-context N` ou
`--vision` sur la ligne de commande passent devant elle. Plusieurs paquets peuvent partager un serveur : on les liste dans
un fichier de configuration et on passe de l'un à l'autre dans la page (À propos, **Modèles**), comme dans
[docs/configuration/models.md](configuration/models.md#on-two-v100s). À propos, **Modèles**, télécharge aussi les paquets
ci-dessous que le serveur n'a pas, fabrique ceux qui n'ont pas de paquet tout fait, et les ajoute à sa liste sans redémarrer :
voir [Downloading models from the page](configuration/models.md#downloading-models-from-the-page) (en anglais).

<p align="center"><img src="img/lapilli-downloads-fr.png" alt="La rubrique Modèles de la fenêtre À propos, la page en français : le modèle que ce serveur a déjà, et ceux qu'il peut télécharger, chacun avec sa taille et les V100 sur lesquelles il a été mesuré" width="600"></p>

## Qwen4-35B-A3B, sur une seule V100

Le mélange d'experts de Qwen, 35 milliards de paramètres dont 3 milliards actifs : 40 couches (30 Gated DeltaNet, 10 couches
d'attention avec un indexeur), 256 experts dont 8 choisis pour chaque jeton et un partagé à côté, la réflexion et les
outils, les images en entrée, et le brouillon MTP du modèle dans le paquet. Sa table n-gram reste sur le disque et se lit à
chaque jeton : gardez le paquet sur un disque NVMe.

Deux paquets du même modèle. Prenez le second, ou le premier si vous ne voulez rien construire :

- **Qwen4-35B-A3B** : le paquet tel que Basalt l'a publié. Rien à construire.
- **Qwen4-35B-A3B, GPTQ 1207** : le même paquet avec les experts du nouveau paquet de Basalt, calibrés par GPTQ, et le
  brouillon plus récent publié par Qwen le 7 décembre 2026. Ses réponses sont plus proches de celles du modèle en pleine
  précision : sur 417 conversations, un écart (KLD) de 0,0702 contre 0,0892, et le même premier jeton que le modèle complet
  93,7 % du temps contre 92,9 %. Le brouillon ne change aucune réponse, seulement la vitesse à laquelle elle s'écrit.
  À propos, **Modèles**, le construit à partir du premier paquet et d'environ 18 Go de deux paquets plus récents.

Si vous avez **Qwen4-35B-A3B, GPTQ**, le paquet de Lapilli v0.12 à v0.18, il marche comme avant, sous le même nom.
À propos, **Modèles**, fait le nouveau à partir de lui avec 0,3 Go à télécharger ; vous pouvez ensuite y supprimer l'ancien.

À propos, **Modèles**, construit aussi **Qwen4-35B-A3B, DFlash 2**, le même paquet avec le brouillon en blocs DFlash 2 de RadixArk, et le démarre avec ce
brouillon : le JSON s'écrit bien plus vite, la prose un peu moins vite ([Nouveautés de la v0.16](whats-new/v0.16.fr.md#nouveautés-de-la-v016)).

Le paquet le plus récent de Basalt pour ce modèle (révision `1b307022` et suivantes) change aussi ses autres poids vers des
formats que cette version ne lit pas (couches denses et tête en int8, hyper-connexions en FP8) : prenez les révisions
ci-dessous.

- **Paquet** : `Qwen4-35B-A3B-NVFP4.basalt`, 45,4 Go : le paquet officiel de Basalt, révision `48ac2749`. Ses chiffres ici ont été
  mesurés avec son premier envoi (`c0bba5d2`) : les mêmes poids ; seul le texte de licence intégré à ses métadonnées diffère.
- **Téléchargement** : [jesdga/Qwen4-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) (révision
  `48ac2749`) · [lien
  direct](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt/resolve/48ac27498ea36dbcc56db55fe96eba6b4b05626a/Qwen4-35B-A3B-NVFP4.basalt)
- **Il faut** : une V100 de 32 Go, le paquet sur un disque NVMe

```bat
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 48ac27498ea36dbcc56db55fe96eba6b4b05626a --local-dir models
bin\basalt.exe serve models\Qwen4-35B-A3B-NVFP4.basalt --gpu 0 --port 8080
```

**Le paquet GPTQ 1207 à la main** : le convertisseur prend toutes les sections du premier paquet, la section `experts` du
nouveau paquet de Basalt (même taille, même disposition) et le brouillon d'un troisième, et note dans les métadonnées du paquet
d'où ils viennent. La page ne télécharge que les morceaux utiles (18,4 Go). À la main, prenez le nouveau paquet entier (34,4 Go)
et les [trois morceaux du brouillon](mtp-graft.md#the-drafter-of-7-december-2026) (0,3 Go, dans `checkpoints\mtp1207`) ; le
fichier est le même :

```bat
hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --revision 1b3070221a6b6d8fd40a591049c0db298378ed5f --local-dir checkpoints\qwen4-gptq
.venv\Scripts\python tools\convert\convert.py --sections-from models\Qwen4-35B-A3B-NVFP4.basalt --experts-from checkpoints\qwen4-gptq\Qwen4-35B-A3B-NVFP4.basalt --mtp-from checkpoints\mtp1207 --out models\Qwen4-35B-A3B-NVFP4-GPTQ-1207.basalt
bin\basalt.exe serve models\Qwen4-35B-A3B-NVFP4-GPTQ-1207.basalt --gpu 0 --port 8080
```

Le paquet fini fait 45 373 385 163 octets (SHA-256 `0b6e2b41…`), celui que construit À propos, **Modèles**. À partir du paquet
GPTQ de la v0.12 à la v0.18, `--sections-from models\Qwen4-35B-A3B-NVFP4-GPTQ.basalt --mtp-from checkpoints\mtp1207` donne le
même fichier.

**Si près du modèle complet** : deux références en pleine précision (vLLM et transformers, BF16) s'accordent entre elles à
un KLD de 0,023 près. Pour séparer le moteur du paquet, la référence a aussi tourné avec les poids lus dans le paquet :
l'arrondi des poids seul coûte 0,072, et le moteur n'y ajoute rien de mesurable (+0,0001 ± 0,0009). À poids égaux, le moteur
sur V100 est à 0,016 du calcul complet, plus près que vLLM. De meilleures réponses demandent de meilleurs poids : d'où le
paquet GPTQ.

## Qwen3.6-35B-A3B, sur une seule V100

Un mélange d'experts de 35 milliards de paramètres, dont 3 milliards actifs : 40 couches (30 Gated DeltaNet, 10 d'attention
à porte), 256 experts dont 8 choisis pour chaque jeton et un expert partagé à côté, réflexion et outils, entrée d'images, un
contexte jusqu'à 262 144 jetons, et le brouillon MTP du modèle lui-même dans le paquet.

- **Paquet** : `Qwen3.6-35B-A3B-NVFP4.basalt`, 22,6 Go : le paquet officiel de Basalt
- **Téléchargement** : [jesdga/Qwen3.6-35B-A3B-Basalt](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) (révision
  `6db0622a`) · [lien
  direct](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt/resolve/6db0622af0e2027f6537c9e5d48ee537d429d63c/Qwen3.6-35B-A3B-NVFP4.basalt)
- **Il faut** : une V100 de 32 Go

```bat
hf download jesdga/Qwen3.6-35B-A3B-Basalt Qwen3.6-35B-A3B-NVFP4.basalt --revision 6db0622af0e2027f6537c9e5d48ee537d429d63c --local-dir models
bin\basalt.exe serve models\Qwen3.6-35B-A3B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Conversations reprises** : un tour repris de son cache lit la réponse d'avant et son nouveau message. Le gabarit du modèle
lui-même laisse la réflexion des réponses passées hors de l'historique : ces jetons-là ne sont jamais gardés.

## Qwen3.8-27B, sur une seule V100

Un modèle dense de 27 milliards de paramètres : 64 couches (48 Gated DeltaNet, 16 d'attention à porte), réflexion et outils,
un contexte jusqu'à 262 144 jetons, et deux brouillons dans le paquet, qui écrivent plusieurs jetons à la fois : le
brouillon par blocs DFlash 2 et la couche MTP du modèle lui-même. Le moteur prend celui qui garde le plus de jetons sur le
texte en cours.

- **Paquet** : `Qwen3.8-27B-QUASAR-NVFP4.basalt`, 21,1 Go : le paquet officiel de Basalt (poids NVFP4, depuis le checkpoint
  de QUASAR)
- **Téléchargement** : [jesdga/Qwen3.8-27B-Basalt](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) · [lien
  direct](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt/resolve/main/Qwen3.8-27B-QUASAR-NVFP4.basalt)
- **Il faut** : une V100 de 32 Go

```bat
hf download jesdga/Qwen3.8-27B-Basalt Qwen3.8-27B-QUASAR-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-27B-QUASAR-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

**Conversations reprises** : un tour repris de son cache ne lit que ses nouveaux jetons (1,6 s pour un tour après
9 038 jetons, mesuré avec la v0.9 ; 2,7 s en v0.8) ; sa réponse peut différer dans les derniers bits de la même conversation lue
depuis le début. Avec `--exact-resume`, le serveur garde le point de reprise de chaque tour là où une lecture depuis le
début coupe un morceau (tous les 4 096 jetons, sur une carte) : la même réponse, au bit près (mesuré), pour jusqu'à
4 095 jetons relus (1,2 s de plus dans le cas mesuré).

## Inkling 2 Mini, sur une seule V100

Le mélange d'experts de Thinking Machines Lab : 26,2 milliards de paramètres, dont 3,4 milliards actifs (128 experts, 8
choisis pour chaque jeton), ses 12 couches du milieu jouées trois fois pour chaque jeton, la lecture d'images, un contexte
jusqu'à 1 048 576 jetons, et un brouillon DSpark dans le paquet. Le brouillon de Basalt pour ce modèle est écrit pour
Blackwell ; Lapilli lui donne un chemin V100, allumé par défaut, avec le même texte que sans lui.

- **Paquet** : `Inkling-2-Mini-NVFP4-DQ8.basalt`, 19,7 Go, le paquet officiel à la révision `3d27b47c` : les experts routés de
  ses quatre dernières couches, en MXFP8 dans la version publiée, y gardent les mêmes valeurs en Q8_0, qu'une V100 fait tourner
  sur son chemin dp4a. Le paquet plus récent `MX8` les garde en MXFP8, que Lapilli ne
calcule pas pour ce modèle : il est refusé au départ.
- **Téléchargement** :
  [jesdga/Inkling-2-Mini-Basalt](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/tree/3d27b47c40f290ecfbf3ae70265bddb65c2635c1)
  · [lien
  direct](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt/resolve/3d27b47c40f290ecfbf3ae70265bddb65c2635c1/Inkling-2-Mini-NVFP4-DQ8.basalt)
- **Il faut** : une V100 de 32 Go

```bat
hf download jesdga/Inkling-2-Mini-Basalt Inkling-2-Mini-NVFP4-DQ8.basalt --revision 3d27b47c40f290ecfbf3ae70265bddb65c2635c1 --local-dir models
bin\basalt.exe serve models\Inkling-2-Mini-NVFP4-DQ8.basalt --gpu 0 --vram-reserve-mib 700 --port 8080
```

**Le brouillon DFlash 2** : le [brouillon par blocs d'incoai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) pour
Inkling, ajouté au paquet ci-dessus en quelques secondes, dans la page (À propos, **Modèles**, *Inkling 2 Mini, DFlash 2*) ou à
la main ([comment](configuration/models.md#downloading-models-from-the-page)). Le même texte : avec la v0.16, 149 / 259 / 138 jetons/s
(conversation / structurée / texte) contre 137 / 262 / 118 avec DSpark.

**Conversations reprises** : un tour repris de son cache ne lit que ses nouveaux jetons ; sa réponse peut continuer
autrement que la même conversation lue depuis le début (dès le 31e jeton dans le cas mesuré avec la v0.9). Avec
`--exact-resume` (sur une carte), Inkling lit un message en morceaux fixes de 4 096 jetons comptés depuis son début et le
serveur garde le point de reprise de chaque tour sur eux : la même réponse, au bit près (mesuré), pour environ 0,5 s de plus
par tour, et un message de 10 000 jetons lu 1,2 % moins vite.

## DaisyRose-27B, le 27B réentraîné, sur une seule V100

[DaisyRose-27B](https://huggingface.co/RadixArk/DaisyRose-27B), de RadixArk, est le Qwen3.8-27B réentraîné par renforcement
(Apache 2.0), meilleur que sa base sur les tâches d'agent selon ses auteurs. Il a l'architecture et le tokenizer du 27B : le
convertisseur de Basalt fabrique donc son paquet depuis le checkpoint NVFP4 de RadixArk, avec le brouillon DFlash 2 du 27B, en
deux minutes environ. Une V100 n'a pas de FP8 : ses poids d'attention et de Gated DeltaNet en FP8 deviennent du Q8_0 au
chargement ; il prend donc 2,8 Gio de plus sur la carte que le 27B et lit 17 % d'octets de plus pour chaque jeton.

- **Checkpoint** : [RadixArk/DaisyRose-27B-NVFP4](https://huggingface.co/RadixArk/DaisyRose-27B-NVFP4) (révision `d7a48599`,
  6 fichiers)
- **Brouillon** : [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (révision `50307d4c`)
- **Il faut** : une V100 de 32 Go

```bat
hf download RadixArk/DaisyRose-27B-NVFP4 --revision d7a485994f1cc0c756efb9f157a9842b2df703fc --local-dir checkpoints\daisyrose-nvfp4
hf download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 --local-dir checkpoints\dflash2
.venv\Scripts\python tools\convert\convert.py --checkpoint checkpoints\daisyrose-nvfp4 --drafter checkpoints\dflash2 --name "DaisyRose-27B NVFP4" --out models\DaisyRose-27B-NVFP4.basalt
bin\basalt.exe serve models\DaisyRose-27B-NVFP4.basalt --gpu 0 --kv int8 --port 8080
```

Le paquet fini fait 23 749 973 433 octets. Basalt ne publie pas de référence BF16 pour lui : celle qui a servi à mesurer sa
justesse a été faite comme celles de Basalt, depuis le GGUF BF16
([bartowski](https://huggingface.co/bartowski/RadixArk_DaisyRose-27B-GGUF)), par `llama-perplexity` de llama.cpp.

**Conversations reprises** : comme pour le 27B : 1,6 s pour un tour repris de son cache, mesuré avec la v0.9 (2,8 s en
v0.8) ; la même réponse, au bit près, avec `--exact-resume` (mesuré ; 1,2 s de plus dans le cas mesuré).

## Gemma 4 26B A4B, sur une seule V100

Le mélange d'experts de Google : 26 milliards de paramètres, dont 4 milliards actifs, 30 couches (25 lisent une fenêtre
glissante de 1 024 jetons), entrée d'images, jusqu'à 262 144 jetons de contexte, et un brouillon dans le paquet. Une V100
n'a pas le FP8 : au chargement, ses matrices FP8 deviennent des blocs Q8_0. Depuis la v0.11, son attention, les experts de
ses messages et ses matrices 8 bits passent par des noyaux propres à la V100 au lieu de produits BF16 émulés, et son
brouillon choisit dans un index de tout le vocabulaire qui connaît les jetons de la conversation.

- **Paquet** : `Gemma-4-26B-A4B-it-NVFP4-F8.basalt`, 18,4 Go, le paquet officiel à la révision `aec7c37c`.
- **Téléchargement** :
  [jesdga/Gemma-4-Basalt](https://huggingface.co/jesdga/Gemma-4-Basalt/tree/aec7c37c4ed2c0066d56d8597aa064f0114c81e6) ·
  [lien
  direct](https://huggingface.co/jesdga/Gemma-4-Basalt/resolve/aec7c37c4ed2c0066d56d8597aa064f0114c81e6/Gemma-4-26B-A4B-it-NVFP4-F8.basalt)
- **Il faut** : une V100 de 32 Go
- **Adaptateurs LoRA** : GGUF ou PEFT, avec les options et le champ de requête de llama.cpp, un second nom pour le modèle
  avec son adaptateur : [docs/lora.md](lora.md) (en anglais)

```bat
hf download jesdga/Gemma-4-Basalt Gemma-4-26B-A4B-it-NVFP4-F8.basalt --revision aec7c37c4ed2c0066d56d8597aa064f0114c81e6 --local-dir models
bin\basalt.exe serve models\Gemma-4-26B-A4B-it-NVFP4-F8.basalt --gpu 0 --port 8080
```

**Conversations reprises** : sur une V100, un message lu coupé à un autre endroit donne à certaines de ses lignes d'autres
bits. Par défaut, un tour repris de son cache ne lit que ses nouveaux jetons (1,9 s pour un tour après 9 290 jetons, mesuré
avec la v0.9 ; 3,2 s en v0.8), et sa réponse peut continuer autrement que la même conversation lue depuis le début (dès le
44e jeton dans le cas mesuré). Avec `--exact-resume`, le serveur garde le point de reprise de chaque tour là où une lecture
depuis le début coupe un morceau (tous les 2 048 jetons) : le tour suivant lit à partir de là, dans les mêmes morceaux, et
donne la même réponse, au bit près (mesuré), pour jusqu'à 2 047 jetons relus (1,3 s de plus dans le cas mesuré).

## DeepSeek-V4.1-Flash Coder, sur deux V100

DeepSeek-V4.1-Flash est un mélange d'experts : 40 couches de 384 experts, 6 choisis pour chaque jeton plus un expert partagé.
Le Coder GSQ-RCO d'ISTA-DASLab est une version pour le code qui garde 192 des 384 experts de chaque couche, en IQ2_XXS ; le
brouillon DSpark d'Unsloth écrit plusieurs jetons à la fois. Il n'existe pas de paquet Basalt tout fait : on le fabrique à
partir des fichiers GGUF (environ 192 Go à télécharger avec le brouillon, et 192 Go une fois fabriqué).

- **Modèle** :
  [ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF)
  (révision `54229d38`) : les cinq morceaux de `IQ2_XXS/` (72,1 Go), la table Engram
  `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` (110,6 Go) et `mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf` (1,0 Go)
- **Brouillon** : [unsloth/DeepSeek-V4.1-Flash-1017-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF)
  (révision `dfcee0ec`) : `dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf` (8,0 Go)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire dont 20 Go gardés libres (son étage en mémoire est verrouillé), un SSD
  NVMe rapide

1. Mettre les cinq morceaux `IQ2_XXS`, le fichier `mmproj` et la table Engram dans un même dossier, la table Engram renommée
   en sixième morceau : `DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00006-of-00006.gguf`.
2. Convertir, puis ajouter le brouillon (le convertisseur lit les GGUF projetés en mémoire : une dizaine de minutes depuis un
   SSD NVMe, plus d'une heure depuis un disque dur), puis lancer le serveur :

```bat
.venv\Scripts\python tools\convert\convert.py --gguf <dossier>\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-00001-of-00006.gguf --mmproj <dossier>\mmproj-DeepSeek-V4.1-Flash-1017-BF16.gguf --out models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt
.venv\Scripts\python tools\convert\convert.py --dspark dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf --into models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt --undo-dir models\dspark-undo
bin\basalt.exe serve models\DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 700 --ram-reserve-mib 20480 --port 8080
```

Le paquet fini fait 192 059 655 012 octets, en 14 sections. Son classement des experts pour 192 experts, tiré de celui du
modèle de base par `tools/profiles/derive_pruned_profile.py`, est dans `data/profiles/`. Une V100 n'a pas de FP8 : le contexte
est en fp16.

**Le modèle entier, avec 192 Go de RAM.** Les 384 experts d'une couche ne tiennent pas dans 96 Go. Avec 192, une seule V100 fait tourner un
paquet tout prêt, sans rien construire : [DeepSeek-V4.1-Flash 1214, `IQ2_XXS`, par
dbirks](https://huggingface.co/dbirks/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Basalt) (258,6 Go, son brouillon compris). nebod99 a mesuré
38,8 jetons/s après un message court ([le compte rendu, avec la commande](community/one-v100-deepseek-1214.md)). La machine où Lapilli est
développé ne l'a jamais fait tourner.

## Qwen3.8-Flash-Next, sur deux V100

Un mélange d'experts : 48 couches (36 Gated DeltaNet, 12 d'attention QSA) de 512 experts, 10 choisis pour chaque jeton, un
brouillon MTP dans le paquet, et la lecture d'images. Les experts qui ne tiennent pas dans les cartes sont lus depuis la
mémoire, et sa table de jetons par couche est lue dans le paquet à chaque jeton : gardez le paquet sur un SSD NVMe.

- **Paquet** : `Qwen3.8-FN-UD-Q4_K_XL.basalt`, 115 Go (K-quants : les paquets NVFP4 de ce modèle demandent du matériel FP4)
- **Téléchargement** : [jesdga/Qwen3.8-Flash-Next-Basalt](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) · [lien
  direct](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt/resolve/main/Qwen3.8-FN-UD-Q4_K_XL.basalt)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire, un SSD NVMe rapide
- **Plus petit** : `Qwen3.8-FN-UD-IQ3_XXS.basalt` (87,6 Go, même page), lancé par un utilisateur sur une seule V100 de 16 Go :
  voir [son rapport](community/v100-16gb-linux.md)

```bat
hf download jesdga/Qwen3.8-Flash-Next-Basalt Qwen3.8-FN-UD-Q4_K_XL.basalt --local-dir models
bin\basalt.exe serve models\Qwen3.8-FN-UD-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

## Tinfield-1, le Flash-Next réentraîné, sur deux V100

[Tinfield-1](https://huggingface.co/badtheorylabs/Tinfield-1), de badtheorylabs, est le Flash-Next réentraîné pour le travail
au terminal et les longues tâches de programmation (Qwen Community License 1.0). Seuls ses poids d'attention, de Gated
DeltaNet et d'hyper-connexions ont changé : ses experts, ses routeurs, sa tête, ses plongements, son encodeur d'images et sa
couche MTP sont ceux du Flash-Next. Son paquet est donc son propre GGUF, avec le brouillon et les sections d'images du paquet
du Flash-Next, et il tourne à la vitesse du Flash-Next.

- **Modèle** : [badtheorylabs/Tinfield-1-Q4_K_XL-GGUF](https://huggingface.co/badtheorylabs/Tinfield-1-Q4_K_XL-GGUF)
  (révision `ea53c4c6`, six morceaux, 111 Go)
- **Paquet de base** : le paquet du Flash-Next ci-dessus (son brouillon et ses sections d'images sont recopiés dans le
  nouveau paquet)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire, un SSD NVMe rapide

```bat
hf download badtheorylabs/Tinfield-1-Q4_K_XL-GGUF --revision ea53c4c66cff9efdd08c96423838d9a221cca53e --local-dir checkpoints\tinfield
.venv\Scripts\python tools\convert\convert.py --gguf checkpoints\tinfield\tinfield-1-Q4_K_XL-00001-of-00006.gguf --sections-from models\Qwen3.8-FN-UD-Q4_K_XL.basalt --compat-bf16 --name "Tinfield-1 Q4_K_XL" --out models\Tinfield-1-Q4_K_XL.basalt
bin\basalt.exe serve models\Tinfield-1-Q4_K_XL.basalt --gpu 0,1 --kv int8 --mmap-experts --resident-experts --peer-exclusive --vram-reserve-mib 700 --ram-reserve-mib 16384 --port 8080
```

`--compat-bf16` met en BF16, la forme que lit le moteur, les petites matrices que ce GGUF range en Q8_0. Le paquet fini fait
115 250 943 691 octets ; `convert.py --verify` le relit contre le GGUF : chaque tenseur est le même, octet pour octet, sauf
les 483 passés en BF16. `--dry-run` liste les sections qu'il écrirait, et n'écrit rien.

## Mistral 5 Nano, sur deux V100

[Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) est un mélange d'experts : 95 milliards de
paramètres, dont environ 7 milliards actifs pour chaque jeton ; 32 couches d'attention linéaire (DeltaProduct) et 8 couches
d'attention creuse, 28 couches de 512 experts, dont 10 choisis pour chaque jeton, un brouillon MTP dans le paquet, la lecture
d'images, et un contexte jusqu'à 1 048 576 jetons (Mistral 5 Ecosystem Open-Weight License, une licence MIT modifiée : ses conditions
commerciales sont dans le `LICENSE.md` du checkpoint).

- **Paquet** : `Mistral-5-Nano-Preview-MXFP4.basalt`, 59,2 Go : le paquet officiel de Basalt
- **Téléchargement** : [jesdga/Mistral-5-Nano-Basalt](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) · [lien
  direct](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt/resolve/main/Mistral-5-Nano-Preview-MXFP4.basalt) · ou À propos, **Modèles**
- **Il faut** : deux V100 de 32 Go, qui tiennent tous les experts, jusqu'au plus long contexte avec une conversation à la fois ; le moteur et son
  serveur ont pris 6 Go de RAM ici (3,4 avec la lecture des images éteinte). Une seule V100 (`--gpu 0`) écrit presque aussi vite avec 21,6 Gio d'experts en RAM, et lit les demandes
  environ sept fois moins vite

```bat
hf download jesdga/Mistral-5-Nano-Basalt Mistral-5-Nano-Preview-MXFP4.basalt --local-dir models
bin\basalt.exe serve models\Mistral-5-Nano-Preview-MXFP4.basalt --gpu 0,1 --kv fp8 --port 8080
```

Une V100 n'a pas d'instruction pour les formats de ce paquet (MXFP4 et MXFP8) : Lapilli les calcule en fp16 sur les cœurs
tensoriels, et les experts par des produits de nombres entiers pendant qu'il écrit ; une longue demande est lue jusqu'à
8 192 jetons à la fois. L'encodeur d'images tourne en fp16 : sur cinq images, ses lignes sont environ trois fois plus proches
d'une référence en float32 qu'en BF16. La seconde carte tient environ les deux tiers des experts et échange les activations avec
la première par la RAM (l'accès direct entre cartes est coupé par défaut sur une V100). `--gpu-mode tensor` demande des cartes plus
récentes.

## Hy4-flash, sur deux V100

Le mélange d'experts de Tencent : 220 milliards de paramètres, dont 12 milliards actifs, une table Engram lue dans le paquet au
fil de l'écriture, la lecture d'images, et un contexte jusqu'à 1 048 576 jetons (Tencent Hy License 1.0).

- **Paquet** : `Hy4-flash-NVFP4.basalt`, 159 Go : le paquet officiel de Basalt
- **Téléchargement** : [jesdga/Hy4-flash-Basalt](https://huggingface.co/jesdga/Hy4-flash-Basalt) · [lien
  direct](https://huggingface.co/jesdga/Hy4-flash-Basalt/resolve/main/Hy4-flash-NVFP4.basalt)
- **Il faut** : deux V100 de 32 Go, 96 Go de mémoire, un SSD NVMe rapide. Chaque expert doit tenir sur une carte ou en
  mémoire : avec 96 Go, gardez la réserve à 10 Go comme ci-dessous.

```bat
hf download jesdga/Hy4-flash-Basalt Hy4-flash-NVFP4.basalt --local-dir models
bin\basalt.exe serve models\Hy4-flash-NVFP4.basalt --gpu 0,1 --kv fp16 --vram-reserve-mib 856 --ram-reserve-mib 10240 --port 8080
```

Choisissez le contexte dont vous avez besoin : sans la gestion de mémoire virtuelle de CUDA (les V100 de la machine d'essai,
sous Windows, ne l'ont pas), le moteur réserve tout le contexte au départ. Là, 262 144 jetons prennent 3,6 Gio de la première
carte ; 1 048 576 en prennent 14,3, ce qui laisse moins d'experts sur la carte et ralentit l'écriture d'un tiers environ.
