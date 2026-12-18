# Outils d'écoute et d'annotation

Deux outils pour travailler à l'oreille et à l'œil sur des enregistrements, avec un spectrogramme :

| Outil | À quoi il sert |
|---|---|
| **`review_detections.py`** | Vérifier des détections BirdNET : oui / non / incertain, un commentaire, et une bibliothèque de sons découpés |
| **`annotator.py`** | Annoter des enregistrements avec vos propres catégories |

Tout se passe sur votre ordinateur : les outils ne se connectent jamais à internet.

## Installer

Il faut Python 3.10 ou plus récent.

**1. Récupérer les outils.** Avec git :

```bash
git clone git@github.com:Dvd-Luc/birdnet_listening_tools.git
cd birdnet_listening_tools
```

Sans git : bouton vert **Code** sur la page GitHub, puis **Download ZIP**. Décompressez le fichier et ouvrez un terminal dans ce dossier.

**2. Installer ce qu'il faut.**

Linux (Ubuntu, Debian) :

```bash
sudo apt install python3-venv python3-tk libportaudio2
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell ; Python vient de [python.org](https://www.python.org/downloads/)) :

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Mac (Python de [python.org](https://www.python.org/downloads/), qui contient Tkinter) :

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Les fois suivantes, seule la ligne `activate` est à refaire avant de lancer un outil.

> Les outils ont été testés sous Linux. Windows et Mac devraient fonctionner, mais n'ont pas encore été essayés : dites-nous ce qui coince.

## Essayer tout de suite

Deux enregistrements de bécassine des marais sont fournis, avec les détections de BirdNET (certaines sont fausses) :

```bash
python review_detections.py --config config/review_example.yaml
python annotator.py --config config/annotator_example.yaml
```

Les résultats vont dans le dossier `results/`, que vous pouvez supprimer.

## Vérifier des détections BirdNET

```bash
python review_detections.py
```

### 1. La fenêtre de départ

| Champ | Ce qu'il faut donner |
|---|---|
| **Detections (CSV)** | Le tableau des détections, une ligne par détection. Si une colonne n'est pas reconnue, l'outil demande laquelle c'est |
| **Audio folder** | Le dossier des extraits ou des enregistrements entiers (sous-dossiers compris) |
| **Original recordings** | Facultatif : le disque des enregistrements d'origine, pour les détections sans extrait |
| **Results folder** | Où écrire les résultats |
| **Species** | Facultatif : une ou plusieurs espèces (Ctrl + clic). Aucune sélection = toutes |
| **Your name** | Écrit à côté de chaque réponse |
| **Show BirdNET's score** | Décochez pour ne voir le score qu'après avoir répondu |

**Start** s'active quand tout est prêt ; sinon, la fenêtre dit ce qui manque. Vos choix sont gardés pour la fois suivante.

**Le nom des extraits compte** : `<enregistrement>_<seconde où l'extrait commence>.wav`. Par exemple, `00042_20260401_210000_1028.wav` commence à la 1028<sup>e</sup> seconde de l'enregistrement `00042_20260401_210000`. L'outil place ainsi la détection au bon endroit, même si l'extrait est plus court que les autres. Si vous n'avez pas d'extraits, donnez les enregistrements entiers : l'outil lit lui-même la minute autour de la détection.

### 2. La fenêtre de vérification

La détection est entre les deux lignes bleues, au centre d'une vue de 10 secondes.

| Pour | Faites |
|---|---|
| Répondre | Boutons **Yes / No / Uncertain**, ou touches **y**, **n**, **u**. La détection suivante s'ouvre |
| Écouter | **Espace** : la détection (ou le son sélectionné) ; **v** : la partie visible |
| Zoomer dans le temps | Molette, ou deux doigts de haut en bas sur le pavé tactile ; flèches **haut** / **bas** |
| Se déplacer dans le temps | **Maj** + le même geste ; flèches **gauche** / **droite**, ou barre sous le spectrogramme |
| Zoomer en fréquence | **Ctrl** + le même geste, ou le même geste sur les chiffres des kHz ; **Ctrl** + flèches **haut** / **bas**. La barre à droite monte et descend |
| Tout retrouver | **Back to the detection** : la vue du départ |
| Lire un temps, une fréquence | Passer la souris sur le spectrogramme : les valeurs s'affichent dessous, à droite |
| Changer la résolution | **FFT window** : grande = fréquences plus fines, petite = temps plus fin. La résolution obtenue est affichée à côté |
| Changer les couleurs | **colours** : six échelles, dont deux en gris (« grey on white » = gris sur fond blanc) ; **contrast** règle le contraste |
| Sélectionner un son | Glisser sur le spectrogramme, autant de fois que nécessaire |
| Corriger une sélection | Cliquer dessus, puis glisser un bord, changer l'espèce, ou **Suppr** |
| Nommer un son | Il prend l'espèce de BirdNET ; changez-la dans la liste si c'est un autre oiseau. Après un **No**, l'outil vous le rappelle |
| Accorder la barre et le son | Si la barre est en avance (casque Bluetooth), augmenter **bar delay (ms)**, par exemple 200 |
| Commenter | Écrire dans **Comment**, puis **Entrée** pour retrouver les raccourcis |
| Revenir en arrière | **Previous** ou **b** ; la réponse peut être changée |

Si un fichier `<extrait>_BirdNet.txt` est à côté de l'extrait, les autres détections de BirdNET dans la même minute sont affichées par une ligne grise et leur nom, en haut. Elles ne servent qu'au contexte : la réponse porte sur la détection entre les lignes bleues. La case **other BirdNET detections** les cache.

**Tout est enregistré à chaque réponse.** Vous pouvez fermer quand vous voulez et relancer : vous reprenez où vous en étiez.

### 3. Les résultats

| Fichier | Contenu |
|---|---|
| `<tableau>_reviewed.csv` | Votre tableau, mêmes colonnes et même séparateur, avec en plus `review`, `comment`, `reviewer` et `reviewed_at` |
| `library/<espèce>/…wav` | Les sons sélectionnés, coupés sans aucune transformation |
| `library/selections.csv` | Une ligne par son : fichier, espèce, début et fin dans l'enregistrement, date et heure, et les colonnes de la détection |

Votre tableau de départ n'est jamais modifié. Les détections sans audio restent dans le résultat, sans réponse.

**À savoir**
- N'ouvrez pas les résultats dans Excel pendant la vérification : sous Windows, Excel bloque le fichier. L'outil vous prévient et rien n'est perdu.
- Pour un deuxième avis sur les mêmes détections, choisissez un autre dossier de résultats.
- Pour estimer la précision de BirdNET, mieux vaut cacher le score : il influence la réponse.

### Sans la fenêtre de départ

```bash
python review_detections.py --csv tableau.csv --audio extraits --out resultats --reviewer "Anne"
python review_detections.py --config config/mon_projet_local.yaml --species "Water Rail" --n 50
python review_detections.py --config config/mon_projet_local.yaml --status     # avancement par espèce
python review_detections.py --help                                             # toutes les options
```

Tous les réglages sont expliqués dans [config/review_example.yaml](config/review_example.yaml).

## Annoter des enregistrements

Copiez [config/annotator_example.yaml](config/annotator_example.yaml), indiquez vos dossiers et vos catégories (10 au plus), puis :

```bash
python annotator.py --config config/mon_annotation_local.yaml --list     # ce qui sera ouvert
python annotator.py --config config/mon_annotation_local.yaml            # annoter
python annotator.py --config config/mon_annotation_local.yaml --status   # avancement
```

Glissez sur un son, puis appuyez sur la touche de sa catégorie (**1**, **2**…). **Espace** : écouter ; **s** : enregistrer et passer au suivant ; **x** : « aucun son » ; **b** : revenir. Les étiquettes s'ouvrent aussi dans Audacity.

## Vos données restent chez vous

Ne mettez jamais de données dans ce dépôt. Git ignore ici tous les tableaux et tous les sons, sauf les deux exemples, ainsi que les réglages dont le nom finit par `_local.yaml`. Un test le vérifie.

## Pour modifier les outils

| Fichier | Rôle |
|---|---|
| `detections.py` | Lecture du tableau, recherche de l'audio, enregistrement des résultats (sans fenêtre) |
| `windows.py` | Les deux fenêtres de vérification |
| `common.py` | Spectrogramme, lecture des étiquettes, écoute |

Tests : `pip install pytest ruff`, puis `pytest` et `ruff check .`.

## Crédits des exemples

- [XC792404](https://xeno-canto.org/792404), Harald Pfleger, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- [XC465999](https://xeno-canto.org/465999), Bodo Sonnenburg, [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)

Détections calculées avec [BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer) 2.4.0 (modèle V2.4).
