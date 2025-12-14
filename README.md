# Reconnaissance automatique de plaques d’immatriculation (ANPR)

Ce dépôt contient un pipeline complet pour la détection et la lecture (OCR)
Automatique des plaques d’immatriculation.

Cette version inclut :
- Détection de plaques avec YOLOv8 (Ultralytics).
- Génération de données synthétiques de plaques.
- OCR basé sur un modèle CRNN entraîné avec CTC.
- Script d’inférence OCR autonome.
- API FastAPI pour l’inférence end-to-end (détection + OCR) sur image et vidéo.

## 1. Installation (rappel)

```bash
pip install -r requirements.txt
```

## 2. Génération de données synthétiques

```bash
python scripts/generate_synthetic_plates.py \
    --output-root data/synth \
    --num-images 1000 \
    --img-width 640 --img-height 480 \
    --lang MA
```

Cela crée :
- `data/synth/images/`
- `data/synth/labels/`
- `data/synth/meta.csv` (avec `image,label_file,plate_text`).

## 3. Entraînement détection YOLOv8

Voir le notebook :

- `notebooks/02_train_yolov8.ipynb`

Commandes typiques (CLI Ultralytics) :

```bash
yolo detect train \
    data=data/dataset.yaml \
    model=yolov8n.pt \
    epochs=50 \
    imgsz=640 \
    batch=16 \
    project=results/detection \
    name=yolov8n_lp
```

Mettre ensuite à jour `DEFAULT_YOLO_WEIGHTS` dans `app.py` si besoin.

## 4. Entraînement OCR (CRNN + CTC)

Script principal : `src/train_ocr.py`.

Exemple minimal (CPU ou GPU auto) :

```bash
python src/train_ocr.py \
    --data-dir data/synth \
    --epochs 3 \
    --batch-size 32 \
    --img-h 32 \
    --lr 1e-3 \
    --output-dir results/ocr
```

Ce script :
- lit `data/synth/meta.csv` (colonnes `image, plate_text`),
- crée un split train/val interne,
- entraîne un CRNN avec CTC,
- sauvegarde :
  - `results/ocr/best.pt`
  - `results/ocr/charset.json`
  - `results/ocr/train_config.yaml`
  - `results/ocr/metrics.json`
  - `results/ocr/loss_curves.png` (courbes de loss)

Test rapide sur une image unique :

```bash
python src/train_ocr.py \
    --data-dir data/synth \
    --output-dir results/ocr \
    --test-single data/synth/images/synth_000000.jpg
```

## 5. Inférence OCR autonome

Script : `src/infer_ocr.py`.

Exemple d’inférence batch :

```bash
python src/infer_ocr.py \
    --source data/synth/images \
    --weights results/ocr/best.pt \
    --output-csv inference_results.csv
```

Ce script :
- charge le modèle OCR dans `results/ocr/`,
- parcourt récursivement les images dans `--source`,
- produit `inference_results.csv` avec colonnes :
  - `image`
  - `pred_text`
  - `confidence`
  - `char_probs` (liste JSON des probabilités par pas de temps)

## 6. API FastAPI (détection + OCR)

Fichier : `app.py`.

Configuration importante :
- `DEFAULT_YOLO_WEIGHTS` : chemin vers les poids YOLOv8.
- `DEFAULT_OCR_MODEL_DIR` : par défaut `results/ocr`.
- `OCR_CONFIDENCE_THRESHOLD` : seuil de confiance OCR (0.45 par défaut).

Lancer le serveur :

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Endpoints principaux :

- `GET /`  
  Retourne : état du modèle YOLO (chargé ou non), chemin des poids.

- `GET /ocr_model/status`  
  Retourne l’état du modèle OCR :
  - `loaded`
  - `model_path`
  - `charset`
  - `trained_epochs`
  - `best_cer`, `best_wer`, `best_exact_match`

- `POST /predict`  
  Entrée : image (multipart/form-data).  
  Sortie : JSON avec :
  - `num_detections`
  - `detections[]` :
    - `bbox` (x_min, y_min, x_max, y_max)
    - `det_confidence` (confiance YOLO)
    - `ocr_confidence`
    - `plate_text_raw` (texte brut OCR)
    - `plate_text` (texte post-traité ou `null` si confiance < seuil)

- `POST /predict_video`  
  Entrée : vidéo.  
  Sortie : résumés par frame (même structure de détections).

## 7. Tests rapides OCR (smoke test)

Un test simple est fourni dans `tests/test_ocr_smoke.py` (voir fichier).  
Il charge le modèle OCR depuis `results/ocr` et prédit sur quelques
images (si présentes) sans lever d’exception.

Exécution manuelle :

```bash
python tests/test_ocr_smoke.py
```

Adaptez les chemins (`data/synth/...`, `results/ocr/...`) selon votre
organisation réelle des données.

## 8. Baseline OCR et analyse critique

L’OCR actuel est un **CRNN baseline** entraîné sur le dataset
**synthétique** généré par `scripts/generate_synthetic_plates.py`.  
Après un entraînement de référence (25 epochs sur `data/synth`), les
métriques observées dans `results/ocr/metrics.json` restent modestes :
- `val_cer` ≈ 0.87 (donc erreur de caractère encore élevée).
- `val_wer` et `val_exact` restent à des niveaux nuls.

Ce comportement s’explique principalement par :
- **Dataset synthétique simplifié** :
  - police limitée, bruit et variations contrôlés,
  - pas (ou peu) de diversité réelle (angles extrêmes, saletés,
    occlusions, caméras diverses, etc.).
- **Modèle CRNN minimaliste** : architecture volontairement simple,
  utilisée ici comme **baseline pédagogique** plutôt que comme
  système de production optimisé.
- **Objectif du projet** : démonstration end-to-end (YOLO + OCR + API),
  avec instrumentation complète (métriques, CSV, endpoints) plutôt
  qu’optimisation fine des scores OCR.

Dans cette version du projet, l’état suivant est considéré comme la
**baseline officielle gelée** pour l’OCR :
- `results/ocr/best.pt`
- `results/ocr/metrics.json`
- `inference_results.csv`

Ils servent de point de départ pour l’analyse critique et la
présentation académique ; aucun nouvel entraînement, ni changement
d’architecture (TrOCR, variantes CRNN, etc.) n’est appliqué dans
cette version.
