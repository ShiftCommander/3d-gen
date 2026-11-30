# Règles du projet (`3d-gen`)

Règles permanentes à respecter sur ce dépôt par tout agent ou contributeur.

## 1. Vérification visuelle obligatoire du viewer 3D
- **Ne jamais pousser ni déclarer terminé un correctif visuel « à l'aveugle »** dans `viewer/index.html` (matériaux, éclairage, sols, cadrages, bokeh, UI) : toute modification visuelle doit être **revérifiée visuellement dans le navigateur après le dernier edit** (et avec 0 erreur console/réseau).
- Conserver impérativement le **rendu à la demande** (`0 %` CPU/GPU au repos) et le plafond **25 FPS max** pendant les interactions.
- L'image 2D originale et les infos techniques restent secondaires et **cachées par défaut** dans le drawer discret `Infos & Studio`.

## 2. Discipline stricte sur les notebooks (dépôt & Kaggle)
- **Ne jamais empiler de notebooks jetables ou de doublons.**
- Dans `notebooks/`, garder **1 seul notebook principal** (`notebooks/kaggle_hunyuan3d_avatar.ipynb`). Un notebook supplémentaire (1 à 2 max) n'est autorisé que pour un usage réellement distinct et **explicitement communiqué dans son nom de fichier** (ex. moteur ou cible différente).
- Sur **Kaggle** :
  - Toujours **réutiliser le notebook existant** (`Hunyuan3D Avatar Factory`) plutôt que d'en créer un nouveau à chaque test.
  - Garder la cellule d'installation **idempotente** pour éviter de tout réinstaller quand la session est déjà chaude.
  - **Arrêter systématiquement toutes les sessions GPU Kaggle** (`0 Active Events`) à la fin des runs.

## 3. Hygiène générale du dépôt
- **Une seule langue : français** pour la documentation, avec un seul `README.md` (pas de fichiers Markdown éparpillés ni de doublons EN/FR).
- **Zéro doublon de fichiers ou d'archives** : dans `outputs/`, ne jamais dupliquer un même bundle `.zip` sous deux noms (1 fichier par variante/run réel, ex. `laurent_mv_hunyuan_delivery.zip`), et vérifier `git ls-files` avant commit pour ne jamais suivre `.DS_Store` ni `outputs/*.zip` dans git.
- Ne jamais proposer, convertir ni conserver d'enregistrements vidéo de sessions navigateur.
