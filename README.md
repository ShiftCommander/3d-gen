# Avatar 3D Factory

Pipeline **photo → avatar 3D** (`LHM++` spécialisé humain en 3D Gaussian Splatting `.ply`, ou `Hunyuan3D` en maillage `.glb`), studio de rendu portrait local **70 mm f/2.8** avec décors HDRI, et fiches d'identité vidéo **HeyGen**.

---

## 1. Architecture & choix techniques

- **Moteur spécialisé humain (recommandé pour visages/portraits)** : `LHM++` (`aigc3d/LHM-plusplus`, `LHMPP-700M-PixelShuffle`, 160 000 Gaussiennes 3D `.ply`, 1 vue ou 3 vues `front` / `left` / `back`, pose SMPL-X debout naturelle) — rendu natif dans le Studio 3D local via `@sparkjsdev/spark`.
- **Moteur maillage généraliste (`.glb`)** : `Hunyuan3D-2.1` (3,3B, 1 vue) ou `Hunyuan3D-2mv` (multi-vues `front` / `left` / `back`) + `Hunyuan3D-Paint` 360° + re-projection directe HD (`scripts/reproject_hd_texture.py`) sur GPU NVIDIA cloud gratuit.
- **Pourquoi pas en local sur Mac Apple Silicon ?** Les extensions CUDA (`pointops_cuda`, `diff_gaussian_rasterization`, `simple_knn`, `custom_rasterizer`) requièrent un GPU NVIDIA (`nvcc`). Le Mac gère la validation, le Studio 3D local et le post-traitement Blender optionnel.

---

## 2. Génération 3D sur GPU gratuit (Kaggle)

Deux notebooks idempotents distincts (1 par moteur) sont fournis dans `notebooks/` :

| Moteur | Notebook | Format de sortie | Usage |
|---|---|---|---|
| **LHM++ (humain 3DGS)** | [notebooks/kaggle_lhm_human_avatar.ipynb](notebooks/kaggle_lhm_human_avatar.ipynb) | `.ply` (3D Gaussian Splatting, 1 vue + 3 vues) | Avatars humains fidèles (visage, cheveux, posture SMPL-X) — patch SDPA T4 intégré |
| **Hunyuan3D (maillage GLB)** | [notebooks/kaggle_hunyuan3d_avatar.ipynb](notebooks/kaggle_hunyuan3d_avatar.ipynb) | `.glb` (maillage texturé 100k faces) | Objets ou avatars nécessitant un maillage triangulé `.glb` |

- **Réglages Kaggle** : `Accelerator: GPU T4 x2` (29 Go RAM + 2×15 Go VRAM), `Internet: ON`, choisir `AVATAR_NAME` en cellule 2, **Run All**, puis **couper la session GPU (`Power Off`)** dès le `.zip` téléchargé.

### Contrat du bundle de livraison (`schema_version: 2`)

Chaque exécution produit `<avatar>_lhm_delivery.zip` (ou `<avatar>_hunyuan_delivery.zip`) contenant :
- `manifest.json` (`engine`/`pipeline`, format, variantes, durées)
- `source.png` (photo de référence exacte)
- **LHM++** : `<avatar>_lhm_single.ply`, `<avatar>_lhm_multiview.ply` + planche `qa_lhm_compare.png`
- **Hunyuan3D** : `<avatar>_hunyuan_shape.glb` + `<avatar>_hunyuan_textured.glb`

---

## 3. Studio 3D local & outils CLI

### Visualiser et exporter un portrait (70 mm f/2.8, décors HDRI)

```bash
# Ouvrir directement un bundle .zip (LHM++ .ply ou Hunyuan3D .glb) dans le Studio 3D local
python3 scripts/review_avatar_delivery.py --bundle "outputs/laurent_lhm_delivery.zip" --open

# Ou ouvrir le Studio vide pour glisser-déposer un .zip / .glb / .ply
python3 scripts/review_avatar_delivery.py --open
```

- Vue visiteur plein écran par défaut (intérieurs neufs **Penthouse / Travertin / Attique** avec baie vitrée sur paysage HDRI, cadrages **Portrait / 3/4 / En pied**, 25 FPS max + rendu à la demande `0 %` au repos, export PNG direct de la vue courante).
- Panneau discret **Infos & Studio** (fermé par défaut) pour la photo 2D originale, les réglages optiques (focale, ouverture, mise au point / *Pointer le focus*), le sélecteur de variante (**3 vues / 1 vue** pour LHM++, **Texturé / Shape brut** pour Hunyuan3D) et les détails techniques.

### Validation CLI & nettoyage Blender optionnel

```bash
# Validation stricte d'un bundle .zip (LHM++ 3DGS ou Hunyuan3D GLB) ou dossier
python3 scripts/validate_avatar_outputs.py --bundle "outputs/laurent_lhm_delivery.zip"

# Optionnel : bake PBR double-UV + compression Draco web-ready (requiert Blender dans PATH)
blender -b -P scripts/blender_cleanup_bake.py -- \
  --input-glb /chemin/vers/laurent_hunyuan_textured.glb \
  --out-glb /chemin/vers/laurent_web.glb \
  --tex-dir /chemin/vers/textures \
  --texture-size 2048
```

---

## 4. Cast & identités HeyGen

Portraits de référence disponibles dans `assets/` : `laurent-reference.png`, `isabelle-reference.png`, `beatrice-reference.png`, `thea-reference.png`.

### Laurent
- **Référence** : [assets/laurent-reference.png](assets/laurent-reference.png) · vues multi-angles : `assets/laurent-mv/{front,left,back}.png`
- **Apparence** : homme fin 40e / début 50e, méditerranéen, cheveux bruns poivre et sel légèrement ondulés, barbe courte poivre et sel, athlétique. Blazer en lin beige cintré, chemise bleu marine foncé, pantalon anthracite, mocassins cuir marron, plans d'architecture roulés.
- **Voix** : chaleureuse, posée, assurée — français suisse romand (légère nuance alémanique acceptable), archétype architecte neuchâtelois.
- **HeyGen** :
  - `group_id` : `39d9608e0f954c1097f27452629ca064`
  - `voice_id` : `b32ea9471bb74ee688b75dde1e2ae6d7` (*Henri - Natural*, catalogue)
  - `look` (synchro `2026-06-27`) : `landscape=80ad671ec7c84e0e976831092d346fe0`

### Isabelle
- **Référence** : [assets/isabelle-reference.png](assets/isabelle-reference.png)
- **Apparence** : femme début 40e, méditerranéenne, cheveux châtain foncé mi-longs légèrement ondulés, élancée, puces d'oreilles en perle. Tailleur noir cintré, blouse soie champagne, mocassins noirs, smartphone en main.
- **Voix** : précise, raffinée, accessible — français suisse romand (axe Genève / Valais), archétype associée en immobilier genevoise.
- **HeyGen** :
  - `group_id` : `fee72499a8594c179df61922ddd33ed0`
  - `voice_id` : `64cc0b129ac34e04a521cb4627126923` (*Sylvie - Professional*, catalogue)
  - `look` (synchro `2026-06-27`) : `landscape=255fdb942ee840e1ae41d247f9371936`

### Béatrice & Théa
- **Références** : [assets/beatrice-reference.png](assets/beatrice-reference.png), [assets/thea-reference.png](assets/thea-reference.png) *(fiches HeyGen à compléter lors de leur création)*.

> ⚠️ Les `look_id` HeyGen sont éphémères : toujours les résoudre dynamiquement à l'exécution via `heygen avatar looks list --group-id <GROUP_ID>` plutôt que de les coder en dur.

---

## Licence

MIT — voir [LICENSE](LICENSE).
