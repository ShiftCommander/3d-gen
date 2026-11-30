# Avatar 3D Factory

Pipeline **photo → avatar 3D texturé** (`Hunyuan3D`), studio de rendu portrait local **70 mm f/2.8** avec décors HDRI, et fiches d'identité vidéo **HeyGen**.

---

## 1. Architecture & choix techniques

- **Moteur 3D** : `Hunyuan3D-2.1` (3,3B, 1 vue) ou `Hunyuan3D-2mv` (multi-vues `front` / `left` / `back`) + `Hunyuan3D-Paint` 360° + re-projection directe HD (`scripts/reproject_hd_texture.py`) sur GPU NVIDIA cloud gratuit.
- **Pourquoi pas en local sur Mac Apple Silicon ?** `Hunyuan3D-Paint` compile une extension C++/CUDA (`custom_rasterizer` via `nvcc`) et la passe complète dépasse 16 Go de mémoire unifiée. Le Mac gère uniquement la validation, le Studio 3D local et le post-traitement Blender.
- **Montée en qualité** : `Hunyuan3D-2.1` (PBR complet, dernière version open-source) sur GPU NVIDIA ≥ 24 Go VRAM (ou Kaggle T4 x2 / GPU serverless type Modal, fal.ai, Replicate).

---

## 2. Génération 3D sur GPU gratuit

Deux notebooks unifiés sont fournis (téléchargement automatique du portrait depuis `assets/`, nettoyage & réduction de faces avant texturing, empaquetage `.zip`, échec volontaire si `texture_status != PASS`) :

| Plateforme | Notebook | Réglages recommandés |
|---|---|---|
| **Kaggle** *(recommandé — 29 Go RAM + 2×15 Go VRAM)* | [notebooks/kaggle_hunyuan3d_avatar.ipynb](notebooks/kaggle_hunyuan3d_avatar.ipynb) | `Accelerator: GPU T4 x2`, `Internet: ON`, choisir `AVATAR_NAME` en cellule 2, **Run All** |
| **Google Colab** | [notebooks/colab_hunyuan3d_avatar.ipynb](notebooks/colab_hunyuan3d_avatar.ipynb) | `Exécution > GPU T4`, choisir `AVATAR_NAME` en cellule 2, **Tout exécuter** |

### Contrat du bundle de livraison (`schema_version: "2.0"`)

Chaque exécution produit `<avatar>_hunyuan_delivery.zip` contenant :
- `manifest.json` (`pipeline`, `runtime`, `avatar_name`, `seed`, `texture_status`, faces, durée)
- `source.png` (photo de référence exacte)
- `<avatar>_hunyuan_shape.glb` (maillage brut nettoyé)
- `<avatar>_hunyuan_textured.glb` (GLB texturé si `texture_status == "PASS"`)

---

## 3. Studio 3D local & outils CLI

### Visualiser et exporter un portrait (70 mm f/2.8, décors HDRI)

```bash
# Ouvrir directement un bundle .zip dans le Studio 3D local
python3 scripts/review_avatar_delivery.py --bundle "outputs/laurent_hunyuan_delivery.zip" --open

# Ou ouvrir le Studio vide pour glisser-déposer un .zip / .glb
python3 scripts/review_avatar_delivery.py --open
```

- Vue visiteur plein écran par défaut (intérieurs neufs **Penthouse / Travertin / Attique** avec baie vitrée sur paysage HDRI, cadrages **Portrait / 3/4 / En pied**, 25 FPS max + rendu à la demande, export PNG direct de la vue courante).
- Panneau discret **Infos & Studio** (fermé par défaut) pour la photo 2D originale, les réglages optiques (focale, ouverture, rotation décor, mise au point / *Pointer le focus*), le toggle **Texturé / Shape brut** et les détails techniques.

### Validation CLI & nettoyage Blender optionnel

```bash
# Validation stricte d'un bundle .zip ou dossier
python3 scripts/validate_avatar_outputs.py --bundle "outputs/laurent_hunyuan_delivery.zip"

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
