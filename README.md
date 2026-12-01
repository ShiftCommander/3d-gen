# Avatar 3D Factory

Pipeline **photo → avatar 3D PBR 4K** (`Tencent Hunyuan 3D · 3DGeneration-V3.1`, 1M triangles, PBR natif), post-traitement 4K ([scripts/enhance_avatar_pbr.py](scripts/enhance_avatar_pbr.py)), studio de rendu architectural local **70 mm f/2.8** en lumière naturelle ([viewer/index.html](viewer/index.html)), et fiches d'identité vidéo **HeyGen**.

---

## 1. Pipeline actif (100 % gratuit, haute fidélité PBR 4K)

1. **Concept A-pose propre** : portrait plein pied sans accessoire encombrant (ex. [assets/laurent-apose-concept.png](assets/laurent-apose-concept.png)), converti en `.jpg` pour l'upload.
2. **Génération 3D haute densité** : `AI Creation` sur `https://hy3d.tencent.ai/` (`3DGeneration-V3.1`, `1m` faces, PBR natif) → export brut `.glb` (`outputs/<avatar>_hy3d_v31_1m_pbr.glb`, 3 cartes PBR 4096×4096).
3. **Post-traitement PBR 4K** (`scripts/enhance_avatar_pbr.py`) :
   - inset UV (gouttières privées ~4,8 px) + Voronoi bleed sur les 3 cartes PBR (`baseColor`, `normal`, `metallicRoughness`),
   - suppression des pics normal-map de tuiles, reconstruction 3D du dos de la veste, égalisation des coutures de manches/poignets et adoucissement des entre-doigts,
   - recalage haute-fréquence du visage HD 1024 px et calibration diélectrique (`metalness = 0` sur peau/tissus).

```bash
python3 scripts/enhance_avatar_pbr.py \
  --glb outputs/laurent_hy3d_v31_1m_pbr.glb \
  --concept assets/laurent-apose-concept.png \
  --out-glb outputs/laurent_hy3d_v31_1m_pbr_hd.glb
```

---

## 2. Studio 3D local (70 mm f/2.8, lumière naturelle)

```bash
# Ouvrir directement un avatar .glb dans le Studio 3D local
python3 scripts/review_avatar_delivery.py --bundle "outputs/laurent_hy3d_v31_1m_pbr_hd.glb" --open

# Ou ouvrir le Studio vide pour glisser-déposer un .glb / .zip
python3 scripts/review_avatar_delivery.py --open
```

- **Vue visiteur plein écran par défaut** : intérieurs architecturaux d'angle (**Penthouse / Travertin / Attique**) à double baie vitrée, éclairage naturel physique aligné sur les fenêtres (PMREM intérieur + `RectAreaLight` de baies + faisceaux solaires doux, aucune lumière artificielle en plein jour), cadrages **Portrait / 3/4 / En pied**, export PNG direct.
- **Performance** : rendu à la demande (`0 %` CPU/GPU au repos) et plafond **25 FPS max** pendant les interactions.
- **Panneau discret `Infos & Studio`** (fermé par défaut) : réglages optiques (focale, ouverture, mise au point / *Pointer le focus*, exposition) et informations techniques.

---

## 3. Cast & identités HeyGen

Portraits de référence disponibles dans `assets/` : `laurent-reference.png`, `laurent-apose-concept.png`, `isabelle-reference.png`, `beatrice-reference.png`, `thea-reference.png`.

### Laurent
- **Références** : [assets/laurent-reference.png](assets/laurent-reference.png) · concept A-pose : [assets/laurent-apose-concept.png](assets/laurent-apose-concept.png)
- **Apparence** : homme fin 40e / début 50e, méditerranéen, cheveux bruns poivre et sel légèrement ondulés, barbe courte poivre et sel, athlétique. Blazer en lin beige cintré, chemise bleu marine foncé, pantalon anthracite, mocassins cuir marron.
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
  - `look` (synchro `2026-06-27`) : `landscape=255fdb942ee840e1ae41d247f3b49736`

### Béatrice & Théa
- **Références** : [assets/beatrice-reference.png](assets/beatrice-reference.png), [assets/thea-reference.png](assets/thea-reference.png) *(fiches HeyGen à compléter lors de leur création)*.

> ⚠️ Les `look_id` HeyGen sont éphémères : toujours les résoudre dynamiquement à l'exécution via `heygen avatar looks list --group-id <GROUP_ID>` plutôt que de les coder en dur.

---

## Licence

MIT — voir [LICENSE](LICENSE).
