# InfiniteTalk — worker ComfyUI (MASSCONTENT)

Worker GPU pour la vidéo parlante InfiniteTalk Single. L'image Docker contient ComfyUI, quatre custom nodes et SageAttention 2 compilée pour les cartes Ada (L4, L40, 4090) et Blackwell (5090). Les poids (~33 Go) et tous les secrets arrivent au démarrage, par variables d'environnement. Rien de confidentiel n'est écrit dans ce dépôt.

## Architecture

```
boot.sh
  ├─ serveur HTTP :8189   (uniquement /workspace/logs, pas de traversée)
  ├─ setup-prod.sh
  │    ├─ ComfyUI + venv + 4 nodes + SageAttention 2 + huggingface_hub
  │    ├─ 7 modèles Hugging Face (sauf si IT_ENV_ONLY=1)
  │    └─ ComfyUI sur 127.0.0.1:8188
  └─ worker.py
       ├─ claim / progress / complete / terminate  → MASSCONTENT
       └─ generate.py  → graphe InfiniteTalk Single
```

ComfyUI n'écoute jamais sur `0.0.0.0`. Seul le serveur de journaux publie le port `8189`.

Le worker ne appelle ni l'API RunPod, ni AWS. L'identifiant de machine est `RUNPOD_POD_ID` (RunPod) ou `NOVITA_WORKER_NAME` (Novita). L'arrêt de la machine est une requête à MASSCONTENT, qui détient les clés du loueur.

## Image

Deux étages, bases `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel` puis `runtime`.

| Étage | Rôle |
| --- | --- |
| build | `IT_ENV_ONLY=1 scripts/setup-prod.sh`. Clone ComfyUI dans `/workspace/ComfyUI`, venv `/workspace/venv` (`--system-site-packages`), les quatre nodes et leurs requirements, SageAttention **2.2.0** compilée avec `TORCH_CUDA_ARCH_LIST="8.9;12.0"` (pas 9.0 : la v2.2.0 compile son module sm90 pour toutes les cibles et ptxas refuse), `huggingface_hub[cli,hf_xet]>=0.32`. Le build échoue si `import sageattention` ou `import hf_xet` échoue. |
| runtime | Copie `/workspace`, installe `git gcc libc6-dev ffmpeg aria2 wget curl libgl1 libglib2.0-0 libsm6 libxext6 libxrender1`. Le build échoue si `import cv2`, `gcc` ou `Python.h` manque (Triton compile une aide CUDA au premier import de ComfyUI). |

Nodes :

- `kijai/ComfyUI-WanVideoWrapper`
- `kijai/ComfyUI-KJNodes`
- `Kosinkadink/ComfyUI-VideoHelperSuite`
- `Fannovel16/ComfyUI-Frame-Interpolation`

Torch du base image est figé par une contrainte pip, pour ne pas remplacer le build CUDA 12.8.

Le workflow `.github/workflows/build-image.yml` pousse `ghcr.io/henrikandabusiness-jpg/infinitetalk-comfy:latest` quand `Dockerfile` ou `scripts/setup-prod.sh` change, et sur `workflow_dispatch`. Permissions : `packages: write`, `contents: read`. L'authentification GHCR utilise le jeton automatique du workflow, pas un secret du dépôt.

## Démarrage machine

`scripts/boot.sh` est le point d'entrée.

1. Journaux sur le port `8189`, racine `/workspace/logs` seulement.
2. `scripts/setup-prod.sh`. Échec → `POST {MASSCONTENT_BASE_URL}/api/workers/runpod/terminate`.
3. Attente de `http://127.0.0.1:8188/system_stats` pendant **5400 s**. Silence, ou processus ComfyUI mort (`comfyui.pid`) → même `terminate`, tout de suite.
4. `scripts/worker.py`.

`setup-prod.sh` est idempotent. Un fichier de poids est « présent » seulement s'il n'a pas de sidecar `.aria2` **et** s'il dépasse son seuil : aria2c réserve la taille finale dès le début (`aria2c -x16 -s16 -c`). Sinon, repli `huggingface_hub` avec `HF_TOKEN`.

| Dépôt | Fichier distant | Dossier ComfyUI | Seuil |
| --- | --- | --- | --- |
| `Kijai/WanVideo_comfy_fp8_scaled` | `I2V/Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors` | `models/diffusion_models` | 14 Go |
| `Kijai/WanVideo_comfy_fp8_scaled` | `InfiniteTalk/Wan2_1-InfiniteTalk-Single_fp8_e4m3fn_scaled_KJ.safetensors` | `models/diffusion_models/InfiniteTalk` | 1 Go |
| `Kijai/wav2vec2_safetensors` | `wav2vec2-chinese-base_fp16.safetensors` | `models/wav2vec2` | 100 Mo |
| `Kijai/WanVideo_comfy` | `umt5-xxl-enc-bf16.safetensors` | `models/text_encoders` | 5 Go |
| `Kijai/WanVideo_comfy` | `Wan2_1_VAE_bf16.safetensors` | `models/vae` | 100 Mo |
| `Comfy-Org/Wan_2.1_ComfyUI_repackaged` | `split_files/clip_vision/clip_vision_h.safetensors` | `models/clip_vision` | 1 Go |
| `Kijai/WanVideo_comfy` | `Lightx2v/lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors` | `models/loras` | 100 Mo |

Les seuils sont en octets SI (1 Go = 10⁹, 1 Mo = 10⁶).

## Worker

Boucle :

1. `POST /api/workers/runpod/claim` avec l'en-tête `x-pipeline-secret: $WORKER_SECRET`, le corps `{"machineId","freeMemoryBytes"}` (`freeVramBytes` en plus si le GPU répond). `freeMemoryBytes` est `MemAvailable`.
2. Réponse vide (`204`, corps vide, `{}`, `{"job": null}`) → sommeil `POLL_EMPTY_SECONDS` (10 s).
3. Aucun travail depuis `IDLE_EXIT_SECONDS` (600 s) → `POST /api/workers/runpod/terminate`, puis sortie.
4. Un travail fournit l'URL présignée de l'image, l'URL présignée de l'audio, l'URL présignée **PUT** du MP4, `width` 720, `height` 1280.
5. `generate.py`, puis `curl -X PUT` du MP4. Rejeu sur erreur réseau, `408`, `429` et `5xx` : 4 essais, 960 s au plus. Un `4xx` autre (403, 400, …) n'est pas rejoué.
6. `POST /api/workers/runpod/complete` avec `durationMs`, `videoDurationSec` et `error`.
7. Pendant le rendu, un thread envoie `POST /api/workers/runpod/progress` toutes les `HEARTBEAT_SECONDS` (45 s) : images faites / total, rythme (images / seconde), 50 dernières lignes du journal.
8. Après **chaque** travail, réussi ou non : `POST http://127.0.0.1:8188/free` avec `{"unload_models": true, "free_memory": true}`.

Le sous-processus de génération est tué à **7200 s**. 5400 < 7200 : l'attente de ComfyUI reste plus courte que ce délai.

Le PUT n'ajoute pas d'en-tête `Content-Type` : la signature de l'URL présignée resterait invalide.

## Génération

Graphe InfiniteTalk Single (nodes `ComfyUI-WanVideoWrapper`) :

| Réglage | Valeur |
| --- | --- |
| Diffusion | `Wan2_1-I2V-14B-720p_fp8_e4m3fn_scaled_KJ.safetensors` |
| LoRA | `lightx2v` (force 1, non fusionnée : poids fp8 scaled) |
| Pas | 4 |
| Ordonnanceur | `euler` |
| Shift | 3 |
| CFG | 1 (compagnon du LoRA distillé 4 pas) |
| `audio_scale` | 1.0 |
| Attention | `sageattn` sur les compute capabilities compilées (**8.9, 12.0**), sinon `sdpa` |
| Block swap | 20 sur une carte 24 Go, 10 au-dessus |
| Colormatch | `mkl` |
| Prompt | `a person calmly speaking to the camera, talking naturally to a friend, realistic, highly detailed face, sharp` |
| Fenêtre | 81 images, puis +72 (`motion_frame` 9), 25 images/s |
| Audio | silence ffmpeg jusqu'à la fin de fenêtre |

L'attention de troisième génération et la compilation torch ne sont pas branchées.

Interpolation RIFE x2 (25 → 50 images/s, nœud `RIFE_VFI`, `rife47`, multiplicateur 2) seulement si la VRAM libre couvre **3** copies float32 des images du travail, marge **1,6**. Si le moteur tombe pendant cette interpolation, le même travail est rejoué une fois sans elle.

Toutes les 30 s, stdout reçoit `gen PROGRESSION images=<faites>/<total>`. À la fin : `gen DONE in Xs -> <chemin>`.

Sous le plancher physique (moins de 22 Gio de VRAM, donc en dessous d'une carte 24 Go), le travail est refusé tout de suite. La sonde `nvidia-smi` est bornée à 10 s. Une carte 24 Go qui déclare un peu moins de 24 Gio reste acceptée et prend `block_swap` 20.

## Variables d'environnement

| Variable | Rôle | Défaut |
| --- | --- | --- |
| `MASSCONTENT_BASE_URL` | Origine HTTPS du serveur | obligatoire |
| `WORKER_SECRET` | Valeur de `x-pipeline-secret` | obligatoire |
| `RUNPOD_POD_ID` | Identifiant machine RunPod | l'un des deux |
| `NOVITA_WORKER_NAME` | Identifiant machine Novita | l'un des deux |
| `HF_TOKEN` | Repli de téléchargement Hugging Face | optionnel (dépôts publics) |
| `IDLE_EXIT_SECONDS` | Inactivité avant `terminate` | `600` |
| `HEARTBEAT_SECONDS` | Période de `progress` | `45` |
| `POLL_EMPTY_SECONDS` | Sommeil quand `claim` est vide | `10` |
| `WORKSPACE_DIR` | Racine des journaux et des travaux | `/workspace` |
| `IT_ENV_ONLY` | `1` pendant le build Docker : pas de poids | `0` |

## Tests

Sans GPU :

```bash
pip install -r requirements-dev.txt
pytest
bash -n scripts/setup-prod.sh
bash -n scripts/boot.sh
```

`pytest` relance aussi `bash -n`. Couverture locale : fenêtres `81 + 72k`, mémoire et RIFE, rejeu du PUT curl, présence d'un poids face au sidecar `.aria2` et au seuil, parsing de la progression, graphe (réglages fixes, pas de mode d'attention interdit), boucle claim / inactivité / `free`, et absence de secret, de clé RunPod et d'identifiant AWS dans l'arbre.
