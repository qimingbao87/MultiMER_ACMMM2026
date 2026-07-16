# MultiMER: Open-Vocabulary Multimodal Emotion Recognition with Vocabulary-Aligned LLM Inference

Code for our submission to **MER2026 Track 2** (Open-Vocabulary Multimodal Emotion Recognition), achieving **79.39 EW-F1** and ranking **1st place** on the competition leaderboard.

Submitted to: [MRAC 2026 Workshop @ ACM MM 2026](https://react-ws.github.io/2026/)

## Overview

MultiMER combines:
1. **25-LLM cascade weighted voting** — 10 LoRA fine-tuned Qwen3-Omni variants + 15 commercial API models
2. **NORM\_MAP** — 47-rule vocabulary normalization framework mapping OOV predictions to evaluation-compatible synonyms (+1.92 EW-F1)

### Key Results

| System | Voters | EW-F1 |
|---|---|---|
| LoRA voters only | 10 | 72.84 |
| + Commercial API voters | 25 | 77.47 |
| + NORM\_MAP (47 rules) | 25 | **79.39** |

Best submission: `predictions/best_submission_79.3928_EW-F1.zip`

## Repository Structure

```
├── configs/
│   └── best_config.json         # Full hyperparameters + voter weights
├── predictions/
│   └── best_submission_79.3928_EW-F1.zip  # Official best submission file
├── train/
│   ├── lora_finetune_qwen3omni.py   # LoRA fine-tuning (rank=64, ep2–ep5)
│   └── extract_audio_text.py        # Audio/text feature extraction
├── inference/
│   ├── predict_lora.py              # Local LoRA voter inference
│   ├── predict_track2_openai.py     # GPT-4o Audio voter
│   ├── predict_track2_gemini25flash.py  # Gemini 2.5 Flash voter
│   ├── predict_track2_gemma4audio.py   # Gemma 4 Audio voter
│   ├── predict_track2_glm51_alibaba.py # GLM-5.1 voter (Alibaba API)
│   ├── predict_track2_qwen35omni.py    # Qwen3.5-Omni voter
│   └── predict_track2_qwen3vl32b_dense.py  # Qwen3-VL-32B voter
└── ensemble/
    ├── build_ensemble.py            # Cascade weighted voting + NORM_MAP
    └── eval_internal.py             # Internal EW-F1 evaluation
```

## Setup

```bash
pip install -r requirements.txt
```

Set environment variables:
```bash
export MER2026_DATA_DIR=/path/to/mer2026-dataset
export MER2026_RESULTS_DIR=./results/track2
export MER2026_SUB_DIR=./submissions/final

# API keys for commercial model voters
export OPENAI_API_KEY=...
export GEMINI_API_KEY=...
export ALIBABA_API_KEY=...
```

## Reproducing the Best Result (79.39 EW-F1)

### Step 1: LoRA Fine-tuning (Qwen3-Omni)

```bash
python train/lora_finetune_qwen3omni.py
```

- Base model: `Qwen/Qwen3-Omni`
- LoRA rank=64, alpha=128, target modules: Q/K/V/O projections
- Optimizer: AdamW, lr=1e-4, seed=42
- Retain checkpoints at epoch 2, 3, 4, 5 as distinct voters

### Step 2: Run Inference (All 25 Voters)

```bash
# LoRA voters (local inference)
python inference/predict_lora.py --epoch 2
python inference/predict_lora.py --epoch 3
python inference/predict_lora.py --epoch 4
python inference/predict_lora.py --epoch 5

# Commercial API voters
python inference/predict_track2_openai.py        # GPT-4o Audio
python inference/predict_track2_gemini25flash.py # Gemini 2.5 Flash
python inference/predict_track2_gemma4audio.py   # Gemma 4 Audio
python inference/predict_track2_glm51_alibaba.py # GLM-5.1
python inference/predict_track2_qwen35omni.py    # Qwen3.5-Omni
# ... (see configs/best_config.json for full voter list)
```

### Step 3: Build Ensemble with NORM\_MAP

```bash
python ensemble/build_ensemble.py \
    --suffix best_submission \
    --ratio 0.29 \
    --rank_decay 0.7 \
    --tv_boost 1.2
```

**Hyperparameters** (see Table 8 in paper):

| Parameter | Value | Description |
|---|---|---|
| `--ratio` (τ) | 0.29 | Score threshold = 0.29 × max_score |
| `--rank_decay` (γ) | 0.7 | Position decay: 1/(rank × 0.7 + 1) |
| `--tv_boost` (β) | 1.2 | Vocab boost for training-set words |

## NORM\_MAP Vocabulary Normalization

NORM\_MAP is defined in `ensemble/build_ensemble.py` as the `NORM_MAP` dictionary. Key rule:

```
"neutral" → "calm"  (+1.12 EW-F1)
```

Total: 47 rules, +1.92 EW-F1. Words absent from the MER2026 `format_mapping` table contribute zero EW-F1 regardless of semantic correctness; NORM\_MAP converts these to evaluation-visible synonyms before voting.

## LoRA Model Weights

LoRA checkpoints (epoch 2–5) are available upon request to the MER2026 organizers for reproducibility verification. Each checkpoint is ~4GB (Qwen3-Omni base + LoRA adapters).

## Dataset

The MER2026 dataset is available at: https://huggingface.co/datasets/MERChallenge/MER2026  
Access requires approval from the MER2026 organizers (`merchallenge.contact@gmail.com`).

## Voter Configuration

Full voter list with weights: see `configs/best_config.json`.

25 voters total:
- **10 LoRA voters**: Qwen3-Omni fine-tuned (ep2–ep5, full/human audio variants, worried-only filtered variants)
- **15 API voters**: GPT-4o Audio, Gemini 2.5 Flash, Gemma 4 (26B/31B/Audio), Qwen3-VL-32B, Qwen3.5-Omni, Claude Sonnet 5, GPT-5.5 Video, Qwen3-VL-Plus, Aria (worried-only), OmniFlash, OmniPlus
