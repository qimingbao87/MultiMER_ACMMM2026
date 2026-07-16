# MultiMER: Open-Vocabulary Multimodal Emotion Recognition with Vocabulary-Aligned LLM Inference

Code for our submission to **MER2026 Track 2** (Open-Vocabulary Multimodal Emotion Recognition), achieving **79.39 EW-F1** and ranking **1st place** on the competition leaderboard.

## Overview

MultiMER combines:
1. **25-LLM cascade weighted voting** — 10 LoRA fine-tuned Qwen3-Omni variants + 15 commercial API models
2. **NORM\_MAP** — a vocabulary normalization framework mapping OOV predictions to evaluation-compatible synonyms (+1.92 EW-F1)

## Repository Structure

```
├── train/
│   ├── lora_finetune_qwen3omni.py   # LoRA fine-tuning (rank=64, ep2–ep5)
│   └── extract_audio_text.py        # Audio/text feature extraction
├── inference/
│   ├── predict_lora.py              # Local LoRA voter inference
│   ├── predict_track2_openai.py     # GPT-4o voter
│   ├── predict_track2_gemini25flash.py  # Gemini 2.5 Flash voter
│   ├── predict_track2_gemma4audio.py   # Gemma4 Audio voter
│   ├── predict_track2_glm51_alibaba.py # GLM-5.1 voter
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

Set environment variables for data paths and API keys:
```bash
export MER2026_DATA_DIR=/path/to/mer2026-dataset
export MER2026_RESULTS_DIR=./results/track2
export MER2026_SUB_DIR=./submissions/final

# API keys (for commercial model voters)
export OPENAI_API_KEY=...
export GEMINI_API_KEY=...
```

## Usage

### Step 1: LoRA Fine-tuning

```bash
python train/lora_finetune_qwen3omni.py
```

Trains Qwen3-Omni with LoRA (rank=64, lr=1e-4, AdamW) for 5 epochs on MER2026 training data. Each checkpoint (ep2–ep5) is retained as a distinct voter.

### Step 2: Run Inference (all voters)

```bash
# LoRA voters
python inference/predict_lora.py --epoch 2
python inference/predict_lora.py --epoch 3
# ... ep4, ep5

# Commercial API voters
python inference/predict_track2_openai.py
python inference/predict_track2_gemini25flash.py
python inference/predict_track2_gemma4audio.py
# ... other voters
```

### Step 3: Build Ensemble with NORM\_MAP

```bash
python ensemble/build_ensemble.py
```

Applies NORM\_MAP normalization (47 rules) and cascade weighted voting to produce the final submission.

## NORM\_MAP

The core vocabulary normalization framework is defined in `ensemble/build_ensemble.py` as the `NORM_MAP` dictionary. Key rules include:

| Source word | Target | EW-F1 gain |
|---|---|---|
| neutral | calm | +1.12 |
| composed | calm | +0.18 |
| attentive | calm | +0.11 |
| ... | ... | ... |

Total: 47 rules, +1.92 EW-F1.

## Dataset

The MER2026 dataset is available at: https://huggingface.co/datasets/MERChallenge/MER2026

Access requires approval from the MER2026 organizers.

## Results

| System | EW-F1 |
|---|---|
| LoRA voters only | 72.84 |
| + Commercial API voters | 77.47 |
| + NORM\_MAP (47 rules) | **79.39** |
