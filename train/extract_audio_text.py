"""Extract audio (chinese-hubert-large, mean-pooled) and text (chinese-roberta-wwm-ext-large,
CLS-pooled) features for the target Track2 training samples. Audio is pulled out of the mp4
via ffmpeg into a scratch wav, then discarded.
"""
import json
import os
import subprocess
import argparse

import numpy as np
import pandas as pd
import torch
import torchaudio
from transformers import AutoModel, AutoTokenizer, Wav2Vec2FeatureExtractor

HERE = "./track2/train_extract"
VIDEO_ROOT = "/path/to/mer2026-dataset-process/video"
DATA_DIR = "/path/to/mer2026-dataset"
AUDIO_OUT = "/path/to/mer2026-dataset-process/features/chinese-hubert-large-UTT"
TEXT_OUT = "/path/to/mer2026-dataset-process/features/chinese-roberta-wwm-ext-large-UTT"
SCRATCH_WAV = "/tmp/claude-1022/-data-qbao775-ACMMM2026/de0dfce3-ebd6-4d10-8770-fe5945e207bf/scratchpad/track2_train_audio"
os.makedirs(AUDIO_OUT, exist_ok=True)
os.makedirs(TEXT_OUT, exist_ok=True)
os.makedirs(SCRATCH_WAV, exist_ok=True)


def extract_wav(video_path, wav_path):
    cmd = ["ffmpeg", "-y", "-i", video_path, "-ac", "1", "-ar", "16000", "-vn", wav_path, "-loglevel", "error"]
    subprocess.run(cmd, check=True, timeout=60)


def main(gpu, shard, n_shards):
    with open(f"{HERE}/target_names.json") as f:
        target_names = json.load(f)
    with open(f"{HERE}/name2source.json") as f:
        name2source = json.load(f)
    target_names = [n for i, n in enumerate(sorted(target_names)) if i % n_shards == shard]

    sub = pd.read_csv(f"{DATA_DIR}/subtitle_chieng.csv").set_index("name")

    device = torch.device(f"cuda:{gpu}")

    audio_extractor = Wav2Vec2FeatureExtractor.from_pretrained("TencentGameMate/chinese-hubert-large")
    audio_model = AutoModel.from_pretrained("TencentGameMate/chinese-hubert-large").to(device).eval()

    text_tok = AutoTokenizer.from_pretrained("hfl/chinese-roberta-wwm-ext-large")
    text_model = AutoModel.from_pretrained("hfl/chinese-roberta-wwm-ext-large").to(device).eval()

    done_a, done_t, failed = 0, 0, 0
    for i, name in enumerate(target_names):
        src = name2source[name]
        video_path = f"{VIDEO_ROOT}/track2_train_{src}/video/{name}.mp4"

        a_out = f"{AUDIO_OUT}/{name}.npy"
        if not os.path.exists(a_out):
            wav_path = f"{SCRATCH_WAV}/{name}.wav"
            try:
                if not os.path.exists(wav_path):
                    extract_wav(video_path, wav_path)
                wav, sr = torchaudio.load(wav_path)
                wav = wav.mean(dim=0)  # mono
                inputs = audio_extractor(wav.numpy(), sampling_rate=16000, return_tensors="pt").to(device)
                with torch.no_grad():
                    out = audio_model(**inputs).last_hidden_state  # (1, T, 1024)
                vec = out.mean(dim=1).squeeze(0).cpu().numpy().astype(np.float32)
                np.save(a_out, vec)
                done_a += 1
                os.remove(wav_path)
            except Exception as e:
                failed += 1
                print(f"audio fail {name}: {e}", flush=True)

        t_out = f"{TEXT_OUT}/{name}.npy"
        if not os.path.exists(t_out):
            text = str(sub.loc[name, "chinese"]) if name in sub.index else ""
            if text and text != "nan":
                inputs = text_tok(text[:512], return_tensors="pt", truncation=True, max_length=512).to(device)
                with torch.no_grad():
                    out = text_model(**inputs).last_hidden_state
                vec = out[:, 0, :].squeeze(0).cpu().numpy().astype(np.float32)  # CLS token
                np.save(t_out, vec)
                done_t += 1

        if (i + 1) % 200 == 0:
            print(f"[shard {shard}] {i+1}/{len(target_names)} audio={done_a} text={done_t} failed={failed}", flush=True)

    print(f"[shard {shard}] FINISHED. audio={done_a} text={done_t} failed={failed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n_shards", type=int, default=1)
    args = p.parse_args()
    main(args.gpu, args.shard, args.n_shards)
