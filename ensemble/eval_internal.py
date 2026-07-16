"""
Track2 Internal Test Set Evaluator
===================================
Purpose: Reliable local evaluation that tracks leaderboard closely.

Key design decisions:
  - Uses the 300-sample holdout from track2_train_human.csv (never in training)
  - Computes the SAME wheel-F1 as the official MER2026 scorer
  - Also generates the ensemble prediction and evaluates it
  - Reports per-model and ensemble scores for diagnostics

Usage:
  python eval_internal.py                   # evaluate all models found in pseudo_val/
  python eval_internal.py --csv my.csv      # evaluate a pre-built CSV on holdout names
"""
import argparse, json, os, re
import numpy as np
import pandas as pd
from collections import Counter, defaultdict

DATA_DIR  = "/data/qbao775/ACMMM2026/dataset/mer2026-dataset"
VAL_DIR   = "/data/qbao775/ACMMM2026/track2/pseudo_val"
WHEEL_NPZ = "/data/qbao775/ACMMM2026/MERTools/MER2026/MER2026_Track2/emotion_wheel/wheel_mapping.npz"

# ── Official wheel-F1 scorer (mirrors MER2026_Track2/evaluation.py) ───────────
def load_wheel():
    d = np.load(WHEEL_NPZ, allow_pickle=True)
    fmt_map  = d["format_mapping"].tolist()   # word → [canonical, ...]
    raw_map  = d["raw_mapping"].tolist()       # canonical → [raw, ...]
    wm_whole = d["wheel_map_whole"].tolist()   # wheel_name → {level1: {raw→L1cat}}
    schemes  = [wm_whole[k]["level1"] for k in sorted(wm_whole)]
    return fmt_map, raw_map, schemes

FMT_MAP, RAW_MAP, SCHEMES = load_wheel()

def _backward(label, wheel_map):
    """Map a predicted word to a wheel L1 category, or '' if unmappable."""
    if label not in FMT_MAP:
        return ""
    for fmt in FMT_MAP[label]:
        for raw in RAW_MAP.get(fmt, [fmt]):
            if raw in wheel_map:
                return wheel_map[raw]
    return ""

def wheel_f1_single(pred_words, gt_words):
    """Compute EW-F1 for one sample across all 5 wheels."""
    fs = []
    for wm in SCHEMES:
        gt_cats  = set(c for w in gt_words  if (c := _backward(w, wm)))
        pred_cats = set(c for w in pred_words if (c := _backward(w, wm)))
        if not gt_cats:
            continue
        if not pred_cats:
            fs.append(0.0)
            continue
        inter = len(gt_cats & pred_cats)
        p = inter / len(pred_cats)
        r = inter / len(gt_cats)
        fs.append(2 * p * r / (p + r) if (p + r) else 0.0)
    return np.mean(fs) if fs else None

def eval_predictions(pred_dict, gt_dict):
    """
    pred_dict: {name: "word1,word2,..."}
    gt_dict:   {name: "word1,word2,..."}
    Returns mean wheel-F1 (0-100 scale).
    """
    f1s = []
    for name, gt_str in gt_dict.items():
        gt_words   = [w.strip().lower() for w in str(gt_str).split(",") if w.strip()]
        pred_str   = pred_dict.get(name, "")
        pred_words = [w.strip().lower() for w in str(pred_str).split(",") if w.strip()]
        f1 = wheel_f1_single(pred_words, gt_words)
        if f1 is not None:
            f1s.append(f1)
    return np.mean(f1s) * 100 if f1s else 0.0

# ── Normalization (mirrors build_ensemble_v3.py) ──────────────────────────────
NORM_MAP = {
    "anger": "angry", "furious": "angry", "infuriated": "angry",
    "irate": "angry", "outraged": "angry", "enraged": "angry",
    "sadness": "sad", "sorrow": "sad", "sorrowful": "sad",
    "anxiety": "anxious", "fearful": "fearful", "fear": "fearful",
    "afraid": "fearful", "terrified": "terrified", "terror": "terrified",
    "surprised": "surprised", "astonished": "astonished",
    "astonishment": "astonished", "shocked": "shocked", "shock": "shocked",
    "disgust": "disgusted", "disgusting": "disgusted",
    "contempt": "contemptuous",
    "happy": "happy", "happiness": "happy", "joyful": "joyful",
    "joy": "joyful", "elated": "elated", "ecstatic": "ecstatic",
    "calm": "calm", "peaceful": "peaceful", "serene": "serene",
    "guilty": "guilty", "guilt": "guilty", "remorseful": "remorseful",
    "remorse": "remorseful", "ashamed": "ashamed", "shame": "ashamed",
    "confused": "confused", "confusion": "confused",
    "jealous": "jealous", "jealousy": "jealous", "envious": "envious",
    "hopeful": "hopeful", "hope": "hopeful", "proud": "proud", "pride": "proud",
    "disappointed": "disappointed", "disappointment": "disappointed",
    "relieved": "relieved", "relief": "relieved",
    "sadness": "sad", "grief": "grief", "grieving": "grief",
}
ERROR_PHRASES = {"credit balance is too low", "error", "api error", "rate limit",
                 "i cannot", "i can't", "sorry", "unable to", "apologies"}

def normalize(word):
    w = word.strip().lower()
    if ' ' in w: return None
    w = re.sub(r'[^a-z_-]', '', w).replace('-', '_')
    if len(w) < 2 or len(w) > 20: return None
    return NORM_MAP.get(w, w)

def parse_emotions(text):
    text = str(text).strip().lower()
    for ep in ERROR_PHRASES:
        if ep in text: return []
    return [w for w in [normalize(t) for t in text.split(",")] if w]

# ── Ensemble (same logic as v3) ───────────────────────────────────────────────
def build_local_ensemble(model_preds, weights, top_k=5):
    """
    model_preds: [(suffix, {name: prediction_str}), ...]
    weights:     {suffix: float}
    Returns:     {name: "w1,w2,..."}
    """
    all_names = set()
    for _, preds in model_preds:
        all_names.update(preds.keys())

    # Load training vocab for bonus
    try:
        df_tv = pd.read_csv(f"{DATA_DIR}/track2_train_human.csv")
        tv = Counter()
        for row in df_tv["openset"]:
            for w in str(row).split(","):
                w = w.strip().lower()
                if w: tv[NORM_MAP.get(w, w)] += 1
    except Exception:
        tv = Counter()

    results = {}
    for name in all_names:
        word_scores = defaultdict(float)
        for suffix, preds in model_preds:
            if name not in preds: continue
            w = weights.get(suffix, 1.0)
            emotions = parse_emotions(preds[name])
            for rank, word in enumerate(emotions[:8]):
                pos_w = 1.0 / (rank * 0.5 + 1)
                tv_boost = 1.2 if tv.get(word, 0) > 5 else 1.0
                word_scores[word] += w * pos_w * tv_boost
        if word_scores:
            results[name] = ",".join(sorted(word_scores, key=word_scores.__getitem__, reverse=True)[:top_k])
        else:
            results[name] = "neutral"
    return results

# ── Load holdout predictions ───────────────────────────────────────────────────
def load_holdout_preds(suffix):
    path = f"{VAL_DIR}/holdout_predictions_{suffix}.jsonl"
    if not os.path.exists(path): return None
    preds = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            pred = r.get("prediction") or r.get("openset") or ""
            preds[r["name"]] = pred
    return preds

def load_csv_preds(csv_path, name_col="name", pred_col="openset"):
    df = pd.read_csv(csv_path)
    return dict(zip(df[name_col], df[pred_col].fillna("").astype(str)))

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=None, help="Evaluate a pre-built CSV against holdout GT")
    p.add_argument("--show_calibration", action="store_true",
                   help="Print leaderboard vs local comparison table")
    args = p.parse_args()

    # Ground truth
    split = pd.read_csv(f"{VAL_DIR}/holdout_split.csv")
    holdout_names = set(split[split.is_holdout]["name"])
    df_gt = pd.read_csv(f"{DATA_DIR}/track2_train_human.csv")
    df_gt = df_gt[df_gt["name"].isin(holdout_names)].set_index("name")
    gt_dict = {n: df_gt.loc[n, "openset"] for n in holdout_names if n in df_gt.index}
    print(f"Holdout GT samples: {len(gt_dict)}")

    if args.csv:
        # Evaluate a pre-built prediction CSV on holdout names only
        preds = load_csv_preds(args.csv)
        preds_ho = {n: preds.get(n, "") for n in gt_dict}
        score = eval_predictions(preds_ho, gt_dict)
        print(f"\nLocal wheel-F1 for {os.path.basename(args.csv)}: {score:.4f}")
        return

    # ── Load all available holdout model predictions ────────────────────────
    MODEL_CONFIGS = [
        ("gpt_audio",     3.5),
        ("gemma4_26b",    3.0),
        ("qwen3omni",     3.0),
        ("qwen35omni",    3.0),
        ("gemini25pro",   3.0),
        ("sonnet5_vision",2.5),
        ("gpt55_video",   2.5),
        ("qwen35_9b",     2.0),
        ("gemini25flash", 2.0),
        ("sonnet5",       0.5),
    ]

    available = []
    for suffix, weight in MODEL_CONFIGS:
        preds = load_holdout_preds(suffix)
        if preds:
            # Only keep predictions for holdout names
            ho_preds = {n: preds[n] for n in gt_dict if n in preds}
            coverage = len(ho_preds) / len(gt_dict)
            score = eval_predictions(ho_preds, gt_dict)
            print(f"  {suffix:20s}  holdout_coverage={coverage:.0%}  local_F1={score:.2f}")
            available.append((suffix, ho_preds, weight))
        else:
            print(f"  {suffix:20s}  NOT FOUND (run predict_holdout.py first)")

    if not available:
        print("\nNo holdout predictions found. Run predict_holdout.py to generate them.")
        return

    # ── Ensemble ────────────────────────────────────────────────────────────
    print(f"\n--- Ensemble ({len(available)} models) ---")
    model_preds = [(s, p) for s, p, _ in available]
    weights = {s: w for s, _, w in available}
    ensemble = build_local_ensemble(model_preds, weights, top_k=5)
    ensemble_ho = {n: ensemble.get(n, "neutral") for n in gt_dict}
    ens_score = eval_predictions(ensemble_ho, gt_dict)
    print(f"Local ensemble wheel-F1: {ens_score:.4f}  ({ens_score:.2f}/100)")

    if args.show_calibration:
        print("\n=== Calibration table (local vs leaderboard) ===")
        print("  Ensemble           Local      Leaderboard   Delta")
        calibration = [
            # Add known pairs here as we collect them
            ("v3 (5 models)",        None,  72.9154),
            ("v3+video",             None,  72.5896),
            ("wheel_aware",          None,  72.8838),
            ("v5+gpt55video (6m)",   59.13, 74.5623),  # 6-model local=59.13
            ("v6+qwen3omni (7m)",    None,  75.4961),  # 7-model, local TBD (holdout running)
        ]
        for name, local, lb in calibration:
            delta = f"{local-lb:+.2f}" if local is not None else "  ?"
            local_s = f"{local:.4f}" if local is not None else "unknown"
            print(f"  {name:20s}  {local_s}  {lb:.4f}        {delta}")

if __name__ == "__main__":
    main()
