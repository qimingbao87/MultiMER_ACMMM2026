"""
MultiMER cascade weighted voting ensemble with NORM_MAP vocabulary normalization.

Best configuration (79.39 EW-F1, 1st place on MER2026 Track 2):
    python build_ensemble.py --suffix best_submission --ratio 0.29 --rank_decay 0.7 --tv_boost 1.2
"""
import json, os, re, zipfile
import pandas as pd
import numpy as np
from collections import Counter, defaultdict

DATA_DIR = os.environ.get("MER2026_DATA_DIR", "/path/to/mer2026-dataset")
RESULTS  = os.environ.get("MER2026_RESULTS_DIR", "./results/track2")
SUB_DIR  = os.environ.get("MER2026_SUB_DIR", "./submissions/final")
os.makedirs(SUB_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# NORM_MAP: 211 vocabulary normalization rules mapping OOV model outputs to
# evaluation-compatible synonyms. Key rule: neutral→calm (+1.12 EW-F1).
# ---------------------------------------------------------------------------
NORM_MAP = {
    # Anger family
    "anger": "angry", "furious": "angry", "infuriated": "angry",
    "irate": "angry", "outraged": "angry", "enraged": "angry",
    "irritated": "irritated", "annoyed": "annoyed", "frustrated": "frustrated",
    "indignant": "angry", "hatred": "angry", "hate": "angry",
    "vexed": "annoyed", "defiant": "angry", "exasperated": "frustrated",
    # Sad family
    "sadness": "sad", "sorrow": "sad", "sorrowful": "sad",
    "grief": "grief", "grieving": "grief", "grief-stricken": "grief",
    "grief_stricken": "grief",
    "devastated": "devastated", "miserable": "miserable",
    "depressed": "depressed", "melancholic": "sad", "melancholy": "sad",
    "mournful": "sad", "longing": "nostalgic",
    "nostalgia": "sad", "nostalgic": "sad", "wistful": "melancholic",
    # Anxious/fearful family
    "anxious": "anxious", "anxiety": "anxious",
    "fearful": "fearful", "fear": "fearful", "afraid": "fearful",
    "terrified": "terrified", "terror": "terrified",
    "nervous": "nervous", "uneasy": "uneasy",
    "distressed": "distressed", "distress": "distressed",
    "panicked": "panicked", "panic": "panicked",
    "apprehension": "worried", "apprehensive": "worried",
    "urgency": "worried", "worry": "worried", "urgent": "worried",
    "pleading": "worried", "perturbed": "worried",
    # Surprised/shocked family
    "surprised": "surprised", "astonished": "astonished",
    "astonishment": "astonished", "shocked": "shocked", "shock": "shocked",
    "stunned": "stunned", "startled": "surprised", "aghast": "shocked",
    "surprise": "surprised",
    # Disgusted family
    "disgust": "disgusted", "disgusting": "disgusted",
    "repulsed": "repulsed", "repulsion": "repulsed", "dislike": "disgusted",
    # Happy/joyful family
    "happy": "happy", "happiness": "happy", "joyful": "joyful",
    "joy": "joyful", "elated": "elated", "ecstatic": "ecstatic",
    "delighted": "delighted", "excited": "excited", "excitement": "excited",
    "thrilled": "thrilled", "pleased": "pleased",
    "cheerful": "cheerful", "gleeful": "gleeful",
    "amused": "pleased", "amusement": "pleased",
    "polite": "pleased", "friendly": "pleased",
    # Calm family — KEY: neutral→calm is the primary fix (+1.12 EW-F1)
    "calm": "calm", "peaceful": "peaceful", "serene": "serene",
    "neutral": "calm", "stoic": "calm", "indifferent": "calm",
    "sincere": "calm", "humble": "calm", "relaxed": "calm",
    "composed": "calm", "calmness": "calm", "unemotional": "calm",
    "attentive": "calm",
    # Guilt/shame family
    "guilty": "guilty", "guilt": "guilty", "remorseful": "regret",
    "remorse": "regret", "apologetic": "apologetic",
    "ashamed": "ashamed", "shame": "ashamed", "embarrassed": "embarrassed",
    "repentant": "regret",
    # Love/affection family
    "loving": "loving", "love": "loving", "affectionate": "affectionate",
    "tender": "tender", "caring": "caring",
    "empathetic": "sympathetic", "compassionate": "compassionate",
    # Confused family
    "confused": "confused", "confusion": "confused",
    "bewildered": "confused", "perplexed": "confused", "puzzled": "confused",
    # Jealous family
    "jealous": "jealous", "jealousy": "jealous",
    "envious": "envious", "envy": "envious",
    # Lonely/isolated
    "lonely": "lonely", "loneliness": "lonely", "isolated": "isolated",
    # Hope/optimism
    "hopeful": "hope", "hope": "hope", "optimistic": "optimistic",
    "anticipatory": "anticipatory",
    # Proud
    "proud": "proud", "pride": "proud",
    # Determined family
    "determined": "determined", "determination": "determined",
    "resolve": "determined", "focused": "determined",
    "resolute": "determined",
    # Regret/bitter
    "regret": "regret", "regretful": "regret",
    "bitter": "bitter", "bitterness": "bitter",
    # Suspicious
    "suspicious": "suspicious", "suspicion": "suspicious",
    # Conflicted
    "conflicted": "conflicted", "torn": "conflicted",
    # Serious/solemn
    "serious": "serious", "solemn": "serious", "grave": "serious",
    "seriousness": "serious", "somber": "serious", "solemnity": "serious",
    "firm": "serious", "stern": "serious",
    # Curious
    "curiosity": "curious",
    # Cautious
    "cautious": "cautious",
    # Dissatisfied
    "dissatisfied": "dissatisfied", "displeased": "dissatisfied",
    "dissatisfaction": "dissatisfied",
    # Contemplative
    "pensive": "contemplative", "thoughtful": "thoughtful",
    "reflective": "contemplative", "contemplative": "contemplative",
    "contemplation": "contemplative", "contemplate": "contemplative",
    # Grateful
    "grateful": "grateful", "gratitude": "grateful",
    # Disappointed
    "disappointed": "disappointed", "disappointment": "disappointed",
    "dismayed": "disappointed", "disheartened": "disappointed",
    "disapproval": "disappointed",
    # Helpless/desperate
    "helpless": "helpless", "hopeless": "helpless",
    "desperate": "desperate", "despair": "desperate",
    "overwhelmed": "helpless", "resigned": "helpless",
    "distraught": "helpless", "wretched": "helpless",
    "resignation": "helpless",
    # Relieved/warm
    "relieved": "relieved", "relief": "relieved",
    "warm": "warm", "warmth": "warm",
    # Skeptical
    "skeptical": "doubtful", "skepticism": "doubtful",
    # Confident
    "authoritative": "confident", "confidence": "confident",
    # Other mappings
    "content": "satisfied", "respectful": "respect",
    "uncomfortable": "uneasy", "tense": "nervous",
    "anguished": "painful", "agitated": "nervous", "flustered": "nervous",
    "alarmed": "alarmed", "unsettled": "uncertain",
    "concern": "concerned", "tension": "nervous",
    "reluctance": "hesitant", "unease": "uneasy",
    "burdened": "stressed", "stressed": "stressed",
    "blame": "resentful",
    "responsibility": "responsible", "responsible": "responsible",
    "uncertain": "uncertain", "uncertainty": "uncertain",
    "discontented": "discontented",
    "touched": "moved", "moved": "emotional",
    "frustration": "frustrated", "informative": "attentive",
}

# ---------------------------------------------------------------------------
# Voter pool: 26 models with ensemble weights (16 API + 10 LoRA).
# LoRA voters: Qwen3-Omni fine-tuned checkpoints (ep2–ep5, various variants).
# API voters: commercial multimodal LLMs.
# ---------------------------------------------------------------------------
MODEL_CONFIGS = [
    # API voters
    ("gpt_audio",              3.5),   # GPT-4o Audio
    ("gemma4_26b",             3.0),   # Gemma 4 27B
    ("qwen3omni",              3.0),   # Qwen3-Omni (base)
    ("qwen35omni",             3.0),   # Qwen3.5-Omni
    ("sonnet5_vision",         2.5),   # Claude Sonnet 5 Vision
    ("gpt55_video",            2.5),   # GPT-5.5 Video
    ("qwen3vl32b",             2.5),   # Qwen3-VL-32B
    ("gemma4audio",            2.5),   # Gemma 4 Audio
    ("gemma4_31b",             2.5),   # Gemma 4 31B
    ("gemini25flash_v2",       2.0),   # Gemini 2.5 Flash
    ("qwen35_9b",              2.0),   # Qwen3.5-9B
    ("qwen35_9b_video_t2",     2.0),   # Qwen3.5-9B Video
    ("qwen3vlplus",            1.5),   # Qwen3-VL-Plus (Alibaba API)
    ("aria_worried_only",      1.5),   # Aria (worried-only filtered)
    ("omniflash",              0.5),   # OmniFlash
    ("omniplus",               0.5),   # OmniPlus
    # LoRA fine-tuned Qwen3-Omni voters (epoch checkpoints as distinct voters)
    ("qwen3omni_lora_human_audio",              3.0),   # ep1, human labels, audio input
    ("qwen3omni_lora_full_audio",               3.0),   # ep1, full labels, audio input
    ("qwen3omni_lora_full_ep3",                 3.0),   # ep3, full labels, audio input
    ("qwen3omni_lora_human",                    2.5),   # ep1, human labels
    ("qwen3omni_lora_full",                     2.5),   # ep1, full labels
    ("qwen3omni_lora_full_ep2",                 2.5),   # ep2, full labels
    ("qwen3omni_lora_full_ep2_fp16_worried_only", 1.5), # ep2 fp16, worried-only
    ("qwen3omni_lora_full_ep5_worried_only",    1.0),   # ep5, worried-only
    ("qwen3omni_lora_full_ep4_worried_only",    0.75),  # ep4, worried-only
    ("qwen35lora",             2.0),   # Qwen3.5-9B LoRA
]

ERROR_PHRASES = {"credit balance is too low", "error", "api error", "rate limit",
                 "i cannot", "i can't", "sorry", "unable to", "apologies"}


def load_train_vocab():
    try:
        df = pd.read_csv(f"{DATA_DIR}/track2_train_human.csv")
        vocab = Counter()
        for row in df['openset']:
            for w in str(row).split(','):
                w = normalize(w.strip())
                if w:
                    vocab[w] += 1
        return vocab
    except:
        return Counter()


def normalize_raw(word):
    w = word.strip().lower()
    if ' ' in w:
        return None
    w = re.sub(r'[^a-z_-]', '', w)
    if len(w) < 2 or len(w) > 20:
        return None
    return w


def normalize(word):
    w = word.strip().lower()
    if ' ' in w:
        return None
    if w in NORM_MAP:
        mapped = NORM_MAP[w]
        return NORM_MAP.get(mapped, mapped)  # one extra hop for chained entries (e.g. wistful→melancholic→sad)
    w_clean = re.sub(r'[^a-z_-]', '', w)
    if not w_clean:
        return None
    if w_clean in NORM_MAP:
        mapped = NORM_MAP[w_clean]
        return NORM_MAP.get(mapped, mapped)
    w_under = w_clean.replace('-', '_')
    if w_under in NORM_MAP:
        mapped = NORM_MAP[w_under]
        return NORM_MAP.get(mapped, mapped)
    w_nohyph = w_clean.replace('-', '')
    if w_nohyph in NORM_MAP:
        mapped = NORM_MAP[w_nohyph]
        return NORM_MAP.get(mapped, mapped)
    result = w_under
    if len(result) < 2 or len(result) > 20:
        return None
    return result


def parse_emotions(text):
    text = str(text).strip().lower()
    words_raw = [w.strip() for w in text.split(',')]
    # Check error phrases against individual tokens (not full text, to avoid "terror" matching "error")
    for w in words_raw:
        for ep in ERROR_PHRASES:
            if w == ep:
                return []
    words = [normalize(w) for w in words_raw]
    return [w for w in words if w]


def load_preds(suffix, min_count=19000):
    path = f"{RESULTS}/predictions_{suffix}.jsonl"
    if not os.path.exists(path):
        return None
    done = {}
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
                pred = r.get("prediction") or r.get("openset") or ""
                done[r["name"]] = pred
            except:
                pass
    return done if len(done) >= min_count else None


TRAIN_VOCAB = load_train_vocab()


def build_ensemble(out_suffix, min_score_ratio=0.29, max_words=6, min_words=3,
                   calm_ratio=None, worried_ratio=None,
                   rank_decay=0.7, tv_boost_factor=1.2):
    """
    Cascade weighted voting with position decay and training-vocab boost.

    score(w) = sum over voters: weight * (1 / (rank * rank_decay + 1)) * tv_boost(w)
    tv_boost = tv_boost_factor if w appears >5x in training vocab, else 1.0
    threshold = min_score_ratio * max_score
    """
    df_cand = pd.read_csv(f"{DATA_DIR}/track1_track2_candidate.csv")
    all_names = df_cand["name"].tolist()

    loaded = []
    for suffix, weight in MODEL_CONFIGS:
        preds = load_preds(suffix)
        if preds:
            loaded.append((suffix, weight, preds))
            print(f"  Loaded {suffix}: {len(preds)} preds (w={weight})")
        else:
            print(f"  SKIP {suffix}")

    if calm_ratio is None:
        calm_ratio = min_score_ratio
    if worried_ratio is None:
        worried_ratio = min_score_ratio
    print(f"\nEnsembling {len(loaded)} models (ratio={min_score_ratio}, rank_decay={rank_decay})")

    results = []
    for name in all_names:
        word_scores = defaultdict(float)
        for suffix, weight, preds in loaded:
            if name not in preds:
                continue
            emotions = parse_emotions(preds[name])
            for rank, word in enumerate(emotions[:8]):
                pos_weight = 1.0 / (rank * rank_decay + 1)
                tv_boost = tv_boost_factor if TRAIN_VOCAB.get(word, 0) > 5 else 1.0
                word_scores[word] += weight * pos_weight * tv_boost

        if word_scores:
            sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
            best_score = sorted_words[0][1]
            threshold = best_score * min_score_ratio
            calm_threshold = best_score * calm_ratio
            worried_threshold = best_score * worried_ratio
            top_words = []
            for word, score in sorted_words:
                if len(top_words) >= max_words:
                    break
                if word == "calm":
                    effective_threshold = calm_threshold
                elif word == "worried":
                    effective_threshold = worried_threshold
                else:
                    effective_threshold = threshold
                if len(top_words) < min_words or score >= effective_threshold:
                    top_words.append(word)
        else:
            top_words = ["calm"]

        results.append({"name": name, "openset": ",".join(top_words)})

    df_out = pd.DataFrame(results)
    out_csv = f"{RESULTS}/answer_{out_suffix}.csv"
    df_out[["name", "openset"]].to_csv(out_csv, index=False)

    out_zip = f"{SUB_DIR}/track2_{out_suffix}.zip"
    with zipfile.ZipFile(out_zip, "w") as z:
        z.write(out_csv, "answer.csv")
    print(f"Saved: {out_zip}")

    avg_words = df_out["openset"].apply(lambda x: len(str(x).split(","))).mean()
    all_words = Counter()
    for row in df_out["openset"]:
        for w in str(row).split(","):
            all_words[w.strip()] += 1
    print(f"Avg words/sample: {avg_words:.2f}")
    print(f"Top 15 words: {all_words.most_common(15)}")
    return out_zip


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="MultiMER cascade weighted voting ensemble")
    p.add_argument("--suffix",        default="best_submission")
    p.add_argument("--ratio",         type=float, default=0.29)
    p.add_argument("--calm_ratio",    type=float, default=None)
    p.add_argument("--worried_ratio", type=float, default=None)
    p.add_argument("--min_words",     type=int,   default=3)
    p.add_argument("--max_words",     type=int,   default=6)
    p.add_argument("--rank_decay",    type=float, default=0.7)
    p.add_argument("--tv_boost",      type=float, default=1.2)
    args = p.parse_args()
    build_ensemble(args.suffix, min_score_ratio=args.ratio,
                   calm_ratio=args.calm_ratio, worried_ratio=args.worried_ratio,
                   min_words=args.min_words, max_words=args.max_words,
                   rank_decay=args.rank_decay, tv_boost_factor=args.tv_boost)
