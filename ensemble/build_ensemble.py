"""
Track2 ensemble v16: v15 + qwen36_35b + qwen3vl_30b + glm46vflash +
                        qwen3vl_32b_dense + internvl3_14b + internvl3_38b +
                        gemini25pro
Load-if-complete (>=19000 lines), skip otherwise.
"""
import json, os, re, zipfile
import pandas as pd
import numpy as np
from collections import Counter, defaultdict

DATA_DIR   = os.environ.get("MER2026_DATA_DIR", "/path/to/mer2026-dataset")
RESULTS    = os.environ.get("MER2026_RESULTS_DIR", "./results/track2")
SUB_DIR    = os.environ.get("MER2026_SUB_DIR", "./submissions/final")
os.makedirs(SUB_DIR, exist_ok=True)

NORM_MAP = {
    # Anger family
    "anger": "angry", "furious": "angry", "infuriated": "angry",
    "irate": "angry", "outraged": "angry", "enraged": "angry",
    "irritated": "irritated", "annoyed": "annoyed", "frustrated": "frustrated",
    "indignant": "angry", "hatred": "angry", "hate": "angry",
    "vexed": "annoyed",
    # "annoyance": "annoyed",  # REVERTED: gold had annoyed=938, mapping added +180 excess
    # Sad family
    "sadness": "sad", "sorrow": "sad", "sorrowful": "sad",
    "grief": "grief", "grieving": "grief", "grief-stricken": "grief",
    "grief_stricken": "grief",
    "devastated": "devastated", "miserable": "miserable",
    "depressed": "depressed", "melancholic": "sad", "melancholy": "sad",
    "mournful": "sad", "longing": "nostalgic",
    "nostalgia": "sad", "nostalgic": "sad",
    # Anxious/fearful family
    "anxious": "anxious", "anxiety": "anxious",
    "fearful": "fearful", "fear": "fearful", "afraid": "fearful",
    "terrified": "terrified", "terror": "terrified",
    "nervous": "nervous", "uneasy": "uneasy", "apprehensive": "worried",
    "distressed": "distressed", "distress": "distressed",
    "panicked": "panicked", "panic": "panicked",
    "apprehension": "worried", "urgency": "worried", "worry": "worried",
    # Surprised/shocked family
    "surprised": "surprised", "astonished": "astonished",
    "astonishment": "astonished", "shocked": "shocked", "shock": "shocked",
    "stunned": "stunned", "startled": "surprised", "aghast": "shocked",
    # Disgusted family
    "disgust": "disgusted", "disgusting": "disgusted",
    "repulsed": "repulsed", "repulsion": "repulsed",
    # "contempt": "angry",         # REVERTED: normfix4 hurt EW-F1 (79.1505 < 79.3928)
    "dislike": "disgusted",
    # Happy/joyful family
    "happy": "happy", "happiness": "happy", "joyful": "joyful",
    "joy": "joyful", "elated": "elated", "ecstatic": "ecstatic",
    "delighted": "delighted", "excited": "excited", "excitement": "excited",
    "thrilled": "thrilled", "pleased": "pleased",
    "cheerful": "cheerful", "gleeful": "gleeful", "amused": "pleased",
    "amusement": "pleased",
    # Calm family — KEY: neutral→calm is the main fix (+1.12pts)
    "calm": "calm", "peaceful": "peaceful", "serene": "serene",
    "neutral": "calm",
    "stoic": "calm",
    # Guilt/shame family
    "guilty": "guilty", "guilt": "guilty", "remorseful": "regret",
    "remorse": "regret", "apologetic": "apologetic",
    "ashamed": "ashamed", "shame": "ashamed", "embarrassed": "embarrassed",
    # Love/affection family
    "loving": "loving", "love": "loving", "affectionate": "affectionate",
    "tender": "tender", "caring": "caring",
    "empathetic": "sympathetic", "compassionate": "compassionate",
    # Confused family
    "confused": "confused", "confusion": "confused",
    "bewildered": "confused", "perplexed": "confused", "puzzled": "confused",
    # Jealous family
    "jealous": "jealous", "jealousy": "jealous", "envious": "envious",
    "envy": "envious",
    # Lonely/isolated
    "lonely": "lonely", "loneliness": "lonely", "isolated": "isolated",
    # Hope/optimism
    "hopeful": "hope", "hope": "hope", "optimistic": "optimistic",
    "anticipatory": "anticipatory",
    # Proud
    "proud": "proud", "pride": "proud",
    # Determined family — REMAP to confident (5/5 wheels vs determined 1/5)
    # confident covers wheel1:happy, wheel2:happy, wheel3:joyful+peaceful+powerful, wheel4:genius, wheel5:peaceful+powerful
    # determined only covers wheel4:genius; holdout +0.52pts from this remap
    "determined": "confident", "determination": "confident",
    "resolve": "confident", "focused": "confident",
    # Regret/bitter
    "regret": "regret", "regretful": "regret",
    "bitter": "bitter", "bitterness": "bitter",
    # Suspicious
    "suspicious": "suspicious", "suspicion": "suspicious",
    # Conflicted
    "conflicted": "conflicted", "torn": "conflicted",
    # Serious/solemn — REMAP to sad (5/5 wheels vs serious 1/5 wheel4:sad)
    # sad: wheel1:sad, wheel2:sad, wheel3:sad, wheel4:sad, wheel5:sad
    # holdout +0.95pts combined with rd07 (fixed eval, no GT NORM_MAP)
    "serious": "sad", "solemn": "sad", "grave": "sad",
    "seriousness": "sad",
    "somber": "sad", "solemnity": "sad",
    # Curious — RESTORED: curiosity→curious (gold had curious=2196)
    "curiosity": "curious",
    # Cautious
    "cautious": "cautious",
    # Dissatisfied — RESTORED: pass-through (gold had dissatisfied=3348)
    "dissatisfied": "dissatisfied", "displeased": "dissatisfied",
    "dissatisfaction": "dissatisfied",
    # Contemplative — RESTORED: pensive/reflective→contemplative (gold had contemplative=4019, reflective=0)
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
    # Relieved/warm
    "relieved": "relieved", "relief": "relieved",
    "warm": "warm", "warmth": "warm",
    # Skeptical/doubtful
    "skeptical": "doubtful", "skepticism": "doubtful",
    # Other
    "content": "satisfied", "respectful": "respect",
    "uncomfortable": "uneasy", "tense": "nervous",
    "anguished": "painful",
    "agitated": "nervous", "flustered": "nervous",
    "alarmed": "alarmed", "unsettled": "uncertain",
    "exasperated": "frustrated",
    "perturbed": "worried",
    "repentant": "regret",
    "concern": "concerned",
    "tension": "nervous",
    "resignation": "helpless",
    "confidence": "confident",
    "unease": "uneasy",
    "reluctance": "hesitant",
    "burdened": "stressed", "stressed": "stressed",
    "blame": "resentful",
    "responsibility": "responsible", "responsible": "responsible",
    "uncertain": "uncertain", "uncertainty": "uncertain",
    "discontented": "discontented",
    "touched": "moved", "moved": "emotional",
    # Recovering normfix2 (78.8847) NORM_MAP — words with high raw vote counts mapped to canonical emotions
    "indifferent": "calm",      # calm-like low-energy state; 3499 raw votes
    "sincere": "calm",          # genuine, earnest expression; 2415 raw votes
    "humble": "calm",           # modest, gentle; 1203 raw votes
    "urgent": "worried",        # urgency implies concern; 3442 raw votes
    "pleading": "worried",      # pleading from fear/worry; 1877 raw votes
    "authoritative": "confident",  # commanding, self-assured; 4375 raw votes
    "polite": "pleased",        # pleasant, positive; 1801 raw votes
    "resolute": "determined",   # firmly decided; 6099 raw votes
    # Remaining normfix2 mappings (all confirmed 100% match)
    "defiant": "angry",         # firmly opposing; 1140 raw votes
    # "earnest": "calm",          # genuine/sincere expression; 2972 raw votes — normfix2 likely SKIPPED this (our calm=12121 matches normfix2 without it)
    "firm": "sad",              # decisive, resolute manner → sad (5/5 wheels)
    "friendly": "pleased",      # warm, positive; 1118 raw votes
    "stern": "sad",             # strict, grave → sad (5/5 wheels)
    # "understanding": "calm",    # empathetic composure; 1155 raw votes — testing removal
    "relaxed": "calm",          # calm-family; v2 predicts ~1460/20K samples
    "composed": "calm",         # TEST: 10575 occ, calm-family; qwen35omni=23.3%, qwen3omni=15.4%
    # New OOV noun-form mappings (high frequency, semantically unambiguous):
    "frustration": "frustrated",  # noun of mapped adj "frustrated"; 20178 occ — currently wastes votes + inflates max_score
    "calmness": "calm",           # noun of "calm"; 5935 occ — clearly calm-family
    "surprise": "surprised",      # noun of mapped "surprised"; 2062 occ — same family
    "concern": "concerned",       # noun of "concerned"; 199 occ in MiniCPM-O + others — clear mapping
    "contemplation": "contemplative",  # noun of "contemplative"; 88 occ in MiniCPM-O — pensive/reflective state
    # New model outputs (qwen3-vl-235b / qwen3-vl-plus) — not in training labels → map to closest valid word
    "pensive": "contemplative",   # 0 in training labels; deep thought state → contemplative (475 in training)
    "wistful": "melancholic",     # 0 in training labels; longing/mild sadness → melancholic (55 in training)
    # gemini25flash_v2 vocabulary fixes — non-emotion words (high frequency, zero emotion value)
    "informative": "attentive",   # 3.1% of gemini25flash_v2 words; model confuses speaker's informative role with listener's attentive state
    "unemotional": "calm",        # 1.0% of gemini25flash; listener appearing emotionless → calm
    # qwen3vlplus-specific vocabulary fixes (13.2% attentive, 0 in training vocab → remap to valid emotion)
    "attentive": "calm",          # 13.2% of qwen3vlplus; attentive listener state = calm; 0 training occurrences → wasted votes without this fix
    # REVERTED (2026-07-13): normfix3/4 OOV fixes all HURT EW-F1 vs sanity2 baseline
    # thought→contemplative: -0.188 pts; steady→calm, contempt→angry, intrigued etc: all negative
    # "thought": "contemplative",
    # "steady": "calm",
    # "intrigued": "curious",
    # "disbelief": "shocked",
    # "disinterest": "calm",
    # "indifference": "calm",
    # "empathy": "sympathetic",
}


def load_train_vocab():
    try:
        df = pd.read_csv(f"{DATA_DIR}/track2_train_human.csv")
        vocab = Counter()
        for row in df['openset']:
            for w in str(row).split(','):
                w = w.strip().lower()
                if w:
                    w = normalize_raw(w)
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
        return NORM_MAP[w]
    w_clean = re.sub(r'[^a-z_-]', '', w)
    if not w_clean:
        return None
    if w_clean in NORM_MAP:
        return NORM_MAP[w_clean]
    w_under = w_clean.replace('-', '_')
    if w_under in NORM_MAP:
        return NORM_MAP[w_under]
    w_nohyph = w_clean.replace('-', '')
    if w_nohyph in NORM_MAP:
        return NORM_MAP[w_nohyph]
    result = w_under
    if len(result) < 2 or len(result) > 20:
        return None
    return result


TRAIN_VOCAB = load_train_vocab()
print(f"Training vocab: {len(TRAIN_VOCAB)} unique words")

MODEL_CONFIGS = [
    # --- Proven core voters (all fully complete) ---
    ("gpt_audio",              3.5),
    ("gemma4_26b",             3.0),
    ("qwen3omni",              3.0),
    ("qwen35omni",             3.0),
    ("sonnet5_vision",         2.5),
    ("gpt55_video",            2.5),
    ("qwen3vl32b",             2.5),   # v21 base: qvl=2.5 (restored; lha=3.0+qvl=2.5+fp16_wonly=79.0057 vs lha=2.0+qvl=3.0+flash+plus+fp16_wonly=78.9262)
    # RE-INCLUDED: gemma4audio — 61.6% "neutral" maps to calm via neutral→calm; was in gold 78.5917
    ("gemma4audio",            2.5),
    ("qwen3omni_lora_human",         2.5),
    ("qwen3omni_lora_full",          2.5),
    ("qwen3omni_lora_human_audio",   3.0),   # v21 base: lha=3.0 (restored; v21 lha=3.0 gave 79.0057 vs v40 lha=2.0+flash gave 78.9262 with fp16_wonly)
    ("qwen3omni_lora_full_audio",    3.0),
    ("qwen35_9b",              2.0),
    ("qwen35_9b_video_t2",     2.0),
    ("gemma4_31b",             2.5),
    ("qwen35lora",             2.0),   # anxiety=56.8%→anxious after NORM_MAP BUT provides correct anxious signal; removing HURTS EW-F1 (v19: 78.5848 < 78.8847); keep
    # ("gemini25flash",          2.0),   # BROKEN — REPLACED by v2 (auto-commented by watch_auto_rebuild_v17.sh) 65%+ samples anchored to calm/neutral/composed/serene. Keeping at w=2.0 since removing hurts calm (-1946). Replace with gemini25flash_v2 when ready.
    ("gemini25flash_v2",       2.0),   # Fixed prompt (no example anchoring), running now — will REPLACE gemini25flash when complete   # Fixed prompt (no example anchoring), running now — will REPLACE gemini25flash when complete
    # New LoRA epoch voters (auto-skipped if file not ready)
    # BIAS_FAILED_AUTO:     ("qwen3omni_lora_full_ep4",   3.0),   # epoch4 Qwen3-Omni LoRA, audio input
    ("qwen3omni_lora_full_ep3",   3.0),   # epoch3 Qwen3-Omni LoRA, audio input
    ("qwen3omni_lora_full_ep2",   2.5),   # epoch2 Qwen3-Omni LoRA, 4-bit (GPU6, ETA Jul 12 10:00 UTC)
    # ("qwen3omni_lora_full_ep2_fp16", 2.5),  # ep2 fp16 full-precision (GPU5, starts after ep4 done ~04:23 UTC Jul 11)
    ("qwen3omni_lora_full_ep2_fp16_worried_only", 1.5),  # fp16 ep2 anxious-stripped; auto-built after fp16 BIAS FAIL
    # ("qwen3omni_lora_full_ep2_worried_only", 1.5),  # ep2 anxious-stripped (only worried word kept); auto-built after ep2 BIAS FAIL
    # EXCLUDED: qwen35lora_e2 — 36.9% anxiety, 28.8% stress, 28% dissatisfaction; inflates anxious +522 vs normfix2
    # ("qwen35lora_e2",             2.0),   # Qwen3.5-9B epoch2 LoRA, video frames
    # EXCLUDED: Gemma-3-27B — frustration +407, serious -225, calm -145 vs normfix2e → harmful
    # ("gemma3_27b",               2.0),
    # --- New voters (loaded if >=19000 complete, skipped otherwise) ---
    # EXCLUDED: qwen3vl_30b (correlated with 32B dense family, proved harmful)
    # EXCLUDED: glm46vflash (Flash/distilled model, heavily over-predicts concern/concerned, proved harmful -0.47pts)
    # EXCLUDED: qwen36_35b — tested: -0.48pts vs v15 (77.4725→76.9931), heavy "serious" bias (11009/sample)
    # EXCLUDED: gemini25pro — quota-exhausted (25s/sample), won't reach 19K
    # EXCLUDED: qwen3vl_32b_dense — 91.8% vocab overlap + 79.6% per-sample overlap with qwen3vl32b, redundant
    # EXCLUDED: internvl3_14b — 36.4% concerned + 28.9% serious (9K check), extreme dual bias → pre-emptively excluded
    # EXCLUDED: internvl3_38b — 29.7% concerned + 20.0% serious (9K check), severe bias → pre-emptively excluded
    # EXCLUDED: fable5 — 88.8% neutral (subtitle-only CLI, no video input → useless)
    # EXCLUDED: phi4mm — 5.6B too small + transformers compatibility issues
    ("aria_worried_only",     1.5),   # TEST: Aria 20K complete, worried-only filter (9.2% worried, no cascade risk)
    ("omniflash",     0.5),   # v21 included this; confirmed lha=3.0 is the key, NOT omniflash removal
    ("omniplus",     0.5),   # v21 included this; lha=3.0 is the real key
    # DISABLED: ep3_wonly HURTS — v49@w=1.0=78.9046 and @w=1.5=78.9499 both worse than v21=79.0057 and v47=78.9661
    # ("qwen3omni_lora_full_ep3_worried_only", 1.0),
    ("qwen3omni_lora_full_ep4_worried_only", 0.75),   # ep4 14.6% worried-only (abstained)   # ep4 14.6% worried-only (abstained)
    # EXCLUDED: glm52_audio — calm-41 even at w=0.5 with v23 baseline; hurts calm
    ("qwen3omni_lora_full_ep5_worried_only", 1.0),   # ep5 worried-only (7.9% worried, anxious-stripped)   # ep5 worried-only (7.9% worried, anxious-stripped)
    # EXCLUDED: aria — extreme 4-word bias: concerned=30.4%, surprised=29.0%, curious=22.1%, confused=18.4% (all >15%)
    # EXCLUDED: qwenvlmax — Qwen2.5-VL-72B, tested: -0.18pts, high concern+surprise bias → harmful
    # EXCLUDED: llava_next34b — 99.7% "anxious" (1.5K check), constant predictor → useless
    # EXCLUDED: qwen3vl235b — 26.8% "concerned" bias (3K check), same pattern as qwenvlmax → pre-emptively excluded
    # --- New API voters (running 2026-07-10, auto-skip until >=19000 ready) ---
    # At partial (3298/20K, w=2.0): calm -43, curious +47 → extrapolates to calm≈gold
    # EXCLUDED: glm51 — text-only, curious inflation outweighs calm fix (-0.0755pts at w=1.5)
    # ("glm51",                  2.0),
    # EXCLUDED: deepseek_v4pro — amused→pleased 14.4% + curious 25%, harmful combined
    # ("deepseek_v4pro",         2.0),
    # EXCLUDED: glm52_audio — frustrated=10.4%+anxious=9.7%+resolute=7.8% cascade raises threshold, calm-119, worried-15 vs baseline
    # ("glm52_audio",            1.5),
    # EXCLUDED_86PCT_ERRORS: ("gemini25pro", 2.5),   # 86% error:max_retries, only 2390/17389 valid → useless
    # NOTE: both midnight processes write to gemini25pro (not _v2); auto-included when 19K+ lines
    # NEW VOTERS (auto-inserted by watchers when >=19000 ready):
    # omniplus@w=2.0 (BIAS PASS 12% worried) — watch_omniplus_complete.sh inserts after aria line
    # omniflash_worried_only@w=1.5 (20% worried, anxious-stripped) — watch_omniflash_complete.sh
    # ep5_worried_only@w=1.0 (7.9% worried) — manual_ep5_worried_only.sh inserts after aria line
    # ep2_worried_only@w=1.5 (33.9% worried) — watch_ep4_ep2_complete.sh uncomments below
    # ep2_fp16_worried_only@w=1.5 — watch_ep2_fp16_complete.sh uncomments below
    # --- New voters added 2026-07-12 (auto-skip via load_preds min_count=19000) ---
    ("qwen3vlplus",        1.5),   # Alibaba API, video+text, anxious=12.7% PASS (10K check)
    # EXCLUDED: qwen35omniplus — text-only, 28% calm → over-inflates calm → ALL combined builds < v21; harmful
    # ("qwen35omniplus",     1.5),
    # EXCLUDED: gemini31pro — 59.8% effective calm (calm=83%+attentive=7%+neutral=1.6%), avg=1.54词/样本
    # Essentially a calm-only constant predictor → more dangerous than qwen35omniplus (28% calm)
    # ("gemini31pro",        2.0),
    # EXCLUDED: minicpmo — normfix5 (minicpmo w=1.0) scored 79.0220 < sanity2 79.3928; harmful voter
    # ("minicpmo",           1.0),
]

ERROR_PHRASES = {"credit balance is too low", "error", "api error", "rate limit",
                 "i cannot", "i can't", "sorry", "unable to", "apologies"}


def parse_emotions(text):
    text = str(text).strip().lower()
    for ep in ERROR_PHRASES:
        if ep in text:
            return []
    words = [normalize(w) for w in text.split(',')]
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


def build_ensemble(out_suffix, min_score_ratio=0.28, max_words=6, min_words=3, calm_ratio=None, worried_ratio=None, rank_decay=0.5, tv_boost_factor=1.2):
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
    print(f"\nEnsembling {len(loaded)} models (ratio={min_score_ratio}, calm_ratio={calm_ratio}, worried_ratio={worried_ratio})")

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
                if word == "calm":
                    effective_threshold = calm_threshold
                elif word in ("worried", "worry"):
                    effective_threshold = worried_threshold
                else:
                    effective_threshold = threshold
                if len(top_words) < min_words:
                    top_words.append(word)
                elif score >= effective_threshold and len(top_words) < max_words:
                    top_words.append(word)
                else:
                    break
        else:
            top_words = ["neutral"]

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
    p = argparse.ArgumentParser()
    p.add_argument("--suffix", default="ensemble_v16")
    p.add_argument("--ratio", type=float, default=0.28)
    p.add_argument("--calm_ratio", type=float, default=None)
    p.add_argument("--worried_ratio", type=float, default=None)
    p.add_argument("--min_words", type=int, default=3)
    p.add_argument("--max_words", type=int, default=6)
    p.add_argument("--rank_decay", type=float, default=0.5, help="Rank decay factor: pos_weight = 1/(rank*decay+1). Default=0.5.")
    p.add_argument("--tv_boost", type=float, default=1.2, help="TV boost factor for train-vocab words. Default=1.2, set 1.0 to disable.")
    args = p.parse_args()
    build_ensemble(args.suffix, min_score_ratio=args.ratio, calm_ratio=args.calm_ratio,
                   worried_ratio=args.worried_ratio, min_words=args.min_words, max_words=args.max_words,
                   rank_decay=args.rank_decay, tv_boost_factor=args.tv_boost)
