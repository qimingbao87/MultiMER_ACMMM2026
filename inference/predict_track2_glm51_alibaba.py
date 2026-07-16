"""
Track2 inference with GLM-5.1 via Alibaba workspace API.
Chinese subtitle -> emotion words (subtitle-only; audio_path parameter is accepted
for API compatibility but unused by this model).
Resumes from partial output.
"""
import os, json, base64, time, argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
from tqdm import tqdm
from openai import OpenAI

DATA_DIR  = "/path/to/mer2026-dataset"
AUDIO_DIR = "/path/to/mer2026-dataset-process/audio"
OUT_DIR   = "./results/track2"

ALIBABA_KEY = os.environ.get("ALIBABA_API_KEY", "")
ALIBABA_BASE_URL = "https://ws-cdoo012ahourkyxp.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"

SYSTEM = (
    "You are an expert in fine-grained multimodal emotion recognition. "
    "Given audio of a listener reaction and their Chinese subtitle context, "
    "predict the listener's emotions as exactly 4 comma-separated English emotion words. "
    "Use specific, nuanced emotion vocabulary from the emotion wheel. "
    "Output ONLY the 4 emotion words separated by commas. No explanation, no numbers."
)

ERROR_PHRASES = {"error", "sorry", "i cannot", "i can't", "unable to", "i don't"}


def predict_one(name, subtitle, audio_path, client, model="glm-5.1"):
    prompt = f'Chinese subtitle: "{subtitle[:200]}"\nEmotions (4 words):'
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=60,
                temperature=0.0,
                extra_body={"enable_thinking": False}
            )
            text = resp.choices[0].message.content.strip().lower()
            for ep in ERROR_PHRASES:
                if ep in text:
                    return "calm"
            text = text.replace(";", ",").replace("\n", ",")
            words = [w.strip() for w in text.split(",") if w.strip() and 2 < len(w.strip()) < 25]
            return ",".join(words[:6]) or "calm"
        except Exception as e:
            err = str(e)
            if any(x in err for x in ["429", "503", "rate", "quota", "RESOURCE_EXHAUSTED", "overloaded"]):
                wait = 10 * (attempt + 1)
                print(f"[rate-limit attempt {attempt+1}/3] sleeping {wait}s", flush=True)
                time.sleep(wait)
                continue
            return "calm"
    return "calm"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suffix",  default="glm51")
    p.add_argument("--model",   default="glm-5.1")
    p.add_argument("--workers", type=int, default=30)
    args = p.parse_args()

    client = OpenAI(api_key=ALIBABA_KEY, base_url=ALIBABA_BASE_URL)
    out_path = f"{OUT_DIR}/predictions_{args.suffix}.jsonl"

    done = set()
    if os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["name"])
                except:
                    pass

    df_cand = pd.read_csv(f"{DATA_DIR}/track1_track2_candidate.csv")
    sub_df = pd.read_csv(f"{DATA_DIR}/subtitle_chieng.csv").set_index("name")
    names = df_cand["name"].tolist()
    todo = [n for n in names if n not in done]
    print(f"{args.suffix} ({args.model}): {len(done)} done, {len(todo)} remaining")
    if not todo:
        print("All done!")
        return

    errors = 0
    with open(out_path, "a") as fout:
        with ThreadPoolExecutor(max_workers=args.workers) as exe:
            futures = {}
            for name in todo:
                audio_path = f"{AUDIO_DIR}/{name}.wav"
                subtitle = str(sub_df.loc[name, "chinese"]) if name in sub_df.index else ""
                if subtitle == "nan":
                    subtitle = ""
                fut = exe.submit(predict_one, name, subtitle, audio_path, client, args.model)
                futures[fut] = name

            for fut in tqdm(as_completed(futures), total=len(futures), desc=args.suffix):
                name = futures[fut]
                pred = fut.result()
                if pred.startswith("error:"):
                    errors += 1
                fout.write(json.dumps({"name": name, "prediction": pred}) + "\n")
                fout.flush()

    print(f"Done. Errors: {errors}/{len(todo)}")


if __name__ == "__main__":
    main()
