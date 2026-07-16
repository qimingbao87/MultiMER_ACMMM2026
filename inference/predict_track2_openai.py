"""
Track2 MER-FG: open-set fine-grained emotion prediction using OpenAI API.
Each sample gets a comma-separated list of emotion words.
Requires: OPENAI_API_KEY environment variable
"""
import os, json, pandas as pd
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

DATA_DIR   = '/path/to/mer2026-dataset'
OUTPUT_DIR = './results/track2'
os.makedirs(OUTPUT_DIR, exist_ok=True)

SYSTEM_MSG = "You are an emotion recognition expert specializing in fine-grained emotion analysis. Output only comma-separated emotion words, no explanation."

PROMPT = """You are predicting the fine-grained emotions shown in a video clip.

Subtitle (Chinese): {subtitle}

Examples of well-labeled emotional states:
- "I can't believe you did this to me" → shocked,betrayed,hurt,angry,disappointed
- "Congratulations! You got the promotion!" → happy,excited,proud,grateful
- "We need to talk about what happened" → worried,nervous,anxious,apprehensive
- "I'm so tired of all this" → exhausted,frustrated,resigned,hopeless

Predict the emotions using specific English emotion words.
Output ONLY a comma-separated list of 3-6 emotion words (lowercase, no explanations):"""


def predict_one(name, subtitle, client, model):
    prompt = PROMPT.format(subtitle=subtitle[:400])
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": prompt}
            ],
            max_completion_tokens=60,
        )
        pred = resp.choices[0].message.content.strip().lower()
        emotions = [e.strip() for e in pred.replace('\n', ',').split(',') if e.strip()]
        emotions = [e for e in emotions if e and len(e) < 30][:6]
        return name, ','.join(emotions) if emotions else 'neutral'
    except Exception as e:
        print(f'Error {name}: {e}')
        return name, 'neutral'


def run(max_workers=8, resume=True, model='gpt-5.5', out_suffix=''):
    client = OpenAI()

    df_cand = pd.read_csv(f'{DATA_DIR}/track1_track2_candidate.csv')
    df_sub  = pd.read_csv(f'{DATA_DIR}/subtitle_chieng.csv').set_index('name')

    suffix = f'_{out_suffix}' if out_suffix else f'_{model.replace(".", "_")}'
    raw_path = f'{OUTPUT_DIR}/predictions{suffix}.jsonl'
    done = {}
    if resume and os.path.exists(raw_path):
        with open(raw_path) as f:
            for line in f:
                try:
                    r = json.loads(line); done[r['name']] = r['prediction']
                except: pass
        print(f'Resuming: {len(done)} done')

    todo = df_cand[~df_cand['name'].isin(done)]
    print(f'Predicting {len(todo)} samples with model={model}, workers={max_workers}...')

    with open(raw_path, 'a') as fout:
        with ThreadPoolExecutor(max_workers=max_workers) as exe:
            futures = {}
            for _, row in todo.iterrows():
                name = row['name']
                subtitle = str(df_sub.loc[name, 'chinese']) if name in df_sub.index else ''
                if subtitle == 'nan': subtitle = ''
                fut = exe.submit(predict_one, name, subtitle, client, model)
                futures[fut] = name
            for fut in tqdm(as_completed(futures), total=len(futures)):
                name, pred = fut.result()
                done[name] = pred
                fout.write(json.dumps({'name': name, 'prediction': pred}) + '\n')
                fout.flush()

    df_cand['openset'] = df_cand['name'].map(done).fillna('calm')
    out_csv = f'{OUTPUT_DIR}/answer{suffix}.csv'
    df_cand[['name', 'openset']].to_csv(out_csv, index=False)
    print(f'Saved {len(df_cand)} → {out_csv}')

    import zipfile
    with zipfile.ZipFile(out_csv.replace('.csv', '.zip'), 'w') as z:
        z.write(out_csv, 'answer.csv')
    print(f'Submission: {out_csv.replace(".csv", ".zip")}')


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--model', type=str, default='gpt-5.5')
    p.add_argument('--out_suffix', type=str, default='gpt55_video')
    p.add_argument('--no_resume', action='store_true')
    args = p.parse_args()
    run(args.workers, not args.no_resume, args.model, args.out_suffix)
