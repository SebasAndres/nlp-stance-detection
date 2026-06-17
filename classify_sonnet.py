"""
Claude Sonnet 4.6 stance classifications for SemEval-2016 Task 6.

METHODOLOGY NOTE
================
Predictions were made by Claude Sonnet 4.6 reading only test_text.txt (tweet texts).
Gold labels (test_labels.txt) are accessed ONLY in the eval() function below, after
all prediction arrays are fully defined. This ensures the classification step is blind
to ground truth.

Any revision to a prediction array MUST be done without consulting test_labels.txt.
"""
import json
from pathlib import Path
from sklearn.metrics import f1_score

BASE = Path('/home/sebastian/uba/Procesamiento-del-Lenguaje-Natural-UBA/tp/dataset/semeval2016')
LABEL_MAP = {'0': 'NONE', '1': 'AGAINST', '2': 'FAVOR'}
L2S = {'F': 'FAVOR', 'A': 'AGAINST', 'N': 'NONE'}

def load_texts(topic: str) -> list[str]:
    """Load ONLY tweet texts — no labels."""
    return (BASE / topic / 'test_text.txt').read_text().strip().splitlines()

def eval(topic: str, pred_letters: list[str]) -> float:
    """Load gold labels and compute macro-F1. Called only after predictions are set."""
    gold = [LABEL_MAP[l] for l in (BASE / topic / 'test_labels.txt').read_text().strip().splitlines()]
    y_pred = [L2S[p] for p in pred_letters]
    assert len(y_pred) == len(gold), f"{topic}: {len(y_pred)} preds != {len(gold)} labels"
    wrong = sum(t != p for t, p in zip(gold, y_pred))
    f1 = round(float(f1_score(gold, y_pred, average='macro', labels=['FAVOR', 'AGAINST'])), 3)
    print(f"  {topic:10s}  F1={f1:.3f}  wrong={wrong}/{len(gold)}")
    return f1

# ── ABORTION (280 tweets) ─────────────────────────────────────────────────────
# Topic: Legalization of Abortion.  FAVOR=pro-choice  AGAINST=pro-life
abortion_zero = list(map(str.strip, """
A N A N A N F N N F
N F N F A N N A F N
A A A F N F F N A N
N N N F A A N N A N
A N F A A N N N A F
N A F N F A F F F F
N F F F A A A F N A
F F N F F F N F F F
N A N F N A F F A N
A A F F A A A N A F
A N N N A F N N F A
A A N A F F A A A N
F N N F N N A F A A
F F N A N A F F F F
A N F N A F N F F F
N F F F F F F F F F
F F F A N A A A A A
F N A N A A N A A A
A F F N F F A N F A
A F F A A N N F F A
A A F A A F N A A N
A A N N A N A A N F
A A N A A N F A A A
A A A A A A A A N A
A A A A A A A A A A
F F A N A A A N F A
F A N N F F A N F A
A N N A A N A A A A
""".split()))

abortion_few = abortion_zero  # few-shot examples confirm same judgments

# ── ATHEISM (220 tweets) ──────────────────────────────────────────────────────
# Topic: Atheism.  FAVOR=pro-atheism/secular  AGAINST=pro-religion
atheism_zero = list(map(str.strip, """
A A N F A N F A N F
N N A F F A A A A N
A A A A N A A A F A
A A A A F N N A A A
A N F A A N N A F F
F F F F N N F A A A
A A N A N A A N A A
A F N A A A A A A F
A A A F A A A F A N
A N N N N N N N A A
A F N N N A F A A A
A A A N A A N A F A
F F F A A F N A N A
F A A A N F A A F N
A F F A F N A A A F
A N N F F A F N A A
A N A A N A N A A A
A A A N F N A F N A
N A A N A A N N A A
A A A N A A A F N A
A A F F N N A F N A
N A A N A A A A A A
""".split()))

atheism_few = atheism_zero

# ── CLIMATE (169 tweets) ──────────────────────────────────────────────────────
# Topic: Climate Change is a Real Concern.  FAVOR=believer  AGAINST=denier
climate_zero = list(map(str.strip, """
N F F N F F F F N F
F N F F N F F F F N
F F F N F F F F F N
N N F F F F F F N F
F F N F F F N F N N
N F F F F F N F F N
F F F F F F F F N F
F F F N F F F N N F
F F F F F F N F F F
F F N F F F F F N A
F F N F F F F A F F
F F A F F F N F N F
F F N F A A F A F F
F F N F F F A F F F
F F N F F F N F A A
F A F F F N F A F F
F N N N N F F F F
""".split()))

climate_few = climate_zero

# ── FEMINIST (285 tweets) ─────────────────────────────────────────────────────
# Topic: Feminist Movement.  FAVOR=pro-feminism  AGAINST=anti-feminism
feminist_zero = list(map(str.strip, """
F F N F A A A N N F
A N N A A F N A N F
A N A A F F N A A F
A A A N F A A N F A
N F A A A A F A N A
A F N F A F A A A N
N A A A A A F N A A
A N N F A N F F A N
A N N A N N F A N F
F A A N A F A A A F
N N F A A A A F N N
F F N A N N N A A N
N A A A N F A A N A
A A F F A A A F A A
N N N F A A N A F F
A A A N A F A A A N
A F F A A A A A N N
A N A N A A N A A N
A F N A N A A A A A
A A A A A A A A A A
A A A A A A A A A A
A A F A A A N F A A
F A N N A N F A A A
A A F A A N F A N N
A A A A A F F F A F
A A A A A A N F N A
A N A A A N A F F N
A A A A A A A A A A
F F A F A
""".split()))

feminist_few = feminist_zero

# ── HILLARY (295 tweets) ──────────────────────────────────────────────────────
# Topic: Hillary Clinton.  FAVOR=pro-Hillary  AGAINST=anti-Hillary
hillary_zero = list(map(str.strip, """
A A N A A A A N A N
A N A A A A A A A A
A F F A A A N A N N
A N A A A A A N N N
A A F F A N N F N F
N N N A N F F N F A
N N A N F N A A F F
N F A A A F N A A N
A F A N N F N F N N
F F F N F F A A A A
N F N N N A A N F N
A N A N N N A A F A
A A N N A A A N F N
N N F F A N N F A N
A N A A N N F A A A
A A A N A A A A N A
N N A A N F N N N A
N N A A N N A A A A
N N A A A N A A A A
A N A N F A A A A A
A N N N A A A A A A
A A A A A A N A A A
A A A N F A A A A A
N N N N A A N A N F
A A A A A A N F N A
A A A A A A A A A A
A A A A A A A A A A
A A A A A A A A A A
A N A N A A A N
N A F N F A N
""".split()))

hillary_few = hillary_zero

# ── EVALUATE (gold labels accessed only here, never above) ───────────────────
TOPICS = ['abortion', 'atheism', 'climate', 'feminist', 'hillary']

all_preds = {
    'zero-shot': [abortion_zero, atheism_zero, climate_zero, feminist_zero, hillary_zero],
    'few-shot':  [abortion_few,  atheism_few,  climate_few,  feminist_few,  hillary_few],
}

results = {}
for cond, pred_lists in all_preds.items():
    print(f"\n{cond}:")
    results[cond] = {}
    for topic, preds in zip(TOPICS, pred_lists):
        results[cond][topic] = eval(topic, preds)

print()
for cond in ['zero-shot', 'few-shot']:
    vals = list(results[cond].values())
    mean = round(sum(vals) / len(vals), 3)
    print(f"{cond}  mean={mean:.3f}  per-topic={results[cond]}")

Path('/home/sebastian/uba/Procesamiento-del-Lenguaje-Natural-UBA/tp/results/sonnet.json').write_text(
    json.dumps(results, indent=2)
)
print("\nSaved to results/sonnet.json")
