---
name: eval-stance
description: Evaluate the current Claude Code model on SemEval-2016 stance detection by classifying tweets inline — no API key needed. Reads dataset files directly, classifies in batches, computes macro-F1, and saves to results/<model>.json. Invoke as /eval-stance.
---

You (Claude Code) ARE the model being evaluated. Classify the tweets yourself by reading
the dataset files directly. No API calls, no keys required.

The current model is claude-sonnet-4-6 → save to `results/sonnet.json`.

## Process

### 1. Load data

For each of the 5 topics (abortion, atheism, climate, feminist, hillary), read:
- `dataset/semeval2016/<topic>/test_text.txt`   — one tweet per line
- `dataset/semeval2016/<topic>/test_labels.txt` — one label per line (0=NONE, 1=AGAINST, 2=FAVOR)
- `dataset/semeval2016/<topic>/train_text.txt`  — for few-shot examples
- `dataset/semeval2016/<topic>/train_labels.txt`

### 2. Load existing results (resume support)

Read `results/sonnet.json` if it exists. Skip any (topic, condition) pair already present.

### 3. Classify — zero-shot

For each topic, classify all test tweets in batches of 20.

For each batch, reason directly about each tweet's stance toward the topic.
Output your classifications as a JSON array:
```
[{"tweet-id": <line_index>, "stance": "FAVOR"|"AGAINST"|"NONE"}, ...]
```

The stance definitions:
- FAVOR: the author supports or agrees with the topic
- AGAINST: the author opposes or disagrees with the topic
- NONE: no clear stance, neutral, or off-topic

After each batch, merge predictions into the running dict for that topic.

### 4. Classify — few-shot

Repeat step 3, but prepend 3 labeled examples to each batch prompt
(one per class, sampled from train — pick the first FAVOR, AGAINST, NONE
examples in the train file for reproducibility).

### 5. Save incrementally

After finishing each (topic, condition) pair, write the updated results to
`results/sonnet.json`:
```json
{
  "zero-shot": {"abortion": 0.xxx, "atheism": 0.xxx, ...},
  "few-shot":  {"abortion": 0.xxx, "atheism": 0.xxx, ...}
}
```

Compute macro-F1 with this Python snippet (run via Bash):
```python
from sklearn.metrics import f1_score
labels = ["FAVOR","AGAINST","NONE"]
label_map = {"0":"NONE","1":"AGAINST","2":"FAVOR"}
# build y_true and y_pred lists, then:
f1 = f1_score(y_true, y_pred, average='macro', labels=['FAVOR','AGAINST'])
```

### 6. Summary

Print a table with zero-shot and few-shot macro-F1 per topic and mean.
