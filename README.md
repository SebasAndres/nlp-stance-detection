# TP: Evolución de técnicas de NLP para Stance Detection

Trabajo Práctico de la materia **Procesamiento del Lenguaje Natural (FCEyN UBA, 1er cuatrimestre 2026)**.

Evalúa la evolución del NLP para la tarea de **stance detection** sobre el benchmark **SemEval-2016 Task 6**, comparando métodos clásicos, fine-tuning de Transformers y prompting de LLMs.

**Métrica:** macro-F1 sobre FAVOR y AGAINST (métrica oficial SemEval-2016).  
**Modo de evaluación:** in-topic — un clasificador independiente por tópico, splits predefinidos train/val/test.

---

## Resultados

| Método | abortion | atheism | climate | feminist | hillary | **Media** |
|--------|----------|---------|---------|----------|---------|-----------|
| Naive Bayes | 0.403 | 0.421 | 0.423 | 0.406 | 0.368 | **0.404** |
| LogReg + TF-IDF | 0.619 | 0.524 | 0.396 | 0.535 | 0.576 | **0.530** |
| SVM + TF-IDF | 0.646 | 0.527 | 0.417 | 0.553 | 0.549 | **0.538** |
| SVM + GloVe | 0.489 | 0.569 | 0.391 | 0.454 | 0.506 | **0.482** |
| Cardiff RoBERTa | 0.580 | 0.720 | 0.437 | 0.604 | 0.715 | **0.611** |
| Gemma-4-31B zero-shot | 0.669 | 0.781 | 0.737 | 0.759 | 0.817 | **0.753** |
| Gemma-4-31B few-shot | 0.660 | 0.782 | 0.886 | 0.781 | 0.815 | **0.785** |

![Comparación de métodos](results/comparison_bar.png)
![F1 por tópico](results/comparison_heatmap.png)

---

## Estructura

```
tp/
├── notebooks/
│   ├── 01_classic.ipynb   # TF-IDF, GloVe, Naive Bayes, LogReg, SVM
│   ├── 02_bert.ipynb      # Fine-tuning cardiffnlp/twitter-roberta-base
│   └── 03_llms.ipynb      # Gemma-4-31B via OpenRouter (zero-shot y few-shot)
├── dataset/
│   ├── build.py           # Carga de splits por tópico
│   └── semeval2016/       # Datos crudos (5 tópicos × train/val/test)
├── results/               # JSON con métricas y PNGs de comparación
├── informe.tex            # Informe en formato paper
└── references.bib
```

---

## Dataset

SemEval-2016 Task 6 distribuido via [TweetEval](https://github.com/cardiffnlp/tweeteval). 4.163 tweets en inglés con tres etiquetas: **FAVOR**, **AGAINST**, **NONE**. Cinco tópicos: abortion, atheism, climate, feminist, hillary.

```python
from dataset.build import load_in_topic
topic_data = load_in_topic()  # dict: topic -> {train, val, test}
```

---

## Enfoques

### 1. Métodos Clásicos (`01_classic.ipynb`)
- **TF-IDF** con `ngram_range=(1,2)` + Naive Bayes / LogReg / SVM lineal
- **GloVe-Twitter-100** (promedio de embeddings) + SVM lineal
- `class_weight="balanced"` para compensar desbalance entre clases

### 2. Transformers (`02_bert.ipynb`)
- Full fine-tuning de `cardiffnlp/twitter-roberta-base` (RoBERTa preentrenado en 58M tweets)
- Cabeza lineal sobre token `[CLS]`, AdamW lr=2e-5, 3 épocas, batch size 16

### 3. LLMs (`03_llms.ipynb`)
- **Gemma-4-31B** (Google) via OpenRouter, sin fine-tuning
- Inferencia en batch con retry ante rate limits
- Zero-shot: solo definición de la tarea
- Few-shot (3-shot): un ejemplo por clase del split de train

---

## Referencias

- Mohammad et al. (2016). SemEval-2016 Task 6: Detecting Stance in Tweets.
- Barbieri et al. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification.
- Vaswani et al. (2017). Attention Is All You Need.
- Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.
