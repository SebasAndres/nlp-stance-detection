# TP: Evolución de técnicas de NLP para Stance Detection

Trabajo Práctico de **Procesamiento del Lenguaje Natural (FCEyN UBA, 1er cuatrimestre 2026)**.

Evalúo la evolución del NLP para la tarea de **stance detection** sobre el benchmark **SemEval-2016 Task 6**, comparando métodos clásicos, fine-tuning de Transformers y prompting de LLMs (zero-shot, few-shot y few-shot con RAG).

**Métrica:** macro-F1 sobre FAVOR y AGAINST (métrica oficial SemEval-2016).
**Modo de evaluación:** in-topic — entreno y evalúo un clasificador independiente por tópico, sobre sus splits predefinidos train/val/test.

---

## Resultados

| Método | abortion | atheism | climate | feminist | hillary | **Media** |
|--------|----------|---------|---------|----------|---------|-----------|
| Naive Bayes | 0.403 | 0.421 | 0.423 | 0.406 | 0.368 | **0.404** |
| SVM + TF-IDF | 0.646 | 0.527 | 0.417 | 0.553 | 0.549 | **0.538** |
| SVM + GloVe | 0.489 | 0.569 | 0.391 | 0.454 | 0.506 | **0.482** |
| Cardiff RoBERTa (fine-tuned) | 0.580 | 0.720 | 0.437 | 0.604 | 0.715 | **0.611** |
| Gemma-4-31B zero-shot | 0.669 | 0.781 | 0.737 | 0.759 | 0.817 | **0.753** |
| Gemma-4-31B few-shot | 0.660 | 0.782 | 0.886 | 0.781 | 0.815 | **0.785** |
| GPT-OSS-120B zero-shot | 0.552 | 0.748 | 0.833 | 0.693 | 0.772 | **0.720** |
| GPT-OSS-120B few-shot | 0.588 | 0.724 | 0.756 | 0.719 | 0.751 | **0.708** |
| GPT-OSS-120B few-shot-RAG | 0.621 | 0.706 | 0.754 | 0.699 | 0.761 | **0.708** |
| Claude Sonnet 4.6 zero-shot | 0.716 | 0.547 | 0.711 | 0.396 | 0.448 | **0.564** |

![Comparación de métodos](results/comparison_bar.png)
![F1 por tópico](results/comparison_heatmap.png)

El informe completo, con el análisis de cada resultado, está en [`informe/informe.pdf`](informe/informe.pdf).

---

## Estructura

```
tp/
├── notebooks/
│   ├── 01_classic.ipynb   # TF-IDF, GloVe, Naive Bayes, LogReg, SVM
│   ├── 02_bert.ipynb      # Fine-tuning cardiffnlp/twitter-roberta-base
│   └── 03_llms.ipynb      # Gemma-4-31B y GPT-OSS-120B vía OpenRouter (zero-shot, few-shot, few-shot-RAG)
├── classify_sonnet.py     # Clasificación ciega con Claude Sonnet 4.6 (sin API, vía Claude Code)
├── dataset/
│   ├── build.py           # Carga de splits por tópico
│   └── semeval2016/       # Datos crudos (5 tópicos × train/val/test)
├── results/               # JSON con métricas por modelo y PNGs de comparación
├── informe/
│   ├── informe.tex
│   ├── informe.pdf
│   └── references.bib
└── .claude/skills/eval-stance/  # Skill que usé para correr la evaluación de Sonnet
```

---

## Dataset

Uso SemEval-2016 Task 6, distribuido vía [TweetEval](https://github.com/cardiffnlp/tweeteval). Son 4.163 tweets en inglés con tres etiquetas: **FAVOR**, **AGAINST**, **NONE**, sobre cinco tópicos: abortion, atheism, climate, feminist, hillary.

```python
from dataset.build import load_in_topic
topic_data = load_in_topic()  # dict: topic -> {train, val, test}
```

---

## Enfoques

### 1. Métodos Clásicos (`01_classic.ipynb`)
Vectorizo con **TF-IDF** (`ngram_range=(1,2)`) y con **GloVe-Twitter-100** (promedio de embeddings), y entreno Naive Bayes, Regresión Logística y SVM lineal sobre cada representación. Uso `class_weight="balanced"` para compensar el desbalance entre clases.

### 2. Transformers (`02_bert.ipynb`)
Hago full fine-tuning de `cardiffnlp/twitter-roberta-base` (RoBERTa preentrenado en 58M tweets), con una cabeza lineal sobre el token `[CLS]`. Entreno con AdamW, `lr=2e-5`, batch size 16, 3 épocas, un modelo por tópico.

### 3. LLMs (`03_llms.ipynb` + `classify_sonnet.py`)
Evalúo tres modelos fundacionales sin fine-tuning, prompteados en batch:

- **Gemma-4-31B** y **GPT-OSS-120B** (vía OpenRouter): comparo zero-shot (solo definición de tarea) contra few-shot (3 ejemplos fijos del train, uno por clase). Para GPT-OSS agrego además una variante few-shot-RAG, donde elijo los 3 ejemplos por similitud coseno TF-IDF contra cada tweet a clasificar en vez de fijarlos aleatoriamente.
- **Claude Sonnet 4.6**: lo evalúo en modo zero-shot, clasificando a ciegas (sin ver las etiquetas de test) directamente desde una sesión de Claude Code, usando el skill `eval-stance`.

---

## Referencias

- Mohammad et al. (2016). SemEval-2016 Task 6: Detecting Stance in Tweets.
- Pennington, Socher y Manning (2014). GloVe: Global Vectors for Word Representation.
- Barbieri et al. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification.
- Gemma Team, Google (2025). Gemma 3 Technical Report.
