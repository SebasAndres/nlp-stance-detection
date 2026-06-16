# TP: Stance Detection — SemEval-2016 Task 6

Clasificación de tweets en tres posturas (FAVOR / AGAINST / NONE) sobre cinco tópicos
(abortion, atheism, climate, feminist, hillary) usando métodos clásicos, BERT y LLMs.

**Métrica principal:** macro-F1 (métrica oficial de SemEval-2016).  
**Evaluación:** modo `in_topic` — un clasificador por tópico, splits predefinidos train/val/test.

---

## Dataset

`tp/dataset/semeval2016/` — SemEval-2016 Task 6 vía TweetEval.  
~2600 ejemplos de train repartidos en 5 tópicos. Labels: 0=NONE, 1=AGAINST, 2=FAVOR.

```python
from dataset.build import load_in_topic, load_cross_topic, load_all
```

---

## Etapa 1 — Métodos Clásicos

Representación: **TF-IDF** con n-gramas (1,2), sin filtrar stopwords (hashtags son informativos).  
Preprocesamiento mínimo: normalizar `@user` y URLs como tokens especiales.

| Modelo | Justificación |
|--------|--------------|
| Naive Bayes multinomial | Baseline generativo (clase 2) |
| Logistic Regression | Discriminativo, buena regularización (clase 2) |
| SVM lineal (`LinearSVC`) | Estado del arte pre-deep learning en texto (clase 2) |

**Mejora dentro de esta etapa:** reemplazar TF-IDF por word embeddings estáticos promediados
(Word2Vec / FastText, clase 3). Se vectoriza cada tweet como el promedio de los embeddings de sus
tokens y se le pasa al mismo SVM. FastText es preferible acá: maneja OOV por subwords, lo que
ayuda con los typos y abreviaciones típicos de Twitter.

**Lo que no aplica acá — RNN y Seq2seq (clase 4):** las RNNs/LSTMs/GRUs procesan secuencias y
pueden usarse como encoder para clasificación (tomando el último hidden state). Seq2seq
(encoder-decoder) es para tareas generativas (traducción, resumen) — stance detection es
clasificación de secuencia, así que el decoder no aplica. Estos modelos quedan conceptualmente
entre esta etapa y BERT; no los implementamos como etapa separada porque BERT los supera y
reduce el overhead.

---

## Etapa 2 — BERT

Fine-tuning de un encoder-only Transformer usando el token `[CLS]` + cabeza lineal de clasificación (clase 5).

| Modelo | Justificación |
|--------|--------------|
| `cardiffnlp/twitter-roberta-base` | RoBERTa pre-entrenado en tweets, mismo lab que TweetEval |
| `bert-base-uncased` | Alternativa más simple si se necesita comparación directa |

---

## Etapa 3 — LLMs

Clasificación sin fine-tuning mediante prompting estructurado.

| Estrategia | Descripción |
|------------|-------------|
| Zero-shot | Prompt con definición de las tres clases + tweet |
| Few-shot (3-shot) | Un ejemplo por clase en el prompt |

Interesante comparar aquí: con 355–620 ejemplos de train por tópico, el LLM zero-shot puede
competir con los métodos clásicos entrenados.

---

## Análisis secundario — Cross-topic

Entrenar en 4 tópicos y evaluar en el quinto (leave-one-out). Mide generalización entre temas.
Los métodos clásicos caen a F1 ≈ 0.33 (baseline aleatorio) en este modo; BERT y LLMs degradan
menos porque sus representaciones son más transferibles.

---

## Estructura del proyecto

```
tp/
├── README.md
├── dataset/
│   ├── build.py
│   └── semeval2016/
├── classical/       # Etapa 1
├── bert/            # Etapa 2
└── llm/             # Etapa 3
```

---

## Referencias

- Mohammad, S. et al. (2016). SemEval-2016 Task 6: Detecting Stance in Tweets.
- Barbieri, F. et al. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification.
- Devlin, J. et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.
