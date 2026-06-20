# DysLex-Probe: Surface-Controlled Cross-Lingual Probing of Multilingual LLMs

**Probing Cross-Lingual Lexical Representations in Multilingual Large Language Models: A Surface-Controlled Evaluation for Low-Resource Bangla Dyslexia Screening**

B.Sc. thesis, Department of Computer Science and Engineering, BRAC University (2026).

---

## Overview

Dyslexia screening in low-resource languages is constrained by the scarcity of clinicians, validated test batteries, and labelled corpora. Bangla (230M+ speakers) has no widely deployed dyslexia screener. This project asks whether the cross-lingual structure already encoded in **frozen multilingual LLMs** can transfer phonological/lexical knowledge from a high-resource source (English) to a low-resource target (Bangla) — without any fine-tuning or clinical data.

We probe **four publicly released models** spanning the four dominant pretraining recipes, extract per-layer hidden states, train linear probes, and run causal ablation to locate where (and whether) transferable information lives.

| Model | Architecture | Pretrain langs | Bangla coverage | Layers | Hidden | Params |
|---|---|---|---|---|---|---|
| XLM-RoBERTa large | masked encoder | 100 | explicit | 24 | 1024 | 0.56B |
| Llama 3.1 8B | causal decoder | mostly English | minimal | 32 | 4096 | 8B |
| BLOOM 7B1 | causal decoder | 46 | explicit (ROOTS) | 30 | 4096 | 7.1B |
| mT5 XL | encoder-decoder | 101 | explicit | 24 (enc) | 2048 | 3.7B (enc 1.67B) |

## Key findings

- **3 of 4 standard phonological probing tasks fail surface-feature sanity checks.** Voicing labels are recoverable from the first character alone; orthography and syllable-count probes do not beat a 5-feature character-statistic baseline. Apparent cross-lingual phonological signal in such tasks largely reflects character statistics or token identity.
- **Only real-vs-pseudoword discrimination survives length matching.** After 1:1 character-length controls, all four models gain +0.20–0.30 Bangla F1 over surface baselines on this task.
- **Pretraining coverage beats scale.** On the surviving task, **BLOOM 7B1 reaches 0.92 F1** and a **0.56B XLM-R reaches 0.86 F1** on zero-shot EN→BN transfer, while **Llama (0.63 F1)** and **mT5 (0.60 F1)** collapse to surface-baseline level.
- **mT5 uniquely localises the signal.** Causal forward-hook ablation of ~10 ranked encoder units selectively impairs Bangla transfer by 0.11–0.14 F1 across probed depths, with two persistent "backbone" units (782, 1880); BLOOM and XLM-R distribute the information.
- **Methodology contribution:** surface-matched stimuli plus native-verified labels are the minimum standard for any clinical probing of multilingual LLMs.

## Repository structure

Each model lives in its own self-contained folder with the shared stimulus CSV, a notebook, and its results/plots.

```
.
├── Dyslexia-XLM-R/      # XLM-RoBERTa large experiments
├── dyslexia-LLM/        # Llama 3.1 8B experiments
├── dyslexia-bloom/      # BLOOM 7B1 experiments
├── dyslexia-mt5/        # mT5 XL experiments + four-model aggregation
└── README.md
```

Each folder contains:

- `main.ipynb` — full pipeline for that model (extraction → probing → transfer → RSA → ablation).
- `dyslex_probe_stimuli_clean.csv` — the 440-item stimulus dataset (shared copy).
- `results_*.csv` — per-task probing, transfer, RSA, and ablation outputs.
- `plots_*.png` — figures.

`dyslexia-mt5/` additionally aggregates all four models:

- `comparison_four_models.md` / `.xlsx` — the consolidated cross-model report.
- `plots_four_models_*.png`, `plots_thesis_summary.png/.pdf` — summary figures.

## Dataset

`dyslex_probe_stimuli_clean.csv` — **440 stimuli (220 English + 220 Bangla)**, 18 metadata columns, across 7 task categories: minimal pairs, pseudowords, real words, multisyllabic words, phoneme-grapheme items, rhyme pairs, and sentences, plus cross-lingual concept-matched pairs (e.g. *water* ↔ *পানি*). Bangla items are grounded in the difficulty patterns documented in a University of Dhaka Master's dissertation and were checked by a native speaker for orthographic validity.

## Method

1. **Representation extraction** — mean-pooled per-layer encoder hidden states from each frozen model (EOS excluded), saved as `.npy`.
2. **RQ1 — In-language English probing** — per-layer linear probes (Logistic Regression / Ridge, 5-fold CV) for voicing, real-vs-pseudoword, orthographic transparency, and syllable count.
3. **RQ2 — Cross-lingual transfer** — frozen EN-trained probes evaluated zero-shot on Bangla, plus Representational Similarity Analysis (RDM Spearman, top-1 EN→BN retrieval).
4. **RQ3 — Causal ablation** — rank units by probe weight, zero the top-K via a forward hook, and measure Bangla-specific degradation against random-unit controls.
5. **Sanity controls** — first-character lookup, surface-feature baselines, and 1:1 length matching to separate genuine lexical signal from surface form.
6. **mT5 localisation** — depth scan and top-unit Jaccard overlap to test whether the cross-lingual signal is localised or distributed.

## Requirements

- Python 3.10+
- `torch`, `transformers`, `scikit-learn`, `numpy`, `pandas`, `scipy`, `matplotlib`, `tqdm`
- A CUDA GPU (experiments run in `bfloat16`; the larger models need ~16 GB VRAM)

## How to run

1. Open the `main.ipynb` inside any model folder.
2. Run the cells top-to-bottom: this extracts representations, runs probing/transfer/RSA, and writes `results_*.csv` + plots.
3. To reproduce the cross-model comparison, run `dyslexia-mt5/main.ipynb` (its later cells load all four models' saved results and regenerate `comparison_four_models.md`).

Model weights are downloaded from Hugging Face on first run and used in a frozen, read-only manner — no fine-tuning, no weight redistribution.

## Ethics

This study uses no human participants, no clinical data, and no personally identifying information. All model weights are publicly released and used frozen under their published licenses. No clinical claim is made; the screening application is positioned as future, supervised clinical research.

## Authors

Ayesha Siddika · Nazmoon Nahar Aka · Mashrafi Rahman · Hasan Mohammad Sayem
Supervisors: Dr. Farig Yousuf Sadeque · Md. Tanzim Reza
Department of Computer Science and Engineering, BRAC University

## Citation

```bibtex
@thesis{siddika2026dyslexprobe,
  title  = {Probing Cross-Lingual Lexical Representations in Multilingual Large Language Models: A Surface-Controlled Evaluation for Low-Resource Bangla Dyslexia Screening},
  author = {Siddika, Ayesha and Nahar Aka, Nazmoon and Rahman, Mashrafi and Sayem, Hasan Mohammad},
  school = {BRAC University},
  year   = {2026},
  type   = {B.Sc. thesis}
}
```
