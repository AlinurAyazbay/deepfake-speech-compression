# Detecting synthetic speech after audio compression

Individual course project (Dec 2026), Alinur Ayazbay.

**Question.** Speech deepfake detectors are usually tested on clean audio, but real recordings reach them after lossy compression in messengers, streaming and calls. How much do common codecs change detection on speakers and attack systems never seen in training?

**Data.** [ASVspoof 5](https://zenodo.org/records/14498691), Track 1. The notebook streams a reproducible subset from Zenodo (the full corpus is 142 GB); the selected clip IDs are in `results/selected_clip_ids.csv`. Audio is not included in this repository.

## Method
- 2,000 clean training clips; 800 uncompressed evaluation clips from unseen speakers and 16 unseen attack systems.
- **Paired test:** the same 800 clips are re-encoded with MP3 (64 and 16 kbit/s), AAC (32 kbit/s) and Opus (24 and 8 kbit/s), so differences cannot come from different speakers or sentences.
- Two detectors on log-Mel features: logistic regression on pooled statistics and a small CNN (PyTorch).
- EER with bootstrap 95% CIs (paired for changes vs clean), plus false alarms and misses at a threshold frozen on the development set.

## Results

| Condition | CNN EER | Note |
|---|---|---|
| Clean | 22.6% | logistic regression near chance (44.5%) |
| MP3 64k, AAC 32k, Opus 24k / 8k | within 1 point of clean | |
| MP3 16 kbit/s | **43.3%** (+20.6 points, 95% CI 17.4-23.5) | every synthetic clip accepted as genuine at the dev threshold |
| Opus 8 kbit/s | about the same EER | false alarms on genuine speech **15% -> 69%** |

**Takeaway:** codec effects are codec-specific, can push scores in either direction, and can be invisible in EER while severe at a fixed operating threshold. Report both error types next to EER.

## Files
- `synthetic_speech_compression.ipynb` – full pipeline (Colab, T4 GPU, about 20-40 min)
- `report.pdf` – written report
- `figures/`, `results/` – outputs of the run used in the report
