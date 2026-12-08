# Automatic Generation of Building Descriptions from Images

Bachelor's thesis project, National University of Kyiv-Mohyla Academy,
Faculty of Informatics, 2026.
Author: Anna Kuznetsova · Supervisor: A. O. Ivaniuk, PhD

## Overview

Historic buildings in Kyiv are regularly lost to demolition, often because
they lack proper documentation. This project explores whether vision-language
models can help by generating architectural descriptions of buildings
directly from photos.

It compares several multimodal models in a zero-shot setting, then fine-tunes
the most practical one with QLoRA to produce structured, documentation-style
attributes. Since standard text metrics (BLEU, ROUGE) capture wording rather
than meaning, the project also introduces an attribute-based evaluation.

## Experiments

| # | Experiment | Models |
|---|---|---|
| 1 | Image–text similarity | CLIP ViT-B/32 |
| 2 | Zero-shot description generation | BLIP-large, Qwen3-VL-2B-Instruct, LLaVA-1.5-7B, InternVL3.5-4B |
| 3 | QLoRA fine-tuning for structured output | Qwen3-VL-2B-Instruct |

**Attribute-based evaluation.** Architectural attributes are extracted from
both the reference description and the model output, then compared. Reference
attributes are extracted with LLaMA-3.3-70B (via the Groq API); the fine-tuned
model's JSON output is parsed directly.

## Data

- **Kyiv test set.** 316 buildings collected from the
  [Renovation Map](https://renovationmap.org/map/?region=kyiv) of Kyiv, with
  descriptions translated into English (`description_en`, shortened to fit
  CLIP's 77-token limit, and `description_en_full`). All experiments use the
  same fixed test split of 64 buildings (seed 42), created by experiment 1
  and stored in `data/test_split_indices.json`. **The dataset itself is not
  redistributed.**
- **Fine-tuning data.** The public
  [OpenFacades dataset](https://huggingface.co/datasets/seshing/openfacades-dataset)
  (Liang et al., 2025), using its structured-label subset: 1,000 samples,
  split 90/10.

## Results

### Experiment 1: CLIP
Mean image–text cosine similarity on the test set: **0.261**
(median 0.265, range 0.196–0.327).

### Experiment 2: Zero-shot (64 test buildings)

| Model | Stories (acc) | Era (acc) | Condition (acc) | Material (F1) | Style (F1) | Macro avg |
|---|---|---|---|---|---|---|
| BLIP-large | 0.00 | 0.00 | 0.14 | 0.17 | 0.00 | 0.06 |
| Qwen3-VL-2B | 0.59 | 0.25 | 0.23 | **0.74** | 0.05 | 0.37 |
| LLaVA-1.5-7B | 0.24 | 0.25 | 0.27 | 0.65 | 0.17 | 0.32 |
| InternVL3.5-4B | **0.78** | **0.42** | **0.30** | 0.63 | **0.27** | **0.48** |

InternVL3.5-4B scored highest, but Qwen3-VL-2B was selected for fine-tuning:
it was competitive at half the size, which made fine-tuning feasible on a
single Colab GPU.

### Experiment 3: QLoRA fine-tuned Qwen3-VL-2B

| Building type (F1) | Surface material (F1) | Construction material (F1) | Age ±10 yrs (acc) | Floors (acc) | Macro avg |
|---|---|---|---|---|---|
| 0.36 | 0.52 | 0.58 | 0.32 | 0.92 | 0.54 |

Configuration: 4-bit NF4 quantization, LoRA r=16, α=32, dropout 0.05,
learning rate 1e-4, 2 epochs, effective batch size 8, trained on an NVIDIA L4.

**Note:** experiments 2 and 3 use different attribute sets (free-text versus
structured output), so their scores are not directly comparable.

## Repository structure

    notebooks/
      1_clip/          CLIP similarity; creates the fixed test split
      2_zero_shot/     one notebook per model
      3_lora/          QLoRA training on OpenFacades
      4_evaluation/    attribute-based evaluation (zero-shot and LoRA)
    data/              test split indices
    results/           evaluation reports and plots

## Running the notebooks

The notebooks were written for Google Colab (T4 GPU for zero-shot
experiments, L4 for fine-tuning).

1. Install dependencies: `pip install -r requirements.txt`
2. Upload the required input files to `/content/` (paths are set at the top
   of each notebook).
3. For the evaluation notebooks, add a `GROQ_API_KEY` in Colab's Secrets panel.
4. `eval_zeroshot_attributes` evaluates one model at a time; set the input
   file path to the model's results file.

## Notes and limitations

- **Lexical metrics are low by design.** Model outputs and reference
  descriptions differ strongly in style, which is why the attribute-based
  evaluation is the primary measure.
- **Small sample sizes for some attributes.** Many reference descriptions
  don't mention materials or floor counts, so those scores are computed on
  only 7–18 buildings.
- **Reference fields differ.** CLIP and BLIP are compared against the shorter
  `description_en`; the other models against `description_en_full`.
- **BLIP evaluation.** BLIP outputs were evaluated with an adapted version of
  the zero-shot evaluation notebook, separately for unconditional and
  prompted captions. The table shows unconditional captions.
- **LoRA inference code.** The script that applied the trained adapter to the
  Kyiv test set was not preserved. It loaded Qwen3-VL-2B-Instruct with the
  final LoRA checkpoint and ran the structured fine-tuning prompt over the 64
  test images with greedy decoding.
- **Dropped dataset.** An earlier version of the project built a second
  dataset from Kyiv's cadastral register of cultural heritage sites, matched
  with Google Street View images (described in the thesis, section 4.1). It
  was not used in the final experiments, and its code is not included.

## Acknowledgements

- The [Renovation Map](https://renovationmap.org) NGO, whose map of Kyiv's
  endangered buildings was the main data source.
- Liang et al. (2025), *OpenFACADES*, for the open facade dataset.
