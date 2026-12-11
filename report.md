---
title: Homework 4 -- Ukrainian School Math with Small LLMs
author: Liubenchuk Anastasiia
course: Artificial Intelligence · UCU
date: 2026-12-11
---

## 1. Data and validation

The dataset has 1526 train and 3561 test problems for grade 5, in Ukrainian, with 29 skills. In the EDA (notebook 01) I checked that train and test have the same skill proportions, with no duplicates or overlap, and that the statements are short (median 31 characters). Most problems are "compute" or "convert" tasks, so the hard part for a 4B model is exact arithmetic, not the text.

Because the metric is an exact string match, the answer format is important. I found a rule that holds for all 160 non-integer answers in train: if the statement contains a decimal comma, the answer is a decimal (`17.7`), otherwise it is a reduced fraction (`463/500`). My `canonical()` function uses this rule only to format the number that the model computed; it does not solve anything.

For validation I split train once: 30% stratified by skill with seed 42, which gives **458 validation problems** and 1068 train-part problems. All experiments use this split, and validation problems were never used for training or few-shot examples.

![Skills in train and test](images/skills_distribution.png)

## 2. Prompting experiments (notebooks 02 and 02b)

I compared Gemma-3-4B-it and MamayLM-Gemma-3-4B-IT with vLLM on Kaggle 2 × T4, in float32 (the T4 has no bfloat16 and Gemma 3 overflows in float16).

I tried three base strategies:

- **direct** — the model gives only the answer;
- **CoT** — the model reasons step by step and ends with `Відповідь: <число>`;
- **PoT (tool use)** — the model writes Python code that saves the result in `answer`, and I execute it in a separate process.

On top of CoT and PoT I tried 3-shot prompts and self-consistency (5 samples with T = 0.7 and a majority vote). For the 3-shot examples I let each model solve a small pool of train-part problems and kept only its own correct solutions of the same skill.

| strategy | Gemma | MamayLM |
|---|---|---|
| direct (0-shot) | 71.2 | 73.4 |
| CoT (0-shot) | 93.2 | 86.5 |
| PoT (0-shot) | 90.6 | 75.5 |
| CoT (3-shot) | 93.2 | **95.4** |
| PoT (3-shot) | 97.4 | 86.0 |
| CoT self-consistency@5 | 95.2 | 95.2 |
| PoT self-consistency@5 | **97.8** | 86.7 |
| CoT + PoT vote@10 | 97.4 | 93.4 |

*Validation accuracy, %.*

Direct answers are weak for both models. For Gemma PoT is the best, because the code removes its arithmetic mistakes (on 21 problems only PoT was correct, mostly decimals). MamayLM behaves the opposite way: its CoT is good, but its code is often wrong, so CoT wins on 59 problems. Few-shot examples gave the biggest improvement, and self-consistency added a little more. Mixing CoT and PoT votes did not help. The best prompting result is **Gemma, PoT 3-shot with self-consistency@5: 97.8%**.

![Accuracy per skill](images/per_skill_prompting.png)

In the error analysis, the 10 remaining errors were not arithmetic errors but errors of meaning: the fractional part of a mixed number, "by which number to reduce a fraction", and unit conversions in the wrong direction (for example, the model wrote that 1 dm = 10 m). Three of them are exactly one of the dataset's `typical_errors`.

There were two things that did not work. The first was a bug in my scorer: the executed code sometimes printed floats like `2.9619999999999997` for `296.2 / 100`, and these correct answers were counted as wrong. I fixed it and re-scored the saved outputs in notebook 02b: 44 predictions changed, Gemma PoT 0-shot went from 88.0% to 90.6%, and the ranking stayed the same (the table has the fixed numbers). The second problem was speed: the 3-shot prompt is about 5 times longer, the generation dropped from ~200 to 28–39 tokens/s, and the whole notebook took about 6.4 GPU hours only for validation. On the test set it would take about 8 more hours, so I decided to fine-tune Gemma to get the same quality with a short prompt.

## 3. Fine-tuning (notebooks 03 and 04)

As a teacher I used **Qwen/Qwen3-4B-Instruct-2507** (open model, Apache-2.0), only to create training data. With the same zero-shot PoT prompt it gets 95.2% on validation, which I only measured.

I prepared the training data in two parts. For distillation, the teacher wrote 4 solutions for every train-part problem; I executed each one and kept it only if the answer matched the gold answer (at most 2 per problem). This gave 2045 examples for 1034 of 1068 problems. For synthetic data, the teacher wrote new problems for every skill, using 6 random train-part statements as examples. After removing duplicates and copies of train/test statements I had 2041 problems; each was solved 4 times and kept only if at least 3 answers agreed (the agreed answer is the label), which left 1987.

When I looked at the teacher's mistakes, I saw that it often rounds when nobody asked (`4,9 + 5,8 → 11`). The agreement filter cannot catch a mistake that is repeated every time, so I measured the teacher's accuracy per skill on real train-part problems and used synthetic problems only for skills where it is at least 90%. This excluded D-ADD, D-MUL10, F-MIXED and D-SUB. I also removed all solutions that round when the statement does not ask for it (574 from the train part). The final sets are **A** with 1471 examples (train part only) and **B** with 2724 examples (A + 1253 synthetic).

Both models were trained in the same way, with Unsloth on one T4 in float16:

- LoRA with r = 16 and α = 16 on all attention and MLP layers of `google/gemma-3-4b-it`;
- loss only on the answer;
- 2 epochs, learning rate 2e-4 with a cosine schedule;
- effective batch 8, maximum length 1024.

Training took 26 minutes for A and 48 minutes for B. For evaluation I merged the adapter and used the **zero-shot** PoT prompt.

| model / strategy | validation accuracy |
|---|---|
| Gemma, PoT 0-shot, no fine-tuning | 90.6% |
| Gemma, PoT 3-shot, self-consistency@5 (best prompting) | 97.8% |
| fine-tuned A, PoT 0-shot, greedy | 96.9% |
| fine-tuned B, PoT 0-shot, greedy | 98.5% |
| fine-tuned B, PoT 0-shot, self-consistency@5 | **99.3%** |

![Training loss](images/training_loss.png)

Model B with one greedy sample is already better than the best prompting result, and it is about 7 times faster (193 s instead of 1404 s on validation). The synthetic data gave **+1.6 points** (A vs B), mostly on AVG, MOTION, N-DIVTEST, D-MUL10 and P-PCT. It was not better on every skill, though: on U-LEN model B made two more mistakes than A (14/17 instead of 16/17). With self-consistency only 3 errors of 458 are left. All three are unit conversions in the wrong direction (`320 dm → 3200 m`), and all of them are the `wrong_direction` typical error from the dataset.

I published model B on Hugging Face: [saudeawd/gemma-3-4b-it-ukr-school-math-pot-lora](https://huggingface.co/saudeawd/gemma-3-4b-it-ukr-school-math-pot-lora). It has the LoRA adapter, a model card (base model, data, how the synthetic data was made, training setup, validation accuracy) and the training data.

## 4. Final submission and leaderboard

For the test set I used model B with the zero-shot PoT prompt (notebook 05). As a sanity check the same run gave exactly 98.5% on validation again. For 96% of the test problems all 5 samples agreed.

| file | strategy | validation | public score |
|---|---|---|---|
| `submission.csv` | B, self-consistency@5 | 99.3% | **0.99531** |
| `submission_greedy.csv` | B, greedy | 98.5% | 0.99250 |

The public scores are close to validation, so the split was a good estimate. Both files are selected as final and are saved in [`submissions/`](https://github.com/saudeawd/ucu-ai-hw4/tree/main/submissions).

## 5. How to reproduce

All notebooks are in [`notebooks/`](https://github.com/saudeawd/ucu-ai-hw4/tree/main/notebooks). I ran them on Kaggle with GPU T4 × 2 and Internet on. Each notebook takes the competition data and the outputs of the previous notebooks as inputs.

| notebook | what it does | inputs | time |
|---|---|---|---|
| `01_eda_and_split` | EDA, helper module `mathutils.py`, validation split | data | CPU, ~1 min |
| `02_prompting` | 8 strategies × 2 models on validation | 01 | ~6.4 h |
| `02b_rescore` | re-scoring after the scorer fix, figures | 01, 02 | CPU, ~2 min |
| `03_teacher_data` | Qwen3 solutions and synthetic problems | 01 | ~45 min |
| `04_finetune` | training A and B, evaluation, publishing (secret `HF_TOKEN`) | 01, 03 | ~2 h |
| `05_final_submission` | test predictions with model B | 01, 04 | ~2 h 45 min |

To reproduce only the final result, it is enough to run 01, 03, 04 and 05.

Only Gemma answered the test problems, Qwen3 was only a teacher, no proprietary LLMs or external copies of the dataset were used, and nothing was tuned on the test set. The T4 fix for the vLLM attention kernel is based on vLLM issue #36802.

The code was written with the help of an AI assistant (Claude).
