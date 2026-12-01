# Aika: experimental logs, question bank, reference answers and code for evaluating local LLMs in science education

Data and code supporting the paper:

> C. Lovon Huallpa, G. Mendoza Catari, E. D. Velasquez and V. Yana-Mamani, "When Similarity Is Not Enough: Evaluating Local Large Language Models for Science Education," ICALTER 2026.

Department of Systems Engineering and Computer Science, National University of Moquegua (UNAM), Ilo, Peru.

## Overview

Aika is a Flask web application that serves as a course assistant for *Biology and Environment* (IS-127) and runs language models locally through Ollama. This record contains everything needed to inspect, re-analyse or reproduce the model comparison reported in the paper:

- 4 local models of about 8B parameters (Q4_K_M): Ministral 3, Qwen3, DeepSeek-R1 and Llama 3.1.
- 16 biology questions (P001–P016), each with a reference answer.
- 10 repetitions per question and model (seed = 42 + k − 1, k = 1…10), giving 640 measured runs.
- 1 warm-up run per model and question (64 runs). Warm-up runs absorb model loading time and are excluded from every analysis.
- Model order within each question counterbalanced with a 4 × 4 Williams Latin square.

## Files

| File | Content |
|---|---|
| `experimentos.json` | Complete log of the 704 runs (640 measured + 64 warm-up): prompts, reference answers, system prompt, generation options, visible answer and reasoning stored separately, timings, Ollama counters, CPU/RAM/VRAM, GPU temperature, and the automatic metrics (ROUGE-L, cosine similarity, Flesch Reading Ease). |
| `Preguntas y respuestas.xlsx` | Question bank: the 16 questions (P001–P016) exactly as sent to the models, with their reference answers. |
| `app.py` | Source code of Aika v3.3.1 (Flask + Ollama), including the system prompt and the "paper profile" that fixes the experimental settings. |
| `salida_articulo.zip` | Outputs used in the paper: statistical report, per-answer compliance labels, AUC per criterion, tables (CSV and LaTeX) and figures (PDF and PNG). |
| `figuras_tablas_articulo.py` | Analysis script that reads `experimentos.json` and regenerates every table, figure and statistic in `salida_articulo`. |

### Contents of `salida_articulo.zip`

| File | Content |
|---|---|
| `informe_estadistico.txt` | Friedman and Wilcoxon–Holm tests, truncation, execution-order and GPU-temperature models, AUC per criterion and pooled AUC. |
| `criterios_por_respuesta.csv` | Verifiable-criterion label for each measured answer, together with its ROUGE-L F1 and cosine similarity. |
| `auc_por_criterio.csv` | AUC and 95 % CI (two-stage bootstrap) for each criterion. |
| `tabla_*.csv`, `tabla_*.tex` | Tables of the paper. |
| `tabla_orden_temperatura.csv` | Effect of execution position and GPU temperature on speed and latency. |
| `fig*.pdf`, `fig*.png` | Figures of the paper. |

## Experimental setup

| Item | Value |
|---|---|
| Hardware | Intel Core i5-10400, 32 GB RAM, AMD Radeon RX 6600 XT 8 GB, Windows 10 (64-bit) |
| Software | Ollama 0.40.19 (Vulkan backend), Python 3.13.7, Flask 3.1.3, Requests 2.33.1, psutil 7.2.2 |
| Models (Ollama tag, digest prefix) | `ministral-3:8b` 87fdbf18 · `qwen3:8b` 500a1f06 · `deepseek-r1:8b` 6995872b · `llama3.1:8b` 46e0c10c |
| Generation options | temperature 0.2, top_p 0.9, top_k 40, repeat_penalty 1.1, num_ctx 8192, num_predict 7680, num_gpu 99 |
| Reasoning | Native reasoning enabled (`think = true`) for Qwen3 and DeepSeek-R1; Ministral 3 and Llama 3.1 have no reasoning mode |
| Embedding model | `nomic-embed-text` (digest prefix 0a109f42), prefix `search_document: ` |
| Context isolation | Each run receives only the system prompt and the question, with no chat history |

## Structure of `experimentos.json`

The JSON keys are in Spanish because the Aika interface depends on them. The main fields are:

- `experimentos[]`: one entry per question.
  - `prompt_id`, `prompt`, `referencia`, `referencia_sha256`: question and reference answer.
  - `system_prompt`, `system_prompt_sha256`: system prompt used.
  - `opciones`, `configuracion`: generation options and design. `configuracion.fila_latina` is the Latin-square row.
  - `modelos_info`, `hardware`, `software`: model metadata (digest, quantization), equipment and versions.
  - `ejecuciones[]`: one entry per run.
- Fields of each run in `ejecuciones[]`:
  - `modelo_tag`, `repeticion`, `seed`, `es_warmup`, `posicion_en_orden`: run identification. Warm-up runs have `es_warmup = true`.
  - `respuesta`: visible answer. `pensamiento`: native reasoning, stored separately.
  - `tiempo_total_s`, `ttft_s`, `ttft_contenido_s`: total time, time to first token and time to first visible text.
  - `ollama`: raw Ollama counters (durations in nanoseconds; `done_reason = "length"` marks a run that reached `num_predict`).
  - `metricas`: derived metrics, such as generation speed in tokens per second.
  - `recursos`: CPU, RAM, allocated VRAM, the processor reported by Ollama, and GPU temperature before and after the run.
  - `auto`: automatic quality metrics (`rouge_l`, `relevancia.coseno`, `legibilidad`).

## Reproducing the analysis

```bash
pip install numpy pandas scipy statsmodels matplotlib
python figuras_tablas_articulo.py
```

Run the script in a folder that also contains `experimentos.json`. It recreates the contents of `salida_articulo`. Similarity and readability are summarised on non-truncated answers of the 14 questions answered by all four models: P013 is excluded because its reference is only "9:3:4", and P014 because DeepSeek-R1 produced no visible text.

## Reproducing the runs

1. Install Ollama 0.40.19 and pull the models: `ollama pull ministral-3:8b qwen3:8b deepseek-r1:8b llama3.1:8b nomic-embed-text`. Check the model digests against the table above.
2. Install the Python dependencies (`pip install flask requests psutil`) and start Aika: `python app.py`. Then open http://127.0.0.1:8000.
3. In **Compare models** mode, enter each question from `Preguntas y respuestas.xlsx` with its reference answer, in order P001–P016. The paper profile in `app.py` fixes every setting listed above: 10 repetitions, warm-up and the Williams model order.
4. Export the results as JSON or CSV from the interface.

Absolute times depend on the hardware. Even with the same seeds, generated text may differ slightly across GPUs or Ollama versions because of floating-point arithmetic.

## License

- Data, questions and reference answers: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The reference answers are adapted from *Biology 2e* by M. A. Clark, J. Choi and M. Douglas (OpenStax, Rice University, 2018), licensed under CC BY 4.0: https://openstax.org/details/books/biology-2e
- Code (`app.py`, `figuras_tablas_articulo.py`): MIT License.

## How to cite

C. Lovon Huallpa, G. Mendoza Catari, E. D. Velasquez and V. Yana-Mamani, "Aika: Experimental logs, question bank, reference answers and code for evaluating local LLMs in science education," Zenodo, 2026, doi: 10.5281/zenodo.XXXXXXX.

## Contact

Cristhian Lovon Huallpa — 2021204086@unam.edu.pe
