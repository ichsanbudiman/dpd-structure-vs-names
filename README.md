# dpd-structure-vs-names

SHAP-based attribution analysis of LLMs for design pattern detection under identifier shift. This project investigates whether code language models rely more on **structural patterns** (syntax, keywords) or **identifier names** when classifying Java design patterns.

## Overview

The project uses SHAP (SHapley Additive exPlanations) to explain predictions of fine-tuned transformer models on a design pattern detection (DPD) task. By testing across multiple **dataset variants**—from raw source code to anonymised identifiers—it quantifies the contribution of identifiers vs. structure to model decisions.

### Key Concepts

- **Identifier shift**: Training and evaluation under different identifier representations (raw names, cleaned, marked, anonymised, anonymised+marked)
- **Token partitioning**: Tokens are split into *Identifiers* (class/method/variable names) vs *Syntax* (keywords, punctuation, markers) for aggregated SHAP analysis
- **In-domain vs cross-variant evaluation**: Models can be tested on the same variant they were trained on, or on a different variant (e.g. train on raw, test on anonymised)

## Project Structure

```
dpd-structure-vs-names/
├── src/
│   ├── run_shap_experiments.sh    # SLURM batch script (HPC)
│   ├── run_shap_experiments.py    # Main SHAP pipeline
│   ├── config_shap_experiments.py # Configuration (models, paths, SHAP params)
│   ├── memory_monitor.py          # GPU memory stats / SHAP peak helpers
│   └── oom_handler.py             # OOM state capture for metrics
├── data/
│   └── dpd_dataset_complete.csv   # Design pattern dataset
├── results/                       # Output directory (SHAP results, metrics)
└── README.md
```

## Dataset

- **Path**: `data/dpd_dataset_complete.csv`
- **Columns** (bundled file): `project`, `class`, `pattern`, `path`, `raw`, `is-valid`, `cleaned`, `marked`, `obfuscated`, `obfuscated_marked`
- **Design patterns** (13 classes): AbstractFactory, Adapter, Builder, Decorator, Facade, FactoryMethod, Memento, None, Observer, Prototype, Proxy, Singleton, Visitor
- **Variants** (CLI / model keys; content mapped in `DATASET_VARIANTS` in config):
  - `raw` — Raw source code
  - `clean` — Cleaned code (`cleaned` column)
  - `marked` — Code with structural markers (e.g. `[CLASS]`, `[METH]`)
  - `anonymised` — Identifier-anonymised code (bundled CSV: `obfuscated` column)
  - `anonymised_marked` — Anonymised + markers (bundled CSV: `obfuscated_marked` column)

> **Column names**: Variant keys stay `anonymised` / `anonymised_marked` (CLI, models, SLURM); `config_shap_experiments.py` maps them to the bundled CSV columns `obfuscated` / `obfuscated_marked`. If you use a different CSV schema, update the `"column"` fields in `DATASET_VARIANTS` accordingly.

## Models

Fine-tuned sequence classifiers are loaded from disk. Supported models:

| Model Key        | HuggingFace Model             |
|------------------|-------------------------------|
| `codebert`       | microsoft/codebert-base       |
| `graphcodebert`  | microsoft/graphcodebert-base  |
| `codet5p`        | Salesforce/codet5p-220m       |
| `codegpt`        | microsoft/CodeGPT-small-py    |
| `roberta`        | roberta-base                  |

Model paths are configured in `config_shap_experiments.py` under `MODEL_PATHS` and `MODELS_BASE_DIR`.

## Usage

### 1. Python (local or interactive)

```bash
cd src/
python run_shap_experiments.py --model codebert --variant raw [options]
```

**Arguments:**

| Argument         | Description                                          |
|------------------|------------------------------------------------------|
| `--model`        | Model key (e.g. `codebert`, `graphcodebert`); must be given **together** with `--variant` for a single run |
| `--variant`      | Training variant for model and background (and test column when `--eval-variant` is omitted) |
| `--eval-variant` | Optional; if set, cross-variant evaluation (test samples from this variant’s column) |
| `--dataset`      | Path to dataset CSV (default: `DATASET_PATH` from config) |
| `--k-means-seed` | Overrides k-means background seed from config (omit to use config default) |
| `--random-seed`  | Overrides test sample selection seed from config (omit to use config default) |

If you omit **both** `--model` and `--variant`, the script runs the full grid (all models × variants) using `main()`.

**Examples:**

```bash
# In-domain: model trained and tested on raw
python run_shap_experiments.py --model codebert --variant raw

# Cross-variant: model trained on raw, tested on anonymised
python run_shap_experiments.py --model codebert --variant raw --eval-variant anonymised
```

### 2. SLURM (HPC)

The batch script resolves the Python entry point automatically from the **submit directory** (`SLURM_SUBMIT_DIR`), in this order: `./interpreter/run_shap_experiments.py` (legacy), `./src/run_shap_experiments.py` (this repo), then `./run_shap_experiments.py`. Symlinks are **not** required.

```bash
# From repository root (recommended)
sbatch src/run_shap_experiments.sh codebert
sbatch src/run_shap_experiments.sh codebert anonymised   # cross-variant

# From src/
cd src/
sbatch run_shap_experiments.sh codebert
sbatch run_shap_experiments.sh codebert anonymised
```

Optional: set `SHAP_DATASET_PATH` before submit (or in the job environment) to override the dataset path; relative paths are resolved against the submit directory.

The script:

- Uses `--array=1-5%5` (5 jobs, one per k-means seed: 42, 123, 456, 789, 2025)
- Runs all 5 variants (raw, clean, marked, anonymised, anonymised_marked) per job
- Loads your site’s environment modules (e.g. PyTorch/CUDA) and installs Python dependencies (transformers, shap, scikit-learn, etc.); edit the `module load` lines in `src/run_shap_experiments.sh` to match your cluster

## Output

Per model–variant–seed combination, results are written under:

- `results/shap_experiments/{model}_{variant}[_eval{eval_variant}][_km{k}_rs{r}]/` — bracketed parts are optional

The `_km{k}_rs{r}` suffix is omitted when both k-means and random seeds are the defaults (42 and 42).

**Files (typical):**

- `explanation_data_{i}.json` — Per-sample SHAP explanations: tokens, SHAP values, identifier vs syntax partition, predictions
- `aggregated_results.json` — Aggregated identifier/syntax SHAP summaries
- `background_info.json` — Background / k-means clustering metadata
- `execution_metrics.json` — Timing, steps, and GPU memory snapshots for that run
- Visualisation figures (if enabled in config)
- `experiment_summary.json` — Written at the `results/shap_experiments/` level when running the full multi-model `main()` workflow

**Version control:** `results/` may be committed so SHAP outputs are reproducible without re-running GPU jobs. Expect a **large** tree (on the order of many gigabytes and hundreds of thousands of files): first `git clone` and `git push` can take a long time. If your host rejects the push (size or file limits), use a larger institutional remote, [Git LFS](https://git-lfs.com/) for heavy paths, or archive outputs separately (e.g. Zenodo) and keep only summaries in Git.

## Configuration

Edit `src/config_shap_experiments.py` for:

- **Paths**: `DATASET_PATH` (default CSV under `data/`), `MODELS_BASE_DIR`, `SHAP_RESULTS_DIR`; override per run with `--dataset` or, on SLURM, `SHAP_DATASET_PATH` (passed through as `--dataset`)
- **GPU settings**: k-means k, nsamples, max_seq_length, batch size (tuned for A100)
- **SHAP**: `k_means_k`, `nsamples`, `l1_reg`, `max_background_before_clustering`
- **Token partitioning**: `TOKEN_PARTITIONING` (identifier/syntax patterns, markers, keywords)
- **Experiment**: sample selection, random seeds, output options

## Dependencies

- Python 3.x
- PyTorch (with CUDA for GPU)
- transformers (4.30.x–4.35.x)
- shap ≥ 0.42
- scikit-learn, pandas, numpy, nltk

On HPC, the SLURM script expects you to configure cluster `module load` commands in `src/run_shap_experiments.sh`, then installs additional packages via pip as needed.

## Research Context

This work supports analysis of:

1. **Interpretability**: Which tokens (identifiers vs syntax) drive design pattern predictions
2. **Identifier shift robustness**: How attribution changes when identifiers are anonymised
3. **Structure vs names**: Whether models depend more on structural patterns or identifier semantics
