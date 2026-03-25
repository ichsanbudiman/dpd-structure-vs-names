#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --qos=bham
#SBATCH --time=10-00:00:00
#SBATCH --array=1-5%5
#SBATCH --gpus-per-task 1
#SBATCH --tasks-per-node 1
#SBATCH --nodes=1
#SBATCH --mem=64G
#
# NOTE: Array size (--array=1-5%5) is fixed at 5 (one per seed)
#       This script parallelizes SHAP experiments by seed for a given model
#       Each seed job will run all 5 variants sequentially

# ============================================================================
# SHAP Experiments Script - Parallelize by Seed
# ============================================================================
# 
# SUBMIT DIRECTORY (SLURM_SUBMIT_DIR):
#   - Repo root (dpd-structure-vs-names/): script finds ./src/run_shap_experiments.py
#   - src/: script finds ./run_shap_experiments.py
#   - Legacy: ./interpreter/run_shap_experiments.py
#
# USAGE (submit from repo root or from src/; see SUBMIT DIRECTORY above):
#   sbatch src/run_shap_experiments.sh codebert          # from repo root
#   sbatch run_shap_experiments.sh codebert              # from src/
#
#   # In-domain (model trained on V, tested on V): replace MODEL below
#   sbatch src/run_shap_experiments.sh MODEL
#   # MODEL = codebert | graphcodebert | codet5p | codegpt | roberta
#
#   # Cross-variant (all training variants tested on EVAL_VARIANT)
#   sbatch src/run_shap_experiments.sh codebert anonymised
#   sbatch src/run_shap_experiments.sh graphcodebert anonymised
#   sbatch src/run_shap_experiments.sh codebert raw
#
# PARALLELIZATION STRATEGY:
#   Each job processes one seed for the specified model
#   - run_shap_experiments.sh codebert: 5 jobs (one per seed: 42, 123, 456, 789, 2025)
#   - Each job runs SHAP for all 5 variants sequentially with that seed
#   - Each job uses the model trained on the corresponding variant (e.g., codebert_raw model for raw variant)
#   - If eval_variant is provided, all training variants are tested on that eval_variant (cross-variant)
#
#   Results (in-domain): results/shap_experiments/{model}_{variant}/ (seed 42, default)
#                        results/shap_experiments/{model}_{variant}_km42_rs{seed}/ (seeds 123, 456, 789, 2025)
#   Results (cross-variant): results/shap_experiments/{model}_{variant}_eval{EVAL_VARIANT}/ (seed 42, default)
#                            results/shap_experiments/{model}_{variant}_eval{EVAL_VARIANT}_km42_rs{seed}/ (other seeds)
#
# SEED CONFIGURATION:
#   Seeds are defined in the script: SEEDS=(42 123 456 789 2025)
#   Each array task ID maps to one k_means_seed (random_seed is fixed at 42)
#   - Task 1: k_means_seed 42 (random_seed=42)
#   - Task 2: k_means_seed 123 (random_seed=42)
#   - Task 3: k_means_seed 456 (random_seed=42)
#   - Task 4: k_means_seed 789 (random_seed=42)
#   - Task 5: k_means_seed 2025 (random_seed=42)
#
# EVAL_VARIANT CONFIGURATION:
#   If provided as second argument, all training variants will be tested on this eval_variant
#   Example: sbatch run_shap_experiments.sh codebert anonymised
#            - Runs: raw->anonymised, clean->anonymised, marked→anonymised, etc.
#
# ============================================================================

# Exit on error
set -e

# === Parse SHAP_MODEL and EVAL_VARIANT from command-line arguments ===
# Usage: sbatch run_shap_experiments.sh codebert [eval_variant]
#    or: sbatch run_shap_experiments.sh graphcodebert anonymised
#    or: sbatch run_shap_experiments.sh codet5p raw

if [ -n "$1" ]; then
    # Use command-line argument if provided
    SHAP_MODEL="$1"
    echo "[INFO] Using SHAP_MODEL from command-line argument: $SHAP_MODEL"
elif [ -n "$SHAP_MODEL" ]; then
    # Use environment variable if set
    echo "[INFO] Using SHAP_MODEL from environment variable: $SHAP_MODEL"
else
    # Neither provided - show error
    echo "Error: SHAP_MODEL not provided"
    echo ""
    echo "Usage:"
    echo "  # In-domain evaluation (model trained on V, tested on V)"
    echo "  sbatch run_shap_experiments.sh codebert"
    echo "  sbatch run_shap_experiments.sh graphcodebert"
    echo ""
    echo "  # Cross-variant evaluation (all training variants tested on EVAL_VARIANT)"
    echo "  sbatch run_shap_experiments.sh codebert anonymised"
    echo "  sbatch run_shap_experiments.sh graphcodebert raw"
    echo "  sbatch run_shap_experiments.sh codet5p clean"
    exit 1
fi

# Parse optional eval_variant (second argument)
# Priority: 1) Command-line argument ($2), 2) Environment variable, 3) Empty (in-domain)
if [ -n "$2" ]; then
    EVAL_VARIANT="$2"
    echo "[INFO] Using EVAL_VARIANT from command-line argument: $EVAL_VARIANT"
    echo "[INFO] Cross-variant evaluation: All training variants will be tested on $EVAL_VARIANT"
elif [ -n "${EVAL_VARIANT:-}" ]; then
    echo "[INFO] Using EVAL_VARIANT from environment variable: $EVAL_VARIANT"
    echo "[INFO] Cross-variant evaluation: All training variants will be tested on $EVAL_VARIANT"
else
    EVAL_VARIANT=""
    echo "[INFO] No eval_variant specified - using in-domain evaluation (each variant tested on itself)"
fi

VARIANTS=("raw" "clean" "marked" "anonymised" "anonymised_marked")
NUM_VARIANTS=${#VARIANTS[@]}

if [ -z "$SLURM_ARRAY_TASK_ID" ]; then
    echo "Error: SLURM_ARRAY_TASK_ID is not set"
    exit 1
fi

echo "=========================================="
echo "SHAP Experiments Job Information:"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Array Task ID: $SLURM_ARRAY_TASK_ID / 5 (seeds)"
echo "Selected Model: $SHAP_MODEL"
echo "Node: $SLURM_NODELIST"
echo "Working Directory: $(pwd)"
echo "Date: $(date)"
echo "=========================================="

if [ -n "$SLURM_SUBMIT_DIR" ]; then
    BASE_DIR="$SLURM_SUBMIT_DIR"
    echo "[INFO] Using SLURM_SUBMIT_DIR as base: $BASE_DIR"
else
    BASE_DIR="$(pwd)"
    echo "[INFO] Using current directory as base: $BASE_DIR"
fi

module purge
module load baskerville
module load bask-apps/live/live
module load PyTorch-Geometric/2.5.0-foss-2023a-PyTorch-2.1.2-CUDA-12.1.1


echo "Installing Python packages..."

PYTHON_VERSION=$(python3 --version 2>&1 | grep -oP '\d+\.\d+' | head -1)
PYTHON_MAJOR_MINOR="${PYTHON_VERSION}"
echo "[INFO] Detected Python version: ${PYTHON_VERSION}"

python3 -m pip cache purge 2>/dev/null || true

echo "[INFO] Performing manual cleanup of transformers files..."
for site_pkg_dir in ~/.local/lib/python3.*/site-packages; do
    if [ -d "$site_pkg_dir" ]; then
        rm -rf "$site_pkg_dir/transformers" 2>/dev/null || true
        rm -rf "$site_pkg_dir"/*ransformers* 2>/dev/null || true
        rm -rf "$site_pkg_dir"/*transformers*.dist-info 2>/dev/null || true
        rm -rf "$site_pkg_dir"/*transformers*.egg-info 2>/dev/null || true
    fi
done

rm -f ~/.local/bin/transformers 2>/dev/null || true
rm -f ~/.local/bin/transformers-cli 2>/dev/null || true

echo "[INFO] Manual cleanup completed"

if [ -n "$PYTHON_MAJOR_MINOR" ]; then
    SITE_PKG_DIR="$HOME/.local/lib/python${PYTHON_MAJOR_MINOR}/site-packages"
    echo "[INFO] Verifying site-packages directory: $SITE_PKG_DIR"
    
    mkdir -p "$SITE_PKG_DIR" || {
        echo "[ERROR] Cannot create site-packages directory: $SITE_PKG_DIR"
        exit 1
    }
    
    LOCAL_LIB_DIR="$HOME/.local/lib"
    mkdir -p "$LOCAL_LIB_DIR" 2>/dev/null || true
    
    PYTHON_VERSION_DIR="$HOME/.local/lib/python${PYTHON_MAJOR_MINOR}"
    mkdir -p "$PYTHON_VERSION_DIR" 2>/dev/null || true
    
    if [ ! -w "$SITE_PKG_DIR" ]; then
        echo "[ERROR] site-packages directory is not writable: $SITE_PKG_DIR"
        echo "[INFO] Attempting to fix permissions..."
        chmod -R u+w "$HOME/.local" 2>/dev/null || true
    fi
    
    echo "[INFO] site-packages directory is ready: $SITE_PKG_DIR"
fi

echo "Installing compatible package versions..."
PIP_LOG="/tmp/pip_install_shap_${SLURM_JOB_ID:-$$}.log"

mkdir -p "$HOME/.cache/pip" 2>/dev/null || true
mkdir -p "/tmp" 2>/dev/null || true

export PIP_USER=1
export PYTHONUSERBASE="$HOME/.local"

set +e
python3 -m pip install --user --ignore-installed --no-cache-dir --no-warn-script-location \
    "transformers>=4.30.0,<4.36.0" \
    "shap>=0.42.0" \
    scikit-learn \
    pandas \
    numpy \
    nltk \
    > "$PIP_LOG" 2>&1
PIP_EXIT_CODE=$?
set -e

if [ $PIP_EXIT_CODE -ne 0 ]; then
    echo "[ERROR] Package installation failed with exit code $PIP_EXIT_CODE"
    echo "[INFO] Last 50 lines of installation log:"
    tail -50 "$PIP_LOG" || true
    
    # Try alternative: install packages one by one with better error handling
    echo "[INFO] Attempting alternative installation method (step-by-step)..."
    
    # Ensure directories exist before each install
    ensure_dirs() {
        mkdir -p "$HOME/.local/lib/python${PYTHON_MAJOR_MINOR}/site-packages" 2>/dev/null || true
        mkdir -p "$HOME/.local/bin" 2>/dev/null || true
        mkdir -p "$HOME/.cache/pip" 2>/dev/null || true
    }
    
    echo "[INFO] Step 1: Installing numpy..."
    ensure_dirs
    if ! python3 -m pip install --user --ignore-installed --no-cache-dir --no-warn-script-location --no-build-isolation numpy 2>&1; then
        echo "[ERROR] Failed to install numpy."
        echo "[INFO] Checking site-packages directory..."
        ls -la "$HOME/.local/lib/python${PYTHON_MAJOR_MINOR}/site-packages/" 2>&1 | head -10 || true
        exit 1
    fi
    
    echo "[INFO] Step 2: Installing pandas..."
    ensure_dirs
    if ! python3 -m pip install --user --ignore-installed --no-cache-dir --no-warn-script-location --no-build-isolation pandas 2>&1; then
        echo "[ERROR] Failed to install pandas."
        exit 1
    fi
    
    echo "[INFO] Step 3: Installing scikit-learn..."
    ensure_dirs
    if ! python3 -m pip install --user --ignore-installed --no-cache-dir --no-warn-script-location --no-build-isolation scikit-learn 2>&1; then
        echo "[ERROR] Failed to install scikit-learn."
        exit 1
    fi
    
    echo "[INFO] Step 4: Installing nltk..."
    ensure_dirs
    if ! python3 -m pip install --user --ignore-installed --no-cache-dir --no-warn-script-location --no-build-isolation nltk 2>&1; then
        echo "[ERROR] Failed to install nltk."
        exit 1
    fi
    
    echo "[INFO] Step 5: Installing shap..."
    ensure_dirs
    if ! python3 -m pip install --user --ignore-installed --no-cache-dir --no-warn-script-location --no-build-isolation "shap>=0.42.0" 2>&1; then
        echo "[ERROR] Failed to install shap."
        exit 1
    fi
    
    echo "[INFO] Step 6: Installing transformers..."
    ensure_dirs
    if ! python3 -m pip install --user --ignore-installed --no-cache-dir --no-warn-script-location --no-build-isolation "transformers>=4.30.0,<4.36.0" 2>&1; then
        echo "[ERROR] Failed to install transformers."
        exit 1
    fi
    
    echo "[INFO] Alternative installation method succeeded"
else
    echo "[INFO] Package installation completed successfully"
fi

# Verify package versions
echo "Verifying package versions..."
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}')" || { echo "[ERROR] PyTorch not found"; exit 1; }
python3 -c "import transformers; print(f'Transformers version: {transformers.__version__}')" || { echo "[ERROR] Transformers not found"; exit 1; }
python3 -c "import shap; print(f'SHAP version: {shap.__version__}')" || { echo "[ERROR] SHAP not found"; exit 1; }
python3 -c "import pandas; print(f'Pandas version: {pandas.__version__}')" || { echo "[ERROR] Pandas not found"; exit 1; }
python3 -c "import nltk; print(f'NLTK version: {nltk.__version__}')" || { echo "[ERROR] NLTK not found"; exit 1; }

# === Set environment variables ===
dataset_path="${SHAP_DATASET_PATH:-}"
if [ -n "$dataset_path" ] && [[ "$dataset_path" != /* ]]; then
    dataset_path="$BASE_DIR/$dataset_path"
fi
if [ -n "$dataset_path" ]; then
    export SHAP_DATASET_PATH="$dataset_path"
fi

echo "=========================================="
echo "Environment Information:"
echo "=========================================="
echo "Python version: $(python3 --version)"
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
if python3 -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    python3 -c "import torch; print(f'CUDA device: {torch.cuda.get_device_name(0)}')"
    python3 -c "import torch; print(f'CUDA version: {torch.version.cuda}')"
fi
echo "=========================================="

PROJECT_ROOT="$BASE_DIR"
cd "$PROJECT_ROOT" || {
    echo "Error: Cannot change to project root directory: $PROJECT_ROOT"
    echo "Current directory: $(pwd)"
    exit 1
}

echo "[INFO] Running from directory: $(pwd)"
SHAP_SCRIPT=""
if [ -f "./interpreter/run_shap_experiments.py" ]; then
    SHAP_SCRIPT="./interpreter/run_shap_experiments.py"
    echo "[INFO] Found run_shap_experiments.py at: $SHAP_SCRIPT"
elif [ -f "./src/run_shap_experiments.py" ]; then
    SHAP_SCRIPT="./src/run_shap_experiments.py"
    echo "[INFO] Found run_shap_experiments.py at: $SHAP_SCRIPT (repo layout: src/)"
elif [ -f "./run_shap_experiments.py" ]; then
    SHAP_SCRIPT="./run_shap_experiments.py"
    echo "[INFO] Found run_shap_experiments.py at: $SHAP_SCRIPT"
else
    echo "Error: run_shap_experiments.py not found"
    echo "Current directory: $(pwd)"
    echo "Checked locations:"
    echo "  - $(pwd)/interpreter/run_shap_experiments.py"
    echo "  - $(pwd)/src/run_shap_experiments.py"
    echo "  - $(pwd)/run_shap_experiments.py"
    exit 1
fi

echo "[INFO] Python script path: $SHAP_SCRIPT"

# === Seed Configuration ===
SEEDS=(42 123 456 789 2025)  # 5 seeds for robustness testing
SEED_INDEX=$((SLURM_ARRAY_TASK_ID - 1))
K_MEANS_SEED="${SEEDS[$SEED_INDEX]}"  # Vary k_means_seed for different background distributions
RANDOM_SEED=42  # Keep fixed for Phase 1 (background generalization)

if [ "$SEED_INDEX" -lt 0 ] || [ "$SEED_INDEX" -ge "${#SEEDS[@]}" ]; then
    echo "Error: Invalid seed index: $SEED_INDEX (must be 0-$((${#SEEDS[@]} - 1)))"
    echo "  Array task ID: $SLURM_ARRAY_TASK_ID"
    exit 1
fi

echo "[INFO] Seed Configuration:"
echo "  Array Task ID: $SLURM_ARRAY_TASK_ID / ${#SEEDS[@]}"
echo "  Seed Index: $SEED_INDEX"
echo "  k_means_seed: $K_MEANS_SEED (varying - background generalization)"
echo "  random_seed: $RANDOM_SEED (fixed - sample selection)"
echo "  Variants to process: ${VARIANTS[*]}"
if [ -n "$EVAL_VARIANT" ]; then
    echo "  Evaluation variant: $EVAL_VARIANT (cross-variant evaluation)"
else
    echo "  Evaluation variant: same as training variant (in-domain evaluation)"
fi

LOG_DIR="${SHAP_RESULTS_DIR:-$BASE_DIR/results/shap_experiments}"
mkdir -p "$LOG_DIR" || {
    echo "Warning: Cannot create log directory: $LOG_DIR"
    echo "Falling back to project root directory"
    LOG_DIR="$PROJECT_ROOT"
    mkdir -p "$LOG_DIR"
}

LOG_FILE="$LOG_DIR/shap_output_${SHAP_MODEL}_km${K_MEANS_SEED}_rs${RANDOM_SEED}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log"

echo "[INFO] Log file will be saved to: $LOG_FILE"
echo "[INFO] Log directory exists and is writable: $(test -w "$LOG_DIR" && echo 'YES' || echo 'NO')"

# Each seed job processes all 5 variants one by one
for SELECTED_VARIANT in "${VARIANTS[@]}"; do
    echo "" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    echo "Processing Variant: $SELECTED_VARIANT" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    
    CMD_ARGS=("--model" "$SHAP_MODEL" "--variant" "$SELECTED_VARIANT")
    
    if [ -n "$EVAL_VARIANT" ]; then
        CMD_ARGS+=("--eval-variant" "$EVAL_VARIANT")
        echo "[INFO] Cross-variant: Training on $SELECTED_VARIANT, testing on $EVAL_VARIANT" | tee -a "$LOG_FILE"
    else
        echo "[INFO] In-domain: Training on $SELECTED_VARIANT, testing on $SELECTED_VARIANT" | tee -a "$LOG_FILE"
    fi
    
    if [ -n "$dataset_path" ]; then
        CMD_ARGS+=("--dataset" "$dataset_path")
    fi
    if [ -n "$K_MEANS_SEED" ]; then
        CMD_ARGS+=("--k-means-seed" "$K_MEANS_SEED")
    fi
    if [ -n "$RANDOM_SEED" ]; then
        CMD_ARGS+=("--random-seed" "$RANDOM_SEED")
    fi
    
    echo "Command: python3 -u $SHAP_SCRIPT ${CMD_ARGS[*]}" | tee -a "$LOG_FILE"
    echo "==========================================" | tee -a "$LOG_FILE"
    
    python3 -u "$SHAP_SCRIPT" "${CMD_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE" || {
        echo "[ERROR] Failed to run SHAP for variant: $SELECTED_VARIANT" | tee -a "$LOG_FILE"
        echo "[INFO] Continuing with next variant..." | tee -a "$LOG_FILE"
        continue
    }
    
    echo "[INFO] Completed variant: $SELECTED_VARIANT" | tee -a "$LOG_FILE"
done

echo ""
echo "=========================================="
echo "All variants completed for seeds: km=$K_MEANS_SEED (varying), rs=$RANDOM_SEED (fixed)"
if [ -n "$EVAL_VARIANT" ]; then
    echo "Evaluation mode: Cross-variant (all training variants tested on $EVAL_VARIANT)"
else
    echo "Evaluation mode: In-domain (each variant tested on itself)"
fi
echo "Date: $(date)"
echo "Log file: $LOG_FILE"
echo "=========================================="
