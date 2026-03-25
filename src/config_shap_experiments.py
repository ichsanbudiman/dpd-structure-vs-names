import os
from pathlib import Path
import torch
import json
import re

# Detect if running in Colab
try:
    import google.colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    project_path_env = os.environ.get("PROJECT_PATH")
    if project_path_env:
        PROJECT_ROOT = Path(project_path_env)
    else:
        PROJECT_ROOT = Path.cwd()
else:
    current_file_dir = Path(__file__).parent.absolute()
    current_dir_name = current_file_dir.name
    
    if current_dir_name == "dpd-structure-vs-names" or "dpd-structure-vs-names" in str(current_file_dir):
        if current_dir_name == "dpd-structure-vs-names":
            PROJECT_ROOT = current_file_dir
        else:
            parts = current_file_dir.parts
            if "dpd-structure-vs-names" in parts:
                idx = parts.index("dpd-structure-vs-names")
                PROJECT_ROOT = Path(*parts[:idx+1])
            else:
                PROJECT_ROOT = current_file_dir
    else:
        PROJECT_ROOT = Path(__file__).parent.parent.absolute()



def get_a100_config():
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    else:
        gpu_name = "NVIDIA A100 (CUDA not available)"
        gpu_memory = 40.0
    
    return {
        "gpu_type": "a100",
        "gpu_name": gpu_name,
        "gpu_memory_gb": gpu_memory,
        "k_means_k": 30,  
        "nsamples": 30,  
        "l1_reg": "num_features(30)",
        "max_background_before_clustering": 1300,
        "max_seq_length": 512, 
        "batch_size": 1, 
        "samples_per_pattern": 5,
        "sample_percentage": 100,
        "use_amp": True,  
        "pin_memory": False,
    }

GPU_CONFIG = get_a100_config()

print(f"\n[CONFIG DEBUG] GPU Configuration (NVIDIA A100):")
print(f"  GPU Type: {GPU_CONFIG['gpu_type']}")
print(f"  GPU Name: {GPU_CONFIG['gpu_name']}")
print(f"  GPU Memory: {GPU_CONFIG['gpu_memory_gb']:.2f} GB")
print(f"  k_means_k: {GPU_CONFIG['k_means_k']}")
print(f"  nsamples: {GPU_CONFIG['nsamples']}")

MODELS = {
    "codebert": {
        "name": "microsoft/codebert-base",
        "model_type": "codebert",
        "base_name": "codebert"
    },
    "graphcodebert": {
        "name": "microsoft/graphcodebert-base",
        "model_type": "graphcodebert",
        "base_name": "graphcodebert"
    },
    "codet5p": {
        "name": "Salesforce/codet5p-220m",
        "model_type": "codet5p",
        "base_name": "codet5p"
    },
    "codegpt": {
        "name": "microsoft/CodeGPT-small-py",  
        "model_type": "codegpt",
        "base_name": "codegpt"
    },
    "roberta": {
        "name": "roberta-base", 
        "model_type": "roberta",
        "base_name": "roberta"
    }
}

DATASET_VARIANTS = {
    "raw": {
        "column": "raw",
        "description": "Raw source code"
    },
    "clean": {
        "column": "clean",
        "description": "Cleaned code"
    },
    "marked": {
        "column": "marked",
        "description": "Code with special markers"
    },
    "anonymised": {
        "column": "anonymised",
        "description": "Anonymised identifiers"
    },
    "anonymised_marked": {
        "column": "anonymised_marked",
        "description": "Anonymised with markers"
    }
}



DATASET_PATH = str(PROJECT_ROOT / "data" / "dpd_dataset_complete.csv")
RESULTS_BASE_DIR = str(PROJECT_ROOT / "results")
SHAP_RESULTS_DIR = str(PROJECT_ROOT / "results" / "shap_experiments")
MODELS_BASE_DIR = str(PROJECT_ROOT.parent / "models")


MODEL_PATHS = {
    # CodeBERT models
    ("codebert", "raw"): str(Path(MODELS_BASE_DIR) / "codebert_raw" / "sequence_classifier"),
    ("codebert", "clean"): str(Path(MODELS_BASE_DIR) / "codebert_clean" / "sequence_classifier"),
    ("codebert", "marked"): str(Path(MODELS_BASE_DIR) / "codebert_marked" / "sequence_classifier"),
    ("codebert", "anonymised"): str(Path(MODELS_BASE_DIR) / "codebert_anonymised" / "sequence_classifier"),
    ("codebert", "anonymised_marked"): str(Path(MODELS_BASE_DIR) / "codebert_anonymised_marked" / "sequence_classifier"),
    
    # GraphCodeBERT models
    ("graphcodebert", "raw"): str(Path(MODELS_BASE_DIR) / "graphcodebert_raw" / "sequence_classifier"),
    ("graphcodebert", "clean"): str(Path(MODELS_BASE_DIR) / "graphcodebert_clean" / "sequence_classifier"),
    ("graphcodebert", "marked"): str(Path(MODELS_BASE_DIR) / "graphcodebert_marked" / "sequence_classifier"),
    ("graphcodebert", "anonymised"): str(Path(MODELS_BASE_DIR) / "graphcodebert_anonymised" / "sequence_classifier"),
    ("graphcodebert", "anonymised_marked"): str(Path(MODELS_BASE_DIR) / "graphcodebert_anonymised_marked" / "sequence_classifier"),
    
    # CodeT5p models
    ("codet5p", "raw"): str(Path(MODELS_BASE_DIR) / "codet5p_raw" / "sequence_classifier"),
    ("codet5p", "clean"): str(Path(MODELS_BASE_DIR) / "codet5p_clean" / "sequence_classifier"),
    ("codet5p", "marked"): str(Path(MODELS_BASE_DIR) / "codet5p_marked" / "sequence_classifier"),
    ("codet5p", "anonymised"): str(Path(MODELS_BASE_DIR) / "codet5p_anonymised" / "sequence_classifier"),
    ("codet5p", "anonymised_marked"): str(Path(MODELS_BASE_DIR) / "codet5p_anonymised_marked" / "sequence_classifier"),
    
    # models
    ("codegpt", "raw"): str(Path(MODELS_BASE_DIR) / "codegpt_raw" / "sequence_classifier"),
    ("codegpt", "clean"): str(Path(MODELS_BASE_DIR) / "codegpt_clean" / "sequence_classifier"),
    ("codegpt", "marked"): str(Path(MODELS_BASE_DIR) / "codegpt_marked" / "sequence_classifier"),
    ("codegpt", "anonymised"): str(Path(MODELS_BASE_DIR) / "codegpt_anonymised" / "sequence_classifier"),
    ("codegpt", "anonymised_marked"): str(Path(MODELS_BASE_DIR) / "codegpt_anonymised_marked" / "sequence_classifier"),
    
    # models
    ("roberta", "raw"): str(Path(MODELS_BASE_DIR) / "roberta_raw" / "sequence_classifier"),
    ("roberta", "clean"): str(Path(MODELS_BASE_DIR) / "roberta_clean" / "sequence_classifier"),
    ("roberta", "marked"): str(Path(MODELS_BASE_DIR) / "roberta_marked" / "sequence_classifier"),
    ("roberta", "anonymised"): str(Path(MODELS_BASE_DIR) / "roberta_anonymised" / "sequence_classifier"),
    ("roberta", "anonymised_marked"): str(Path(MODELS_BASE_DIR) / "roberta_anonymised_marked" / "sequence_classifier"),
}

LABEL2ID_PATH = str(Path(MODELS_BASE_DIR) / "label2id.json")
ID2LABEL_PATH = str(Path(MODELS_BASE_DIR) / "id2label.json")


def get_model_path(model_key, variant):
    return MODEL_PATHS.get((model_key, variant), None)


def load_label_mappings(model_path=None):
    label2id = None
    id2label = None
    
    # Priority 1: Check inside model directory if provided
    if model_path:
        model_label2id_path = Path(model_path) / "label2id.json"
        model_id2label_path = Path(model_path) / "id2label.json"
        
        if model_label2id_path.exists():
            try:
                with open(model_label2id_path, 'r') as f:
                    label2id = json.load(f)
                print(f"[INFO] Loaded label2id mapping from model directory: {model_label2id_path}")
            except Exception as e:
                print(f"[WARNING] Failed to load label2id from model directory: {e}")
        
        if model_id2label_path.exists():
            try:
                with open(model_id2label_path, 'r') as f:
                    id2label = json.load(f)
                print(f"[INFO] Loaded id2label mapping from model directory: {model_id2label_path}")
            except Exception as e:
                print(f"[WARNING] Failed to load id2label from model directory: {e}")
    
    # Priority 2: Try to load from model's config.json if model_path provided
    if model_path and (label2id is None or id2label is None):
        config_path = Path(model_path) / "config.json"
        if config_path.exists():
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                
                if label2id is None and "label2id" in config:
                    label2id = config["label2id"]
                    print(f"[INFO] Loaded label2id mapping from model config.json")
                
                if id2label is None and "id2label" in config:
                    id2label = config["id2label"]
                    print(f"[INFO] Loaded id2label mapping from model config.json")
            except Exception as e:
                print(f"[WARNING] Failed to load label mappings from model config.json: {e}")
    
    # Priority 3: Fall back to global location
    if label2id is None and os.path.exists(LABEL2ID_PATH):
        try:
            with open(LABEL2ID_PATH, 'r') as f:
                label2id = json.load(f)
            print(f"[INFO] Loaded label2id mapping from global location: {LABEL2ID_PATH}")
        except Exception as e:
            print(f"[WARNING] Failed to load label2id mapping from global location: {e}")
    
    if id2label is None and os.path.exists(ID2LABEL_PATH):
        try:
            with open(ID2LABEL_PATH, 'r') as f:
                id2label = json.load(f)
            print(f"[INFO] Loaded id2label mapping from global location: {ID2LABEL_PATH}")
        except Exception as e:
            print(f"[WARNING] Failed to load id2label mapping from global location: {e}")
    
    return label2id, id2label


def get_configured_models():
    configured = {}
    
    for (model_key, variant), model_path in MODEL_PATHS.items():
        if model_path and os.path.exists(model_path):
            if model_key not in configured:
                configured[model_key] = []
            configured[model_key].append(variant)
    
    return configured

# ============================================================================
# SHAP CONFIGURATION
# ============================================================================

SHAP_CONFIG = {
    "k_means_k": GPU_CONFIG["k_means_k"],
    "k_means_seed": 42,    
    "nsamples": GPU_CONFIG["nsamples"],
    "l1_reg": GPU_CONFIG["l1_reg"],
    "l1_reg_multiplier": 2.5,  
    "max_background_before_clustering": GPU_CONFIG["max_background_before_clustering"],
    "max_seq_length": GPU_CONFIG["max_seq_length"],
    "use_amp": GPU_CONFIG["use_amp"],
    "pin_memory": GPU_CONFIG["pin_memory"],
    
    # Tokenizer selection: "native" (model's tokenizer) or "tweet" (NLTK TweetTokenizer)
    # "native": Uses the model's native tokenizer (e.g., BERT tokenizer, CodeT5 tokenizer)
    #           - Attributions computed on exact tokens the model consumes
    #           - Handles subword tokens (e.g., "##ton", "Ġtoken")
    # "tweet": Uses NLTK's TweetTokenizer for word-level tokenization
    #          - Tokenizes into words (not subwords)
    #          - May provide different attribution granularity
    "tokenizer_type": "native",  # Options: "native" or "tweet"
    
    # Subword aggregation method: "sum", "rms", or "mean_abs"
    # "sum" (default)
    # "rms": Root Mean Square
    # "mean_abs": Mean Absolute Value
    "subword_aggregation": "sum",  # Options: "sum", "rms", "mean_abs"
}

# ============================================================================
# TOKEN PARTITIONING CONFIGURATION
# ============================================================================

TOKEN_PARTITIONING = {
    "identifier_patterns": [
        r"^CLASS[-_]\w+$",      # CLASS_0, CLASS-ABC123
        r"^cls[-_]\w+$",        # cls_K2PPL6EE, cls-ABC123
        r"^METH[-_]\w+$",       # METH_0, METH-ABC123
        r"^meth[-_]\w+$",       # meth_KLK234JK, meth-ABC123
        r"^VAR[-_]\w+$",        # VAR_0, VAR-ABC123
        r"^var[-_]\w+$",        # var_WEW6V4BG, var-B9YRIKU4
        r"^CTOR[-_]\w+$",       # CTOR_0, CTOR-ABC123
        r"^ctor[-_]\w+$",       # ctor_ABC123, ctor-ABC123
        r"^PARAM[-_]\w+$",      # PARAM_0, PARAM-ABC123
        r"^param[-_]\w+$",     # param_ABC123, param-ABC123
    ],
    
    "identifier_containing_patterns": [
        r".*var[-_]\w+.*",      
        r".*cls[-_]\w+.*",      
        r".*meth[-_]\w+.*",     
        r".*VAR[-_]\w+.*",      
        r".*CLASS[-_]\w+.*",    
        r".*METH[-_]\w+.*",     
    ],
    
    # Special markers that are Syntax (not Identifiers)
    "syntax_markers": [
        "[CLASS]", "[ABSTRACT]", "[INTERFACE]", "[METH]", "[CTOR]",
        "[VAR]", "[INVOKE]", "[EXTENDS]", "[IMPLEMENTS]", "[ANNOTATION]",
        "[CTRL]", "[RETURN]", "[ASSIGN]"
    ],
    
    
    "syntax_keywords": [
        "class", "interface", "extends", "implements", "public", "private",
        "protected", "static", "final", "abstract", "new", "return", "if",
        "else", "for", "while", "switch", "case", "break", "continue",
        "try", "catch", "finally", "throw", "throws", "import", "package",
        "byte", "short", "int", "long", "float", "double", "char", "boolean", "void",
        "integer", "character", "string"
    ]
}

# ============================================================================
# EXPERIMENT CONFIGURATION
# ============================================================================
samples_per_pattern = GPU_CONFIG["samples_per_pattern"]
max_test_samples = samples_per_pattern * 13  # 13 design patterns

EXPERIMENT_CONFIG = {
    "gpu_type": GPU_CONFIG["gpu_type"],
    "gpu_name": GPU_CONFIG["gpu_name"],
    "gpu_memory_gb": GPU_CONFIG["gpu_memory_gb"],
    "selection_method": "stratified",  # "stratified", "random", or "all"
    "samples_per_pattern": samples_per_pattern,
    "max_test_samples": max_test_samples,
    "sample_percentage": GPU_CONFIG.get("sample_percentage", None),  
    "random_seed": 42, 
    
    # Output configuration
    "save_shap_values": True,
    "save_aggregated": True,
    "save_visualizations": True,
    "output_dir": SHAP_RESULTS_DIR,
    
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "cuda_device_id": 0,
    "batch_size": GPU_CONFIG["batch_size"],
    
    "class_names": [
        "AbstractFactory", "Adapter", "Builder", "Decorator", "Facade",
        "FactoryMethod", "Memento", "None", "Observer", "Prototype",
        "Proxy", "Singleton", "Visitor"
    ],
    "num_classes": 13,
}

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def is_identifier_token(token, variant):   
    if variant in ["anonymised", "anonymised_marked"]:
        clean_token = token.replace("Ġ", "").replace("##", "").replace("▁", "")
        
        if len(clean_token) == 1 and not clean_token.isalnum():
            return False
        
        # Check exact match patterns (e.g., "var_WEW6V4BG")
        for pattern in TOKEN_PARTITIONING["identifier_patterns"]:
            if re.match(pattern, clean_token):
                return True
        
        anonymized_keywords = ["var", "cls", "meth", "ctor", "param"]
        for kw in anonymized_keywords:
            # Check if token starts with keyword
            if clean_token.lower().startswith(kw) and len(clean_token) > len(kw):
                char_after = clean_token[len(kw)]
                if char_after in ["_", "-"] or char_after.isupper() or char_after.isdigit():
                    return True
        
        # Check containing patterns (e.g., "List<var_B8MDOR49>" or "List<var-B8MDOR49>" contains identifier)
        for pattern in TOKEN_PARTITIONING.get("identifier_containing_patterns", []):
            if re.search(pattern, clean_token):
                return True
        
        for kw in anonymized_keywords:
            pattern = rf".*{kw}[-_A-Z0-9]\w*.*"
            if re.search(pattern, clean_token, re.IGNORECASE):
                return True
    
    clean_token_for_check = token.replace("Ġ", "").replace("##", "").replace("▁", "")
    if clean_token_for_check in TOKEN_PARTITIONING["syntax_markers"]:
        return False
    
    if token.lower() in TOKEN_PARTITIONING["syntax_keywords"]:
        return False
    
    if variant not in ["anonymised", "anonymised_marked"]:
        
        if token in ["[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"] or token.startswith("["):
            return False
        
        if not any(c.isalnum() for c in token):
            return False
        
        if token.strip() in {";", ",", "(", ")", "{", "}", "[", "]", ":", "?", "!", ".", "=", "+", "-", "*", "/", "%", "&", "|", "<", ">", "==", "!=", "<=", ">="}:
            return False
        
        if token.lower() in TOKEN_PARTITIONING["syntax_keywords"]:
            return False
        
        clean_token = token.replace("Ġ", "").replace("##", "").replace("▁", "")
        
        if clean_token.startswith("java.") or clean_token.startswith("javax."):
            return False 
        
        java_packages = ["lang", "util", "io", "net", "math", "text", "time", "sql", "security", 
                        "awt", "swing", "beans", "reflect", "annotation", "concurrent", "nio"]
        java_packages_lower = [pkg.lower() for pkg in java_packages]
        
        
        token_lower = clean_token.lower()
        if token_lower.startswith("javax"):
            # Check if after "javax", there's a known package name
            remaining = token_lower[5:]
            for pkg in java_packages_lower:
                if remaining.startswith(pkg):
                    return False  # Java library class = syntax
        elif token_lower.startswith("java"):
            # Check if after "java", there's a known package name
            remaining = token_lower[4:]
            for pkg in java_packages_lower:
                if remaining.startswith(pkg):
                    return False  # Java library class = syntax
        
        if any(c.isupper() for c in token):
            return True
        
        if '_' in token:
            return True
        
        if token.isalnum():
            return True
        
        if any(c.isdigit() for c in token):
            return True
        
        clean_token = token.replace("Ġ", "").replace("##", "").replace("▁", "")
        if clean_token.startswith("/**") or clean_token.startswith("/*") or "/**" in token or "/*" in token:
            return True
        # Single-line comments: // ...
        if clean_token.startswith("//") or "//" in token:
            return True
        
        alphanumeric_parts = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*', token)
        
        if alphanumeric_parts:
            for part in alphanumeric_parts:
                if part.lower() in TOKEN_PARTITIONING["syntax_keywords"]:
                    continue
                
                if (any(c.isupper() for c in part) or 
                    '_' in part or 
                    (part.isalnum() and len(part) > 1)): 
                    return True
    
    return False

# ============================================================================
# PRINT CONFIGURATION SUMMARY
# ============================================================================

if __name__ == "__main__" or IN_COLAB:
    print("=" * 60)
    print("SHAP Experiments Configuration")
    print("=" * 60)
    print(f"Environment: {'Google Colab' if IN_COLAB else 'Local'}")
    print(f"GPU Type: {EXPERIMENT_CONFIG['gpu_type'].upper()}")
    print(f"GPU Name: {EXPERIMENT_CONFIG['gpu_name']}")
    print(f"GPU Memory: {EXPERIMENT_CONFIG['gpu_memory_gb']:.2f} GB")
    print(f"Device: {EXPERIMENT_CONFIG['device']}")
    print("-" * 60)
    print("SHAP Configuration:")
    print(f"  Tokenizer Type: {SHAP_CONFIG.get('tokenizer_type', 'native')}")
    print(f"  Subword Aggregation: {SHAP_CONFIG.get('subword_aggregation', 'sum')}")
    print(f"  K-means k: {SHAP_CONFIG['k_means_k']}")
    print(f"  K-means seed: {SHAP_CONFIG.get('k_means_seed', 42)}")
    print(f"  NSamples: {SHAP_CONFIG['nsamples']}")
    print(f"  L1 Reg: {SHAP_CONFIG['l1_reg']}")
    print(f"  Max Seq Length: {SHAP_CONFIG['max_seq_length']}")
    print(f"  Max Background: {SHAP_CONFIG['max_background_before_clustering']}")
    print(f"  Use AMP: {SHAP_CONFIG['use_amp']}")
    print(f"  Pin Memory: {SHAP_CONFIG.get('pin_memory', False)}")
    print("-" * 60)
    print("Experiment Configuration:")
    print(f"  Selection Method: {EXPERIMENT_CONFIG.get('selection_method', 'stratified')}")
    sample_percentage = EXPERIMENT_CONFIG.get('sample_percentage')
    if sample_percentage is not None:
        print(f"  Sample Percentage: {sample_percentage}% per pattern (ACTIVE - overrides fixed counts)")
        print(f"  Samples per pattern: {EXPERIMENT_CONFIG['samples_per_pattern']} (NOT USED - percentage mode)")
        print(f"  Max test samples: Calculated dynamically based on dataset size")
    else:
        print(f"  Samples per pattern: {EXPERIMENT_CONFIG['samples_per_pattern']}")
        print(f"  Max test samples: {EXPERIMENT_CONFIG['max_test_samples']}")
    print(f"  Batch size: {EXPERIMENT_CONFIG['batch_size']}")
    print(f"  Random seed: {EXPERIMENT_CONFIG.get('random_seed', 42)}")
    print(f"  Number of classes: {EXPERIMENT_CONFIG.get('num_classes', 13)}")
    print("-" * 60)
    print("Output Configuration:")
    print(f"  Save SHAP values: {EXPERIMENT_CONFIG.get('save_shap_values', True)}")
    print(f"  Save aggregated: {EXPERIMENT_CONFIG.get('save_aggregated', True)}")
    print(f"  Save visualizations: {EXPERIMENT_CONFIG.get('save_visualizations', True)}")
    print(f"  Output directory: {EXPERIMENT_CONFIG.get('output_dir', 'N/A')}")
    print("=" * 60)
