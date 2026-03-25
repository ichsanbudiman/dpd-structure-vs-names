import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
import shap
import transformers
DenseData = None
import logging
import datetime
import gc
from collections import defaultdict
from nltk.tokenize import TweetTokenizer
import warnings
import importlib
import config_shap_experiments
import time
import shutil
import tempfile
from safetensors.torch import load_file

try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings('ignore', category=ConvergenceWarning, module='sklearn.linear_model._least_angle')
except ImportError:
    pass
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn.linear_model._least_angle')
warnings.filterwarnings('ignore', message='.*Regressors in active set degenerate.*')
warnings.filterwarnings('ignore', message='.*Dropping a regressor.*')
warnings.filterwarnings('ignore', message='.*Reduce max_iter or increase eps.*')

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"

current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(current_dir))
sys.path.insert(0, str(parent_dir))


# Show which config file is being loaded
config_file_path = Path(__file__).parent / "config_shap_experiments.py"
print(f"[DEBUG] Loading config from: {config_file_path}")
print(f"[DEBUG] Config file exists: {config_file_path.exists()}")

importlib.reload(config_shap_experiments)
from config_shap_experiments import (
    MODELS, DATASET_VARIANTS, SHAP_CONFIG, EXPERIMENT_CONFIG, GPU_CONFIG,
    DATASET_PATH, get_model_path, is_identifier_token, TOKEN_PARTITIONING,
    load_label_mappings, get_configured_models, MODEL_PATHS
)

# Get tokenizer type from config (will be read fresh each time)
TOKENIZER_TYPE = SHAP_CONFIG.get("tokenizer_type", "native")

# Set up logging
logging.basicConfig(format="%(asctime)s - %(message)s", datefmt="%d-%b-%y %H:%M:%S", level=logging.INFO)
logging.getLogger("shap").setLevel(logging.WARNING)

class MetricsTracker:
    def __init__(self, output_dir, model_key, variant, gpu_available=True):
        self.output_dir = Path(output_dir)
        self.model_key = model_key
        self.variant = variant
        self.gpu_available = gpu_available and torch.cuda.is_available()
        self.steps = []
        self.current_step = None
        self.start_time = None
        self.peak_memory = {"allocated_gb": 0.0, "reserved_gb": 0.0}
        self.shap_sample_times = []
        self.shap_sample_peaks = []
        self.memory_timeline = []
        self.oom_errors = []  
        
        from memory_monitor import get_gpu_info
        self.gpu_info = get_gpu_info(self.gpu_available)
    
    def _get_memory_stats(self, use_max_allocated=False):
        from memory_monitor import get_gpu_memory_stats_with_max_reserved
        memory = get_gpu_memory_stats_with_max_reserved(self.gpu_available, use_max_allocated)
        # Update peak memory
        if memory["allocated_gb"] > self.peak_memory["allocated_gb"]:
            self.peak_memory["allocated_gb"] = memory["allocated_gb"]
        if memory["reserved_gb"] > self.peak_memory["reserved_gb"]:
            self.peak_memory["reserved_gb"] = memory["reserved_gb"]
        return memory
    
    def start_step(self, step_name):
        
        # End previous step if exists
        if self.current_step is not None:
            self.end_step()
        
        # Record start time
        step_start_time = time.time()
        if self.start_time is None:
            self.start_time = step_start_time
        
        # Get memory at start
        memory_start = self._get_memory_stats()
        
        # Initialize step data
        self.current_step = {
            "step": step_name,
            "start_time": step_start_time,
            "memory_start": memory_start
        }
    
    def end_step(self):
        if self.current_step is None:
            return
        
        # Record end time
        step_end_time = time.time()
        
        # Get memory at end
        memory_end = self._get_memory_stats()
        
        # Calculate elapsed time
        elapsed_time = step_end_time - self.current_step["start_time"]
        cumulative_time = step_end_time - self.start_time if self.start_time else elapsed_time
        
        # Calculate memory deltas
        memory_delta = {
            "delta_allocated_gb": memory_end["allocated_gb"] - self.current_step["memory_start"]["allocated_gb"],
            "delta_reserved_gb": memory_end["reserved_gb"] - self.current_step["memory_start"]["reserved_gb"]
        }
        
        step_record = {
            "step": self.current_step["step"],
            "time_elapsed_seconds": round(elapsed_time, 2),
            "cumulative_time_seconds": round(cumulative_time, 2),
            "gpu_memory": {
                **memory_end,
                **memory_delta
            }
        }
        
        # Round memory values
        for key in step_record["gpu_memory"]:
            if isinstance(step_record["gpu_memory"][key], float):
                step_record["gpu_memory"][key] = round(step_record["gpu_memory"][key], 2)
        
        self.steps.append(step_record)
        self.current_step = None
    
    def record_shap_sample(self, sample_time, peak_memory=None):
        """Record metrics for a single SHAP sample computation."""
        self.shap_sample_times.append(sample_time)
        if peak_memory:
            self.shap_sample_peaks.append(peak_memory)
    
    def start_shap_computation(self):
        """Start tracking SHAP computation step (aggregated across all samples)."""
        import time
        self.start_step("shap_computation")
        self.shap_sample_times = []
        self.shap_sample_peaks = []
        self.memory_timeline = []
        self.oom_errors = []
        
        if self.gpu_available:
            torch.cuda.reset_peak_memory_stats(0)
        
        from memory_monitor import create_timeline_snapshot
        self.shap_memory_before = self._get_memory_stats()
        self.memory_timeline.append(create_timeline_snapshot(0.0, self.shap_memory_before.copy(), is_peak=False))
    
    def record_memory_snapshot(self, relative_time=None, use_max_allocated=False):
        from memory_monitor import create_timeline_snapshot
        current_time = time.time()
        if relative_time is None:
            relative_time = current_time - self.current_step["start_time"] if self.current_step else 0.0
        memory = self._get_memory_stats(use_max_allocated=use_max_allocated)
        entry = create_timeline_snapshot(relative_time, memory, use_max_allocated, current_time)
        self.memory_timeline.append(entry)
    
    def record_oom_error(self, sample_idx, error_message):
        """
        Record OOM error with memory state.
        Delegates to oom_handler.capture_oom_state for capturing true peak memory.
        """
        from oom_handler import capture_oom_state
        record = capture_oom_state(sample_idx, error_message, self.gpu_available)
        self.oom_errors.append(record)
    
    def end_shap_computation(self, total_samples):
        """
        End SHAP computation step with aggregated statistics.
        
        CRITICAL: Peak memory is captured DURING allocation (via max_memory_allocated)
        in shap_sample_peaks, not after memory is freed. This ensures we capture
        the true peak memory usage.
        """
        import time
        
        if self.current_step is None or self.current_step["step"] != "shap_computation":
            return
        
        # Record memory after SHAP computation (may be low due to CPU offloading)
        memory_after = self._get_memory_stats(use_max_allocated=False)
        
        from memory_monitor import compute_shap_peak_memory
        peak_memory = compute_shap_peak_memory(
            self.shap_sample_peaks, self.gpu_available, memory_after
        )
        
        per_sample_stats = {}
        if self.shap_sample_times:
            per_sample_stats = {
                "avg_time_seconds": round(np.mean(self.shap_sample_times), 2),
                "min_time_seconds": round(np.min(self.shap_sample_times), 2),
                "max_time_seconds": round(np.max(self.shap_sample_times), 2)
            }
        
        if self.shap_sample_peaks:
            peak_allocated_list = [m.get("allocated_gb", 0) for m in self.shap_sample_peaks]
            per_sample_stats.update({
                "avg_peak_allocated_gb": round(np.mean(peak_allocated_list), 2),
                "min_peak_allocated_gb": round(np.min(peak_allocated_list), 2),
                "max_peak_allocated_gb": round(np.max(peak_allocated_list), 2)
            })
        
        # Update current step with SHAP-specific data
        step_end_time = time.time()
        elapsed_time = step_end_time - self.current_step["start_time"]
        cumulative_time = step_end_time - self.start_time if self.start_time else elapsed_time
        
        # Create step record with SHAP-specific structure
        step_record = {
            "step": "shap_computation",
            "time_elapsed_seconds": round(elapsed_time, 2),
            "cumulative_time_seconds": round(cumulative_time, 2),
            "total_samples": total_samples,
            "gpu_memory": {
                "before": {k: round(v, 2) for k, v in self.shap_memory_before.items()},
                "peak": {k: round(v, 2) for k, v in peak_memory.items()},
                "after": {k: round(v, 2) for k, v in memory_after.items()},
                "per_sample_stats": per_sample_stats,
                "memory_timeline": self.memory_timeline, 
                "oom_errors": self.oom_errors 
            }
        }
        
        # Replace the last step (which was shap_computation start)
        if self.steps and self.steps[-1]["step"] == "shap_computation":
            self.steps[-1] = step_record
        else:
            self.steps.append(step_record)
        
        self.current_step = None
    
    def get_summary(self):
        """Calculate overall summary statistics."""
        if not self.steps:
            return {}
        
        total_time = self.steps[-1]["cumulative_time_seconds"]
        
        # Find peak memory across all steps
        peak_allocated = 0.0
        peak_reserved = 0.0
        peak_step = None
        
        for step in self.steps:
            if step["step"] == "shap_computation":
                step_allocated = step["gpu_memory"]["peak"]["allocated_gb"]
                step_reserved = step["gpu_memory"]["peak"]["reserved_gb"]
            else:
                step_allocated = step["gpu_memory"]["allocated_gb"]
                step_reserved = step["gpu_memory"]["reserved_gb"]
            
            # Update peak if this step has higher memory
            if step_allocated > peak_allocated:
                peak_allocated = step_allocated
                peak_step = step["step"]
            if step_reserved > peak_reserved:
                peak_reserved = step_reserved
        
        # Calculate SHAP computation statistics
        shap_stats = {}
        shap_step = next((s for s in self.steps if s["step"] == "shap_computation"), None)
        if shap_step:
            total_samples = shap_step.get("total_samples", 0)
            shap_time = shap_step["time_elapsed_seconds"]
            shap_stats = {
                "total_samples": total_samples,
                "total_time_seconds": shap_time,
                "avg_time_per_sample_seconds": round(shap_time / total_samples, 2) if total_samples > 0 else 0,
                "samples_per_hour": round(total_samples / (shap_time / 3600), 2) if shap_time > 0 else 0
            }
        
        # Calculate memory breakdown
        memory_breakdown = {}
        model_step = next((s for s in self.steps if s["step"] == "model_loading"), None)
        if model_step:
            memory_breakdown["model_loading_delta_gb"] = model_step["gpu_memory"]["delta_allocated_gb"]
        
        explainer_step = next((s for s in self.steps if s["step"] == "shap_explainer_creation"), None)
        if explainer_step:
            memory_breakdown["explainer_creation_delta_gb"] = explainer_step["gpu_memory"]["delta_reserved_gb"]
        
        if shap_step:
            memory_breakdown["shap_computation_peak_delta_gb"] = round(
                shap_step["gpu_memory"]["peak"]["allocated_gb"] - shap_step["gpu_memory"]["before"]["allocated_gb"], 2
            )
        
        # Format total time
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)
        seconds = int(total_time % 60)
        time_formatted = f"{hours}h {minutes}m {seconds}s"
        
        return {
            "total_time_seconds": round(total_time, 2),
            "total_time_formatted": time_formatted,
            "peak_gpu_memory": {
                "allocated_gb": round(peak_allocated, 2),
                "reserved_gb": round(peak_reserved, 2),
                "step_occurred": peak_step
            },
            "shap_computation": shap_stats,
            "memory_breakdown": memory_breakdown
        }
    
    def save(self):
        """Save metrics to JSON file."""
        # End current step if exists
        if self.current_step is not None:
            self.end_step()
        
        # Get summary
        summary = self.get_summary()
        
        # Prepare config for serialization - include all requested parameters
        config_serializable = {
            "k_means_k": SHAP_CONFIG.get("k_means_k"),
            "nsamples": SHAP_CONFIG.get("nsamples"),
            "l1_reg": SHAP_CONFIG.get("l1_reg"),  # e.g., "num_features(50)"
            "max_background_before_clustering": SHAP_CONFIG.get("max_background_before_clustering"),
            "max_seq_length": SHAP_CONFIG.get("max_seq_length"),
            "batch_size": EXPERIMENT_CONFIG.get("batch_size", 1),
            "sample_percentage": EXPERIMENT_CONFIG.get("sample_percentage", None) or GPU_CONFIG.get("sample_percentage", None),
            "tokenizer_type": SHAP_CONFIG.get("tokenizer_type", "native"),
            "k_means_seed": getattr(self, 'effective_k_means_seed', SHAP_CONFIG.get("k_means_seed", 42)),  # Include actual seed used
            "random_seed": getattr(self, 'effective_random_seed', EXPERIMENT_CONFIG.get("random_seed", 42))  # Include actual seed used
        }
        
        # Create metrics dictionary
        metrics = {
            "experiment_metadata": {
                "model": self.model_key,
                "variant": self.variant,
                "timestamp": datetime.datetime.now().isoformat(),
                "config": config_serializable,
                "setup": self.setup_info  
            },
            "gpu_info": self.gpu_info,
            "steps": self.steps,
            "overall_summary": summary
        }
        
        metrics_file = self.output_dir / "execution_metrics.json"
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            with open(metrics_file, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            
            abs_path = metrics_file.absolute()
            print(f"\nSaved execution metrics to: {metrics_file}")
            print(f"Absolute path: {abs_path}")
            print(f"File exists: {metrics_file.exists()}")
        except Exception as e:
            print(f"\n ERROR saving execution metrics to {metrics_file}: {e}")
            print(f"Output directory: {self.output_dir}")
            print(f"Directory exists: {self.output_dir.exists()}")
            if self.output_dir.exists():
                print(f"Directory is writable: {os.access(self.output_dir, os.W_OK)}")
            raise
        
        try:
            script_dir = Path(__file__).parent
            tracker_output_dir = script_dir / "tracker_output"
            tracker_output_dir.mkdir(parents=True, exist_ok=True)
            
            existing_runs = []
            for file in tracker_output_dir.glob("run*.json"):
                try:
                    run_num = int(file.stem.replace("run", ""))
                    existing_runs.append(run_num)
                except ValueError:
                    continue
            
            next_run_num = max(existing_runs) + 1 if existing_runs else 1
            run_file = tracker_output_dir / f"run{next_run_num}.json"
            
            with open(run_file, 'w', encoding='utf-8') as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            
            run_abs_path = run_file.absolute()
            print(f"\n  Also saved to tracker_output: {run_file}")
            print(f"  Absolute path: {run_abs_path}")
            print(f"  File exists: {run_file.exists()}")
            print(f"  Run number: {next_run_num}")
            
        except Exception as e:
            print(f"\n  WARNING: Could not save to tracker_output: {e}")
        
        return metrics_file

class ModelWrapper:
    def __init__(self, model, tokenizer, token_dict, token_dict_reverse, max_length=512, tokenizer_type="native", tweet_tokenizer=None, use_cpu_offloading=True):
        self.model = model
        self.tokenizer = tokenizer  
        self.token_dict = token_dict
        self.token_dict_reverse = token_dict_reverse
        self.max_length = max_length
        self.tokenizer_type = tokenizer_type
        self.tweet_tokenizer = tweet_tokenizer if tweet_tokenizer else TweetTokenizer()
        self.use_cpu_offloading = use_cpu_offloading
        self.model.eval()
        
        try:
            self.original_device = next(self.model.parameters()).device
        except:
            self.original_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if self.use_cpu_offloading:
            if self.original_device.type != "cpu":
                print(f"[CPU Offloading] Moving model from {self.original_device} to CPU to save GPU memory")
                self.model = self.model.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                gc.collect()
    
    def predict(self, indexed_tokens):
        if len(indexed_tokens.shape) == 1:
            indexed_tokens = indexed_tokens.reshape(1, -1)
    
        if indexed_tokens.shape[1] > self.max_length:
            indexed_tokens = indexed_tokens[:, :self.max_length]
        
        token_sequences = []
        for seq in indexed_tokens:
            tokens = []
            for idx in seq:
                idx = int(idx)  
                if idx == 0:  
                    continue  
                if idx in self.token_dict and self.token_dict[idx] is not None:
                    tokens.append(self.token_dict[idx])
            if len(tokens) > self.max_length:
                tokens = tokens[:self.max_length]
            token_sequences.append(tokens)
        
        if self.tokenizer_type == "tweet":
            text_strings = [" ".join(tokens) if tokens else "" for tokens in token_sequences]
        else:
            text_strings = []
            for tokens in token_sequences:
                if not tokens:
                    text_strings.append("")
                    continue
                
                # Reconstruct text from tokens
                # Handle subword tokens (starting with ## or Ġ)
                text_parts = []
                for token in tokens:
                    if token.startswith("##") or token.startswith("Ġ"):
                        # Subword token - attach to previous without space
                        if text_parts:
                            text_parts[-1] += token.replace("##", "").replace("Ġ", "")
                        else:
                            text_parts.append(token.replace("##", "").replace("Ġ", ""))
                    else:
                        # Regular token
                        text_parts.append(token)
                
                text_strings.append(" ".join(text_parts))
        
        inputs = self.tokenizer(
            text_strings,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # Move model to GPU only during forward pass
        if self.use_cpu_offloading and torch.cuda.is_available():
            self.model = self.model.to("cuda")
            device = torch.device("cuda")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
            
            # Move results to CPU
            probs_numpy = probs.cpu().numpy()
            
            self.model = self.model.to("cpu")
            
            del outputs, probs, inputs
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            return probs_numpy
        else:
            device = next(self.model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
            
            return probs.cpu().numpy()

def get_background_size(background_data, default_k=None):
    if hasattr(background_data, 'data'):
        return background_data.data.shape[0]
    elif hasattr(background_data, 'shape'):
        return background_data.shape[0]
    elif hasattr(background_data, '__len__'):
        return len(background_data)
    else:
        return default_k if default_k is not None else 0

def load_model_and_tokenizer(model_path, device):
    print(f"Loading model from: {model_path}")
    
    if isinstance(device, str):
        device = torch.device(device)
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    gc.collect()
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    

    config_path = os.path.join(model_path, "config.json")
    if os.path.exists(config_path):
        try:
            import json
            with open(config_path, 'r') as f:
                config = json.load(f)
            print(f"Model config loaded successfully")
        except Exception as e:
            print(f"Warning: Could not read config.json: {e}")
    
    # Always prioritise loading tokenizer from fine-tuned model directory
    # This ensures we use the EXACT same tokenizer that was used during fine-tuning
    print(f"[Tokenizer] Loading tokenizer from fine-tuned model directory: {model_path}")
    
    tokenizer_files = [
        "tokenizer_config.json",
        "vocab.json",  # BERT-style tokenizers
        "vocab.txt",   # BERT-style tokenizers
        "merges.txt",  # BPE tokenizers (GPT, CodeBERT)
        "spiece.model",  # SentencePiece tokenizers (T5, CodeT5)
        "tokenizer.json"  # Fast tokenizers
    ]
    existing_tokenizer_files = [f for f in tokenizer_files if os.path.exists(os.path.join(model_path, f))]
    
    if existing_tokenizer_files:
        print(f"[Tokenizer] Found tokenizer files in model directory: {existing_tokenizer_files}")
    else:
        print(f"[Tokenizer] WARNING: No tokenizer files found in model directory!")
    
    tokenizer = None
    tokenizer_strategies = [
        {
            "name": "standard",
            "kwargs": {"trust_remote_code": True, "local_files_only": True}  # Force local files first
        },
        {
            "name": "standard_with_download",
            "kwargs": {"trust_remote_code": True, "local_files_only": False}  # Allow download if local fails
        },
        {
            "name": "load_from_base_slow",
            "kwargs": {"trust_remote_code": True, "use_fast": False}
        }
    ]
    
    tokenizer_error = None
    tokenizer_source = None  
    for strategy in tokenizer_strategies:
        try:
            print(f"Trying tokenizer loading strategy: {strategy['name']}...")
            tokenizer = AutoTokenizer.from_pretrained(model_path, **strategy['kwargs'])
            tokenizer_source = model_path
            print(f"Tokenizer loaded from fine-tuned model directory using {strategy['name']} strategy")
            break
        except Exception as e:
            error_msg = str(e)
            tokenizer_error = e
            print(f"Strategy {strategy['name']} failed: {error_msg[:200]}...")
            
            if "enum" in error_msg.lower() or "variant" in error_msg.lower() or "tokenizer_config" in error_msg.lower():
                print(f"Tokenizer config parsing error detected. Trying to fix...")
                try:
                    tokenizer_config_path = os.path.join(model_path, "tokenizer_config.json")
                    
                    if os.path.exists(tokenizer_config_path):
                        # Backup original
                        backup_path = tokenizer_config_path + ".backup"
                        if not os.path.exists(backup_path):
                            import shutil
                            shutil.copy2(tokenizer_config_path, backup_path)
                            print(f"Backed up tokenizer_config.json")
                        
                        # Read config
                        with open(tokenizer_config_path, 'r') as f:
                            tokenizer_config = json.load(f)
                        
                        problematic_keys = ['model_max_length', 'auto_map', 'model_type']
                        for key in problematic_keys:
                            if key in tokenizer_config:
                                print(f"Removing problematic key: {key}")
                                del tokenizer_config[key]
                        
                        # Save fixed config
                        with open(tokenizer_config_path, 'w') as f:
                            json.dump(tokenizer_config, f, indent=2)
                        
                        try:
                            tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
                            tokenizer_source = model_path
                            print(f"Tokenizer loaded after fixing config")
                            break
                        except:
                            if os.path.exists(backup_path):
                                shutil.copy2(backup_path, tokenizer_config_path)
                            raise
                    else:
                        print(f"WARNING: tokenizer_config.json not found in fine-tuned model directory!")
                        
                        if os.path.exists(config_path):
                            with open(config_path, 'r') as f:
                                model_config = json.load(f)
                            base_model_name = model_config.get('_name_or_path', 'Salesforce/codet5p-220m')
                            print(f"Attempting to load tokenizer from base model: {base_model_name}")
                            try:
                                tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
                                tokenizer_source = base_model_name
                                print(f"Tokenizer loaded from BASE MODEL (not fine-tuned model directory)")
                                break
                            except Exception as e3:
                                print(f"Failed to load from base model: {e3}")
                                raise
                except Exception as e2:
                    print(f"Config fix failed: {e2}")
                    continue
            continue
    
    if tokenizer is None:
        raise RuntimeError(
            f"Failed to load tokenizer from fine-tuned model directory: {model_path}\n"
            f"Last error: {tokenizer_error}\n\n"
            f"CRITICAL: The tokenizer must be loaded from the fine-tuned model directory\n"
        )
    
    # Verify tokenizer source and warn if not from fine-tuned model
    if tokenizer_source != model_path:
        print(f"\nWARNING: Tokenizer was NOT loaded from fine-tuned model directory!")
        print(f"Tokenizer source: {tokenizer_source}")
        print(f"Expected source: {model_path}")
        print(f"This may cause mismatches with the tokenizer used during fine-tuning!")
    else:
        print(f"Verified: Tokenizer loaded from fine-tuned model directory")
    
    # Get tokenizer class name for verification
    tokenizer_class = type(tokenizer).__name__
    print(f"Tokenizer type: {tokenizer_class}")
    
    if existing_tokenizer_files:
        print(f"Tokenizer files found: {len(existing_tokenizer_files)} file(s)")
    else:
        print(f"No tokenizer files found in model directory (loaded from cache or base model)")
    
    model = None
    loading_strategies = [
        # Strategy 1: Standard loading
        {
            "name": "standard",
            "kwargs": {"trust_remote_code": True}
        },
        # Strategy 2: Ignore mismatched keys (for version compatibility)
        {
            "name": "ignore_mismatched_keys",
            "kwargs": {"trust_remote_code": True, "ignore_mismatched_sizes": True}
        },
        # Strategy 3: Load with local_files_only=False (force re-download config if needed)
        {
            "name": "force_download_config",
            "kwargs": {"trust_remote_code": True, "local_files_only": False}
        }
    ]
    
    for strategy in loading_strategies:
        try:
            print(f"Trying loading strategy: {strategy['name']}...")
            model = AutoModelForSequenceClassification.from_pretrained(
                model_path,
                **strategy['kwargs']
            )
            print(f"Model loaded using {strategy['name']} strategy")
            break
        except Exception as e:
            error_msg = str(e)
            print(f"Strategy {strategy['name']} failed: {error_msg[:200]}...")
            
            if "import" in error_msg.lower() or "failed to import" in error_msg.lower():
                print(f"Import error detected. This may indicate a transformers installation issue.")
                print(f"Full error: {error_msg[:500]}")
                
                try:
                    
                    print(f"Transformers version: {transformers.__version__}")
                    try:
                        from transformers.models.t5 import modeling_t5
                        print(f"T5 modeling module importable")
                    except ImportError as ie:
                        print(f"T5 modeling module NOT importable: {ie}")
                        print(f"This suggests transformers installation is incomplete or corrupted.")
                        print(f"Try: pip install --upgrade --force-reinstall transformers")
                    
                    try:
                        from transformers.generation import utils
                        print(f"Generation utils importable")
                    except ImportError as ie:
                        print(f"Generation utils NOT importable: {ie}")
                except Exception as diag_e:
                    print(f"Could not diagnose transformers installation: {diag_e}")
             
            if "enum" in error_msg.lower() or "variant" in error_msg.lower() or "config" in error_msg.lower():
                print(f"Config parsing error detected. Trying alternative loading...")
                try:
                    try:
                        config = AutoConfig.from_pretrained(
                            model_path, 
                            trust_remote_code=True,
                            local_files_only=False
    )
                    except:
                        config_path = os.path.join(model_path, "config.json")
                        with open(config_path, 'r') as f:
                            config_dict = json.load(f)
                        
                        problematic_keys = ['model_type', 'architectures']
                        for key in problematic_keys:
                            if key in config_dict:
                                print(f"Removing problematic key: {key}")
                                del config_dict[key]
                        
                        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
                            json.dump(config_dict, tmp)
                            tmp_config_path = tmp.name
                        
                        try:
                            config = AutoConfig.from_json_file(tmp_config_path)
                        finally:
                            os.unlink(tmp_config_path)
                    
                    # Create model from config
                    model = AutoModelForSequenceClassification.from_config(config, trust_remote_code=True)
                    
                    state_dict_paths = [
                        os.path.join(model_path, "pytorch_model.bin"),
                        os.path.join(model_path, "model.safetensors"),
                        os.path.join(model_path, "model.bin")
                    ]
                    
                    state_dict = None
                    for state_path in state_dict_paths:
                        if os.path.exists(state_path):
                            try:
                                if state_path.endswith(".safetensors"):
                                    try:
                                        state_dict = load_file(state_path)
                                    except ImportError:
                                        print(f"safetensors not available, skipping {state_path}")
                                        continue
                                else:
                                    state_dict = torch.load(state_path, map_location="cpu")
                                print(f"Loaded state dict from {os.path.basename(state_path)}")
                                break
                            except Exception as e3:
                                print(f"Failed to load {state_path}: {e3}")
                                continue
                    
                    if state_dict:
                        # Load with strict=False to allow missing keys
                        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
                        if missing_keys:
                            print(f"Missing keys (expected): {len(missing_keys)} keys")
                        if unexpected_keys:
                            print(f"    Unexpected keys: {len(unexpected_keys)} keys")
                        print(f"   Model loaded by manually loading config and state dict")
                        break
                    else:
                        raise RuntimeError("Could not find or load model state dict")
                        
                except Exception as e2:
                    print(f"   Manual loading also failed: {e2}")
                    import traceback
                    traceback.print_exc()
                    continue
            continue
    
    if model is None:
        transformers_version = transformers.__version__
        
        error_details = (
            f"Failed to load model from {model_path} with all strategies.\n"
            f"\nDiagnostics:\n"
            f"- Transformers version: {transformers_version}\n"
            f"- Model path exists: {os.path.exists(model_path)}\n"
        )
        
        # Check if T5 modules are importable
        t5_importable = False
        gen_utils_importable = False
        try:
            from transformers.models.t5 import modeling_t5
            t5_importable = True
        except ImportError:
            pass
        
        try:
            from transformers.generation import utils
            gen_utils_importable = True
        except ImportError:
            pass
        
        error_details += (
            f"- T5 modeling module importable: {t5_importable}\n"
            f"- Generation utils importable: {gen_utils_importable}\n"
        )
        
        if not t5_importable or not gen_utils_importable:
            error_details += (
                f"\n CRITICAL: Transformers installation appears incomplete or corrupted.\n"
                f"  The T5 model code cannot be imported, which prevents loading CodeT5 models.\n"
                f"\n  SOLUTION: Reinstall transformers:\n"
                f"    pip install --upgrade --force-reinstall transformers\n"
                f"  Or in Colab, restart runtime and run Colab_Setup.ipynb again.\n"
            )
        
        error_details += (
            f"\nOther possible causes:\n"
            f"1. Model file corruption\n"
            f"2. Transformers version mismatch (model saved with different version)\n"
            f"3. Incompatible model format\n"
            f"\nTry:\n"
            f"- Re-saving the model with current transformers version\n"
            f"- Checking transformers version compatibility\n"
            f"- Verifying model files are complete\n"
            f"- Restarting Python kernel/runtime and reinstalling transformers"
        )
        
        raise RuntimeError(error_details)
    
    model.eval()
    
    # Clear cache before moving to device
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    model = model.to(device)
    
    # Clear cache after moving to device and print memory stats
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated(device) / (1024**3)
        reserved = torch.cuda.memory_reserved(device) / (1024**3)
        print(f"  Model loaded on {device}. GPU memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
    elif device.type == "cpu":
        print(f"  Model loaded on CPU (saves GPU memory for SHAP computation)")
    
    gc.collect()
    
    return model, tokenizer

def create_token_dictionary(train_texts, tokenizer, max_seq_length=512, tokenizer_type="native", tweet_tokenizer=None):
    if tokenizer_type == "tweet":
        print("Creating token dictionary using TweetTokenizer...")
        if tweet_tokenizer is None:
            tweet_tokenizer = TweetTokenizer()
        
        # Collect all unique tokens from training texts using TweetTokenizer
        bag_of_tokens = set()
        for text in train_texts:
            # Tokenize with TweetTokenizer (word-level)
            tokens = tweet_tokenizer.tokenize(text)
            bag_of_tokens.update(tokens)
    else:
        print("Creating token dictionary using model tokenizer...")
    bag_of_tokens = set()
    for text in train_texts:
        tokens = tokenizer.tokenize(text)
        bag_of_tokens.update(tokens)
    
    token_dict = {0: None}  # Index 0 reserved for padding/unknown tokens
    token_dict_reverse = {None: 0}
    
    for idx, token in enumerate(sorted(bag_of_tokens), start=1):
        token_dict[idx] = token
        token_dict_reverse[token] = idx
    
    print(f"  Created token dictionary with {len(token_dict)-1} unique tokens")
    return token_dict, token_dict_reverse

def tokenize_texts_to_indices(texts, tokenizer, token_dict_reverse, max_seq_length=512, tokenizer_type="native", tweet_tokenizer=None):
    indexed_sequences = []
    token_sequences = []
    
    if tokenizer_type == "tweet" and tweet_tokenizer is None:
        tweet_tokenizer = TweetTokenizer()
    
    for text in texts:
        if tokenizer_type == "tweet":
            tokens = tweet_tokenizer.tokenize(text)
        else:
            tokens = tokenizer.tokenize(text)
        
        original_length = len(tokens)
        
        if len(tokens) > max_seq_length:
            tokens = tokens[:max_seq_length]
        
        token_sequences.append(tokens)
        
        # Convert tokens to indices
        indices = []
        for token in tokens:  # tokens already truncated
            if token in token_dict_reverse:
                indices.append(token_dict_reverse[token])
            else:
                indices.append(0)  # Unknown token → 0
        
        # Pad to max_seq_length
        while len(indices) < max_seq_length:
            indices.append(0)  # Padding
        
        indexed_sequences.append(indices)
    
    return np.array(indexed_sequences), token_sequences

def build_kmeans_background(train_texts, tokenizer, token_dict_reverse, k=50, seed=42, max_samples=None, tokenizer_type="native", tweet_tokenizer=None):
    tokenizer_name = "TweetTokenizer" if tokenizer_type == "tweet" else "model tokenizer"
    print(f"Building k-means background (k={k}) using {tokenizer_name}...")
    
    texts_to_use = train_texts
    if max_samples and len(train_texts) > max_samples:
        np.random.seed(seed)
        indices = np.random.choice(len(train_texts), max_samples, replace=False)
        texts_to_use = [train_texts[i] for i in indices]
        print(f"  Sampled {max_samples} from {len(train_texts)} training samples")
    
    print(f"[DEBUG] Tokenizing background with max_seq_length={SHAP_CONFIG['max_seq_length']}")
    idx_train_data, token_sequences = tokenize_texts_to_indices(
        texts_to_use, 
        tokenizer, 
        token_dict_reverse,
        max_seq_length=SHAP_CONFIG["max_seq_length"],
        tokenizer_type=tokenizer_type,
        tweet_tokenizer=tweet_tokenizer
    )
    print(f"Converted to indexed format: shape {idx_train_data.shape} (expected: (n_samples, {SHAP_CONFIG['max_seq_length']}))")
    
    try:
        background_data = shap.kmeans(idx_train_data, k=k)
        print(f"  Created {k} background centroids using k-means")
        global DenseData
        if DenseData is None and hasattr(background_data, '__class__'):
            DenseData = type(background_data)
        
        # Map centroids to nearest real training examples for interpretability
        # This ensures background_tokens_ref corresponds to actual centroids
        try:
            from sklearn.metrics import pairwise_distances_argmin_min
            # background_data.data shape: (k, L), idx_train_data shape: (n_samples, L)
            indices, _ = pairwise_distances_argmin_min(background_data.data, idx_train_data)
            background_tokens_ref = [token_sequences[i] for i in indices]
        except ImportError:
            # Fallback: sklearn not available, use first k sequences as approximation
            print(f"  Warning: sklearn not available, using first {k} sequences as background reference")
            background_tokens_ref = token_sequences[:k] if len(token_sequences) >= k else token_sequences
    except Exception as e:
        print(f"  Warning: k-means failed ({e}), using random sample")
        # Fallback: use random sample
        np.random.seed(seed)
        if len(idx_train_data) > k:
            indices = np.random.choice(len(idx_train_data), k, replace=False)
            background_data = idx_train_data[indices].astype(np.int32)
        else:
            background_data = idx_train_data.astype(np.int32)
        background_tokens_ref = [token_sequences[i] for i in indices] if len(idx_train_data) > k else token_sequences
    
    return background_data, background_tokens_ref

def extract_class_shap_values(shap_values_result, pred_class_idx, n_features):
    # Case 1: SHAP returns a list of (n_samples, n_features) arrays, one per class
    if isinstance(shap_values_result, list):
        class_vals = shap_values_result[pred_class_idx]  # (n_samples, n_features) or (n_features,)
        class_vals = np.asarray(class_vals)
        if class_vals.ndim == 2:
            # assume (1, n_features)
            assert class_vals.shape[0] == 1, f"Unexpected class_vals.shape: {class_vals.shape}"
            return class_vals[0]
        elif class_vals.ndim == 1:
            # already (n_features,)
            return class_vals
        else:
            raise ValueError(f"Unexpected SHAP shape for class {pred_class_idx}: {class_vals.shape}")
    
    # Case 2: SHAP returns an ndarray
    arr = np.asarray(shap_values_result)
    if arr.ndim == 3:
        if arr.shape[0] == 1 and arr.shape[2] > pred_class_idx:
            assert arr.shape[1] == n_features, f"Expected {n_features} features, got shape {arr.shape}"
            return arr[0, :, pred_class_idx]  # (n_features,)
        elif arr.shape[0] > pred_class_idx and arr.shape[1] == 1:
            # (n_classes, n_samples, n_features) - shape (13, 1, 384)
            assert arr.shape[2] == n_features, f"Expected {n_features} features, got shape {arr.shape}"
            return arr[pred_class_idx, 0, :]  # (n_features,)
        else:
            raise ValueError(
                f"Cannot interpret 3D SHAP shape {arr.shape} "
                f"for pred_class_idx={pred_class_idx}, n_features={n_features}. "
                f"Expected either (n_classes, n_samples, n_features) or (n_samples, n_features, n_classes)"
            )
    if arr.ndim == 2:
        # Could be (n_samples, n_features) if single-output model
        if arr.shape[0] == 1 and arr.shape[1] == n_features:
            return arr[0]
        # Or (n_classes, n_features) if single sample but multi-output
        if arr.shape[1] == n_features and arr.shape[0] > pred_class_idx:
            return arr[pred_class_idx]
    if arr.ndim == 1:
        # If SHAP already gave us (n_features,)
        if arr.shape[0] == n_features:
            return arr
    
    raise ValueError(
        f"Cannot interpret SHAP values shape {arr.shape} "
        f"for pred_class_idx={pred_class_idx}, n_features={n_features}"
    )

def merge_subword_tokens(model_tokens, shap_values, aggregation_method="sum", tokenizer_type="native"):
    # If using TweetTokenizer, tokens are already word-level - no merging needed
    if tokenizer_type == "tweet":
        shap_values = np.array(shap_values).flatten()
        if len(model_tokens) != len(shap_values):
            min_len = min(len(model_tokens), len(shap_values))
            model_tokens = model_tokens[:min_len]
            shap_values = shap_values[:min_len]
        token_mapping = {i: [i] for i in range(len(model_tokens))}
        return model_tokens, shap_values.tolist(), token_mapping
    
    shap_values = np.array(shap_values).flatten()
    
    if len(model_tokens) != len(shap_values):
        min_len = min(len(model_tokens), len(shap_values))
        model_tokens = model_tokens[:min_len]
        shap_values = shap_values[:min_len]
    
    # Define aggregation function
    if aggregation_method == "sum":
        def aggregate_scores(scores):
            return np.sum(np.array(scores))
    elif aggregation_method == "rms":
        def aggregate_scores(scores):
            return np.sqrt(np.mean(np.array(scores) ** 2))
    elif aggregation_method == "mean_abs":
        def aggregate_scores(scores):
            return np.mean(np.abs(np.array(scores)))
    else:
        raise ValueError(f"Unknown aggregation method: {aggregation_method}. Use 'sum', 'rms', or 'mean_abs'")
    
    merged_words = []
    merged_shap_values = []
    token_mapping = {}  # Maps merged word index to list of original token indices
    just_saw_newline = False
    
    i = 0
    while i < len(model_tokens):
        current_token = model_tokens[i]
        current_shap = shap_values[i]
        
        # Handle special tokens
        clean_token_for_marker = current_token.replace("Ġ", "").replace("##", "").replace("▁", "")
        if clean_token_for_marker.startswith("[") and clean_token_for_marker.endswith("]"):
            if clean_token_for_marker in TOKEN_PARTITIONING.get("syntax_markers", []):
                if merged_words:
                    # Current word is already complete, just add the marker
                    pass
                merged_words.append(clean_token_for_marker)
                merged_shap_values.append(current_shap)
                word_idx = len(merged_words) - 1
                token_mapping[word_idx] = [i]
                i += 1
                continue
            else:
                i += 1
                continue
        
        # Skip other model special tokens that shouldn't be merged
        if current_token in ["<s>", "</s>", "[CLS]", "[SEP]", "[PAD]", "[UNK]", "[MASK]"]:
            i += 1
            continue
        
        if current_token == "Ċ":
            just_saw_newline = True
            # Skip Ċ token (it's a boundary marker, not part of the word)
            i += 1
            continue
        
        # Handle semicolon FIRST (before filtering) - merge with preceding token (statement terminator)
        clean_token_for_semicolon = current_token.replace("Ġ", "").replace("##", "").replace("▁", "")
        if clean_token_for_semicolon == ";" or current_token == ";":
            if merged_words:
                # Merge semicolon with the last word
                merged_words[-1] += ";"
                merged_shap_values[-1] += current_shap
                # Update token mapping
                word_idx = len(merged_words) - 1
                if word_idx not in token_mapping:
                    token_mapping[word_idx] = []
                token_mapping[word_idx].append(i)
            else:
                # No previous word - start new word with semicolon (unusual but handle gracefully)
                merged_words.append(";")
                merged_shap_values.append(current_shap)
                word_idx = len(merged_words) - 1
                token_mapping[word_idx] = [i]
            i += 1
            continue
        
        # Filter out spurious tokens like "ĉ" and "ĊĊ" (malformed tokens)
        clean_token_check = current_token.replace("Ġ", "").replace("##", "").replace("▁", "").strip()
        # Filter out single non-alphanumeric characters (like "ĉ")
        # BUT: Don't filter semicolon (already handled above) or dot (part of FQNs like "java.util.List")
        # NOTE: ĉ is technically alphanumeric (Unicode letter), so check explicitly
        is_spurious_token = (
            len(clean_token_check) == 1 and 
            clean_token_check not in [";", "."] and  # Keep semicolon and dot (they merge with words)
            (clean_token_check == "ĉ" or (not clean_token_check.isalnum()))
        )
        if is_spurious_token:
            # ĉ or other spurious token - skip it and ensure next token starts new word
            just_saw_newline = True  # Treat ĉ as word boundary
            i += 1
            continue
        # Filter out tokens that are just "ĊĊ" or start with "Ċ" (but not single "Ċ" which is handled above)
        if current_token.startswith("Ċ") and current_token != "Ċ":
            # This is a malformed token like "ĊĊ" - skip it
            i += 1
            continue
        
        # Token merging rules:
        # - "Ġ" prefix = start of NEW word (space marker) - remove prefix and start new word
        # - "##" prefix = continuation (BERT-style) - merge with previous word
        # - "▁" prefix = continuation (SentencePiece-style) - merge with previous word
        # - No prefix = continuation (subword piece) - merge with previous word
        # - Ċ = word boundary (already handled above - ends word, starts new word)
        
        if current_token.startswith("Ġ"):
            # "Ġ" prefix means START of new word (space marker)
            # End current word if exists (it's already complete)
            # Start new word with cleaned token (remove "Ġ" prefix)
            clean_token = current_token.replace("Ġ", "").strip()
            if clean_token:  # Only add if there's actual content
                merged_words.append(clean_token)
                merged_shap_values.append(current_shap)
                word_idx = len(merged_words) - 1
                token_mapping[word_idx] = [i]
                just_saw_newline = False  # Reset flag (Ġ also starts new word)
        elif current_token.startswith("##") or current_token.startswith("▁"):
            # Continuation token (BERT-style "##" or SentencePiece-style "▁")
            # Merge with previous word if exists (unless we just saw Ċ)
            clean_token = current_token.replace("##", "").replace("▁", "").strip()
            if clean_token:  # Only merge if there's actual content
                if just_saw_newline or not merged_words:
                    # Just saw Ċ or no previous word - start new word
                    merged_words.append(clean_token)
                    merged_shap_values.append(current_shap)
                    word_idx = len(merged_words) - 1
                    token_mapping[word_idx] = [i]
                    just_saw_newline = False  # Reset flag
                else:
                    # Merge with previous word
                    merged_words[-1] += clean_token
                    merged_shap_values[-1] += current_shap
                    # Update token mapping
                    word_idx = len(merged_words) - 1
                    if word_idx not in token_mapping:
                        token_mapping[word_idx] = []
                    token_mapping[word_idx].append(i)
        else:
            # Token without "Ġ", "##", or "▁" prefix
            # This is a continuation (subword piece) - merge with previous word
            # UNLESS we just saw Ċ (newline) OR it's the first token - then start new word
            clean_token = current_token.strip()
            if clean_token:  # Only merge if there's actual content
                if just_saw_newline or not merged_words:
                    # Just saw Ċ or no previous word - start new word
                    merged_words.append(clean_token)
                    merged_shap_values.append(current_shap)
                    word_idx = len(merged_words) - 1
                    token_mapping[word_idx] = [i]
                    just_saw_newline = False  # Reset flag
                else:
                    # Merge with previous word (subword continuation)
                    merged_words[-1] += clean_token
                    merged_shap_values[-1] += current_shap
                    # Update token mapping
                    word_idx = len(merged_words) - 1
                    if word_idx not in token_mapping:
                        token_mapping[word_idx] = []
                    token_mapping[word_idx].append(i)
        
        i += 1
    
    return merged_words, np.array(merged_shap_values), token_mapping


def merge_subword_tokens_anonymized(model_tokens, shap_values, aggregation_method="sum", tokenizer_type="native"):
    # If using TweetTokenizer, tokens are already word-level - no merging needed
    if tokenizer_type == "tweet":
        shap_values = np.array(shap_values).flatten()
        if len(model_tokens) != len(shap_values):
            min_len = min(len(model_tokens), len(shap_values))
            model_tokens = model_tokens[:min_len]
            shap_values = shap_values[:min_len]
        
        token_mapping = {i: [i] for i in range(len(model_tokens))}
        
        return model_tokens, shap_values.tolist(), token_mapping
    # Ensure shap_values is a 1D numpy array
    shap_values = np.array(shap_values).flatten()
    
    if len(model_tokens) != len(shap_values):
        min_len = min(len(model_tokens), len(shap_values))
        model_tokens = model_tokens[:min_len]
        shap_values = shap_values[:min_len]
    
    if aggregation_method == "sum":
        def aggregate_scores(scores):
            return np.sum(np.array(scores))
    elif aggregation_method == "rms":
        def aggregate_scores(scores):
            return np.sqrt(np.mean(np.array(scores) ** 2))
    elif aggregation_method == "mean_abs":
        def aggregate_scores(scores):
            return np.mean(np.abs(np.array(scores)))
    else:
        raise ValueError(f"Unknown aggregation method: {aggregation_method}. Use 'sum', 'rms', or 'mean_abs'")
    
    shap_scores = []
    for token_idx, (token, score) in enumerate(zip(model_tokens, shap_values)):
        if token in ["<s>", "</s>"]:
            continue
        
        if isinstance(score, (np.ndarray, np.generic)):
            score = float(np.array(score).item())
        else:
            score = float(score)
        
        shap_scores.append((token, score))
    
    merged_tokens = []
    merged_scores = []
    current_word = ""
    current_scores = []
    
    in_multiline_comment = False  # /** ... */
    in_singleline_comment = False  # // ...
    comment_tokens = []
    comment_scores = []
    is_sequence_start = True 
    
    for token_idx, (token, score) in enumerate(shap_scores):
        if token == "Ċ":
            if current_word:
                merged_tokens.append(current_word)
                merged_scores.append(aggregate_scores(current_scores))
                current_word = ""
                current_scores = []
            
            if in_singleline_comment:
                if comment_tokens:
                    merged_comment = "".join(comment_tokens)
                    merged_comment_score = aggregate_scores(comment_scores)
                    merged_tokens.append(merged_comment)
                    merged_scores.append(merged_comment_score)
                in_singleline_comment = False
                comment_tokens = []
                comment_scores = []
            
            # Skip adding Ċ itself to merged tokens (it's a separator)
            is_sequence_start = False 
            continue
        
        # Handle multi-line comment start: /** or /*
        # Check for comment markers (may have Ġ prefix or be split)
        # Some tokenizers (CodeBERT, GraphCodeBERT) remove /** entirely!
        clean_token_for_check = token.replace("Ġ", "").replace("##", "").replace("▁", "")
        
        # Check for explicit comment markers
        has_comment_marker = (
            clean_token_for_check == "/**" or clean_token_for_check == "/*" or 
            token.endswith("/**") or token.endswith("/*") or
            "/**" in clean_token_for_check or "/*" in clean_token_for_check
        )
        
        is_comment_start_pattern = False
        if not has_comment_marker and not (in_multiline_comment or in_singleline_comment):
            if is_sequence_start or (token_idx < 5 and len(merged_tokens) == 0):
                comment_start_words = ["copyright", "this", "source", "code", "available", 
                                      "agreement", "you", "should", "received", "copy"]
                clean_token_lower = clean_token_for_check.lower()
                if any(word in clean_token_lower for word in comment_start_words):
                    is_comment_start_pattern = True
                    is_sequence_start = False  
        
        if (has_comment_marker or is_comment_start_pattern) and not (in_multiline_comment or in_singleline_comment):
            # End current word if exists
            if current_word:
                merged_tokens.append(current_word)
                merged_scores.append(aggregate_scores(current_scores))
                current_word = ""
                current_scores = []
            
            # Start multi-line comment
            in_multiline_comment = True
            # If tokenizer removed /**, add it back for consistency
            if is_comment_start_pattern and not has_comment_marker:
                comment_tokens = ["/**", token]  # Reconstruct comment start
                comment_scores = [0.0, score]  # Give /** zero SHAP (it was removed)
            else:
                comment_tokens = [token]
                comment_scores = [score]
            continue
        
        # Handle multi-line comment end: */
        clean_token_for_check = token.replace("Ġ", "").replace("##", "").replace("▁", "")
        # Also check for comment end pattern: "package" or "import" after comment suggests */ was removed
        is_comment_end_pattern = False
        if in_multiline_comment and clean_token_for_check not in ["*/"] and not token.endswith("*/"):
            code_keywords = ["package", "import", "public", "class", "interface", "enum"]
            if clean_token_for_check.lower() in code_keywords:
                is_comment_end_pattern = True
        
        if ((clean_token_for_check == "*/" or token.endswith("*/")) or is_comment_end_pattern) and in_multiline_comment:
            # If comment end pattern (not explicit */), don't include current token in comment
            if is_comment_end_pattern:
                # Add */ back for consistency (tokenizer removed it)
                comment_tokens.append("*/")
                comment_scores.append(0.0)
            else:
                comment_tokens.append(token)
                comment_scores.append(score)
            
            # Merge comment into one token
            merged_comment = "".join(comment_tokens)
            merged_comment_score = aggregate_scores(comment_scores)
            merged_tokens.append(merged_comment)
            merged_scores.append(merged_comment_score)
            # Reset comment state
            in_multiline_comment = False
            comment_tokens = []
            comment_scores = []
            
            if is_comment_end_pattern:
                pass
            else:
                continue
        
        # Handle single-line comment start: //
        # Check for comment markers (may have Ġ prefix)
        # Only start if not already inside a comment
        clean_token_for_check = token.replace("Ġ", "").replace("##", "").replace("▁", "")
        if (clean_token_for_check == "//" or token.endswith("//")) and not (in_multiline_comment or in_singleline_comment):
            # End current word if exists
            if current_word:
                merged_tokens.append(current_word)
                merged_scores.append(aggregate_scores(current_scores))
                current_word = ""
                current_scores = []
            
            # Start single-line comment
            in_singleline_comment = True
            comment_tokens = [token]
            comment_scores = [score]
            continue
        
        clean_token_for_spurious = token.replace("Ġ", "").replace("##", "").replace("▁", "").strip()
        is_spurious = (
            len(clean_token_for_spurious) == 1 and 
            clean_token_for_spurious not in [".", ";"] and 
            not clean_token_for_spurious.isalnum()
        )
        if is_spurious:
            if current_word:
                merged_tokens.append(current_word)
                merged_scores.append(aggregate_scores(current_scores))
                current_word = ""
                current_scores = []
            continue
        
        if token.startswith("Ċ") and token != "Ċ":
            if current_word:
                merged_tokens.append(current_word)
                merged_scores.append(aggregate_scores(current_scores))
                current_word = ""
                current_scores = []
            continue
        
        clean_token_for_marker = token.replace("Ġ", "").replace("##", "").replace("▁", "")
        if clean_token_for_marker.startswith("[") and clean_token_for_marker.endswith("]"):
            if clean_token_for_marker in TOKEN_PARTITIONING.get("syntax_markers", []):
                if current_word:
                    merged_tokens.append(current_word)
                    merged_scores.append(aggregate_scores(current_scores))
                    current_word = ""
                    current_scores = []
                

                merged_tokens.append(clean_token_for_marker)
                merged_scores.append(score)
                continue
            else:
                continue
        
        if in_multiline_comment or in_singleline_comment:
            max_comment_length = 200  
            if len(comment_tokens) >= max_comment_length:
                print(f"   WARNING: Comment exceeded {max_comment_length} tokens. "
                      f"Closing comment early (likely truncated sequence).")
                merged_comment = "".join(comment_tokens) + " [TRUNCATED]"
                merged_comment_score = aggregate_scores(comment_scores)
                merged_tokens.append(merged_comment)
                merged_scores.append(merged_comment_score)
                # Reset comment state
                in_multiline_comment = False
                in_singleline_comment = False
                comment_tokens = []
                comment_scores = []
            else:
                # Normal comment collection
                comment_tokens.append(token)
                comment_scores.append(score)
                continue
        
        # Normal token processing (existing logic)
        clean_token = token.replace("Ġ", "")
        
        if token.startswith("Ġ"):
            if current_word:
                merged_tokens.append(current_word)
                merged_scores.append(aggregate_scores(current_scores))
            
            # Start new word
            current_word = clean_token
            current_scores = [score]
        elif token.startswith("##") or token.startswith("▁"):
            # Continuation token (BERT-style "##" or SentencePiece-style "▁")
            if token.startswith("##"):
                clean_token = token.replace("##", "")
            else:
                clean_token = token.replace("▁", "")
            
            current_word += clean_token
            current_scores.append(score)
        else:
            # Regular token without "Ġ", "##", or "▁" prefix
            # In BPE tokenization (GPT-2, CodeBERT, GraphCodeBERT style):
            # - "Ġ" prefix = space before token (start of new word)
            # - No prefix = continuation of previous token (subword piece)
            # 
            # Exception: Punctuation tokens should be separate (not merged with identifiers)
            # Java punctuation that should be separate: ";", ",", "(", ")", "{", "}", "[", "]", etc.
            # But "." should be merged (part of fully qualified names like "java.lang.String")
            clean_token = token.replace("Ġ", "").replace("##", "").replace("▁", "")
            separate_punctuation = {",", "(", ")", "{", "}", "[", "]", ":", "?", "!"}
            
            if clean_token == ";" or token == ";":
                if current_word:
                    current_word += ";"
                    current_scores.append(score)
                    continue
                else:
                    current_word = ";"
                    current_scores = [score]
                    continue
            if clean_token == "." or token == ".":
                if current_word:
                    # Merge dot with current word
                    current_word += "."
                    current_scores.append(score)
                    continue
                else:
                    current_word = "."
                    current_scores = [score]
                    continue
            
            # Check if this is a standalone punctuation token (e.g., ",", "(")
            if clean_token in separate_punctuation or token in separate_punctuation:
                if current_word and (current_word.startswith("java.") or current_word.startswith("javax.")):
                    current_word += clean_token
                    current_scores.append(score)
                    continue
                
                # Normal case: separate punctuation
                if current_word:
                    merged_tokens.append(current_word)
                    merged_scores.append(aggregate_scores(current_scores))
                    current_word = ""
                    current_scores = []
                
                merged_tokens.append(clean_token)
                merged_scores.append(score)
                continue
            
            # Handle tokens that END with punctuation (e.g., "Method;", "method()", "var,")
            token_was_split = False
            if len(clean_token) > 1:
                is_java_library_class = (
                    clean_token.startswith("java.") or 
                    clean_token.startswith("javax.") or
                    (current_word and (current_word.startswith("java.") or current_word.startswith("javax.")))
                )
                
                punctuation_endings = [",", ")", "(", "{", "}", "[", "]", ":", "?", "!"]
                for punct_end in punctuation_endings:
                    if clean_token.endswith(";"):
                        break  # Don't split tokens ending with semicolon
                    
                    if clean_token.endswith(punct_end):
                        # If this is a Java library class, DON'T split - keep as one token
                        if is_java_library_class:
                            break  # Don't split, fall through to normal continuation logic
                        
                        # Split: everything before punctuation + punctuation
                        identifier_part = clean_token[:-len(punct_end)]
                        punct_part = clean_token[-len(punct_end):]
                        
                        if current_word:
                            merged_tokens.append(current_word)
                            merged_scores.append(aggregate_scores(current_scores))
                            current_word = ""
                            current_scores = []
                        
                        # Add identifier part (if not empty) - merge with current_word or start new
                        if identifier_part:
                            if current_word:
                                current_word += identifier_part
                                current_scores.append(score)
                            else:
                                current_word = identifier_part
                                current_scores = [score]
                        
                        merged_tokens.append(punct_part)
                        merged_scores.append(score)
                        
                        token_was_split = True
                        break
                
            
            if token_was_split:
                continue
            
            # SPECIAL HANDLING FOR ANONYMIZED DATA:
            # Detect anonymized identifier keywords: "var", "cls", "meth", "ctor", "param"
            anonymized_keywords = {"var", "cls", "meth", "ctor", "param"}
            is_anonymized_keyword = clean_token.lower() in anonymized_keywords
            
            if is_anonymized_keyword:
                if current_word:
                    if "." not in current_word and len(current_word) > 3:
                        pass
                    
                    merged_tokens.append(current_word)
                    merged_scores.append(aggregate_scores(current_scores))
                    current_word = ""
                    current_scores = []
                
                # Start new anonymized identifier
                current_word = clean_token
                current_scores = [score]
                continue
            
            if current_word and current_word.lower() in anonymized_keywords:
                is_single_letter = len(clean_token) == 1
                is_uppercase_letter = is_single_letter and clean_token.isupper()
                
                # Check if next token is a boundary (Ġ or Ċ)
                has_next = (token_idx + 1 < len(model_tokens))
                next_is_boundary = False
                if has_next:
                    next_token = model_tokens[token_idx + 1]
                    next_is_boundary = (next_token.startswith("Ġ") or next_token == "Ċ" or 
                                       next_token.strip() == "Ċ")
                
                if is_uppercase_letter and current_word.lower() == current_word and next_is_boundary:
                    merged_tokens.append(current_word)
                    merged_scores.append(aggregate_scores(current_scores))
                    current_word = clean_token
                    current_scores = [score]
                    continue
                
                current_word += clean_token
                current_scores.append(score)
                continue
            
            potential_keyword = (current_word + clean_token).lower() if current_word else clean_token.lower()
            if potential_keyword in anonymized_keywords and current_word:
                if current_word.lower() in ["cl", "me", "ct", "pa"]:
                    current_word += clean_token
                    current_scores.append(score)
                    continue
                else:
                    current_word += clean_token
                    current_scores.append(score)
            elif current_word:
                is_single_letter = len(clean_token) == 1
                is_uppercase_letter = is_single_letter and clean_token.isupper()
                
                if is_uppercase_letter and current_word.lower() in anonymized_keywords:
                    merged_tokens.append(current_word)
                    merged_scores.append(aggregate_scores(current_scores))
                    current_word = clean_token
                    current_scores = [score]
                else:
                    current_word += clean_token
                    current_scores.append(score)
            else:
                current_word = clean_token
                current_scores = [score]
    
    if current_word:
        merged_tokens.append(current_word)
        merged_scores.append(aggregate_scores(current_scores))
    
    if in_multiline_comment or in_singleline_comment:
        if comment_tokens:
            comment_length = len(comment_tokens)
            max_reasonable_comment_length = 100
            
            if comment_length > max_reasonable_comment_length:
                print(f"   WARNING: Unclosed comment detected with {comment_length} tokens. "
                      f"This may indicate truncated sequence (max_seq_length) or malformed code. "
                      f"Truncating comment to first {max_reasonable_comment_length} tokens.")
                comment_tokens = comment_tokens[:max_reasonable_comment_length]
                comment_scores = comment_scores[:max_reasonable_comment_length]
            else:
                comment_type = "multi-line" if in_multiline_comment else "single-line"
                print(f"   WARNING: Unclosed {comment_type} comment detected ({comment_length} tokens). "
                      f"This may indicate truncated sequence (max_seq_length) or malformed code. "
                      f"Merging partial comment.")
            
            merged_comment = "".join(comment_tokens)
            if in_multiline_comment and not merged_comment.endswith("*/"):
                merged_comment += " [UNCLOSED]"
            elif in_singleline_comment and not merged_comment.endswith("Ċ"):
                merged_comment += " [UNCLOSED]"
            
            merged_comment_score = aggregate_scores(comment_scores)
            merged_tokens.append(merged_comment)
            merged_scores.append(merged_comment_score)
    
    # POST-PROCESSING FOR ANONYMIZED DATA:
    # Split tokens at anonymized identifier boundaries and insert dots in Java FQN
    anonymized_keywords = {"var", "cls", "meth", "ctor", "param"}
    
    def insert_dots_in_fqn(word):
        if "." in word or len(word) < 4:
            return word
        
        java_prefixes = ["org", "java", "javax", "com", "net"]
        word_lower = word.lower()
        original_word = word  # Preserve case
        
        for prefix in java_prefixes:
                    if word_lower.startswith(prefix) and len(word) > len(prefix):
                        prefix_part = original_word[:len(prefix)]
                        rest = original_word[len(prefix):]
                        rest_lower = rest.lower()
                        known_parts = ["jbehave", "core", "lang", "annotation", "reflect", "util", "steps", "configuration", "annotations"]
                        known_parts_sorted = sorted(known_parts, key=len, reverse=True)  # Longest first to avoid partial matches
                        
                        result = prefix_part + "."
                        remaining = rest
                        remaining_lower = rest_lower
                        last_pos = 0
                        
                        while last_pos < len(remaining_lower):
                            best_match = None
                            best_idx = len(remaining_lower)
                            
                            for part in known_parts_sorted:
                                idx = remaining_lower.find(part, last_pos)
                                if idx != -1 and idx < best_idx:
                                    best_idx = idx
                                    best_match = part
                            
                            if best_match is None:
                                break
                            
                            if best_idx > last_pos:
                                result += remaining[last_pos:best_idx] + "."
                            
                            
                            part_len = len(best_match)
                            result += remaining[best_idx:best_idx+part_len] + "."
                            last_pos = best_idx + part_len
                        
                        # Add remaining part
                        if last_pos < len(remaining):
                            result += remaining[last_pos:]
                        
                        while ".." in result:
                            result = result.replace("..", ".")
                        result = result.rstrip(".")
                        
                        
                        if result.count(".") == 1:  
                            if "jbehave" in rest_lower:
                                idx = rest_lower.find("jbehave") + len("jbehave")
                                if idx < len(rest):
                                    result = prefix_part + "." + rest[:idx] + "." + rest[idx:]
                            else:
                                result = prefix_part + "." + rest
                        
                        return result
        
        return word
    
    final_tokens = []
    final_scores = []
    
    for token, score in zip(merged_tokens, merged_scores):
        # Skip special marker tokens - they should not be processed for keyword splitting
        if token.startswith("[") and token.endswith("]") and token in TOKEN_PARTITIONING.get("syntax_markers", []):
            final_tokens.append(token)
            final_scores.append(score)
            continue
        
        token_lower = token.lower()
        
        keyword_positions = []
        for kw in anonymized_keywords:
            pos = 0
            while True:
                pos = token_lower.find(kw, pos)
                if pos == -1:
                    break
                
                char_before = token_lower[pos-1] if pos > 0 else None
                char_after_idx = pos + len(kw)
                char_after = token_lower[char_after_idx] if char_after_idx < len(token_lower) else None
                
                
                is_at_start = (pos == 0)
                is_after_non_letter = (char_before and not char_before.isalpha())
                is_followed_by_anonymized_pattern = (char_after and (char_after.isupper() or char_after.isdigit() or char_after == "_"))
                is_followed_by_lowercase = (char_after and char_after.islower())
                is_preceded_by_letter = (char_before and char_before.isalpha())
                
                is_valid_match = (
                    (is_at_start and is_followed_by_anonymized_pattern) or
                    (is_at_start and not is_followed_by_lowercase) or
                    is_after_non_letter or
                    (is_preceded_by_letter and is_followed_by_anonymized_pattern)
                )
                
                if (is_preceded_by_letter and is_followed_by_lowercase and not is_followed_by_anonymized_pattern) or \
                   (is_at_start and is_followed_by_lowercase and not is_followed_by_anonymized_pattern):
                    is_valid_match = False
                
                if is_valid_match:
                    keyword_positions.append((pos, kw))
                
                pos += 1
        
        if keyword_positions:
            # Sort by position
            keyword_positions.sort(key=lambda x: x[0])
            
            # Split token at each keyword position
            last_pos = 0
            for pos, kw in keyword_positions:
                if pos > last_pos:
                    before_part = token[last_pos:pos]
                    if before_part:
                        before_part = insert_dots_in_fqn(before_part)
                        final_tokens.append(before_part)
                        final_scores.append(score) 
                

                identifier_start = pos
                identifier_end = pos + len(kw)
                while identifier_end < len(token) and (token[identifier_end].isalnum() or token[identifier_end] == "_"):
                    identifier_end += 1
                
                identifier_part = token[identifier_start:identifier_end]
                
                if identifier_part.lower().startswith(kw) and len(identifier_part) > len(kw):
                    if identifier_part[len(kw)] != "_":
                        identifier_part = identifier_part[:len(kw)] + "_" + identifier_part[len(kw):]
                
                final_tokens.append(identifier_part)
                final_scores.append(score)  
                
                last_pos = identifier_end
            
            if last_pos < len(token):
                remaining = token[last_pos:]
                if remaining:
                    remaining = insert_dots_in_fqn(remaining)
                    final_tokens.append(remaining)
                    final_scores.append(score)  
        else:
            processed_token = insert_dots_in_fqn(token)
            final_tokens.append(processed_token)
            final_scores.append(score)
    
    filtered_tokens = []
    filtered_scores = []
    for token, score in zip(final_tokens, final_scores):
        clean_token = token.replace("Ġ", "").replace("##", "").replace("▁", "")
        if len(clean_token) == 1 and clean_token not in [".", ";"] and not clean_token.isalnum():
            continue 
        
        if clean_token and all(c == "ĉ" for c in clean_token):
            continue 
        
        cleaned = clean_token.strip("ĉ")
        if not cleaned:  
            continue
        
        if cleaned != clean_token:
            filtered_tokens.append(cleaned)
            filtered_scores.append(score)
        else:
            filtered_tokens.append(token)
            filtered_scores.append(score)
    
    merged_tokens = filtered_tokens
    merged_scores = filtered_scores
    
    anonymized_keywords = {"var", "cls", "meth", "ctor", "param"}
    final_tokens_before_cleanup = []
    final_scores_before_cleanup = []
    normalization_count = 0
    for token, score in zip(merged_tokens, merged_scores):
        original_token = token
        token_lower = token.lower()
        # Check if token starts with anonymized keyword
        for kw in anonymized_keywords:
            if token_lower.startswith(kw) and len(token) > len(kw):
                char_after = token[len(kw)]
                if char_after == "-":
                    token = token[:len(kw)] + "_" + token[len(kw)+1:]
                    normalization_count += 1
                elif char_after != "_":
                    token = token[:len(kw)] + "_" + token[len(kw):]
                    normalization_count += 1
                break  # Only normalize once (token can only start with one keyword)
        final_tokens_before_cleanup.append(token)
        final_scores_before_cleanup.append(score)
    
    if normalization_count > 0:
        print(f"  [Fix] Normalized {normalization_count} anonymized identifier tokens (hyphens->underscores, inserted missing separators)")
    
    merged_tokens = final_tokens_before_cleanup
    merged_scores = final_scores_before_cleanup
    
    final_tokens = []
    final_scores = []
    for token, score in zip(merged_tokens, merged_scores):
        if token.startswith("[") and token.endswith("]") and token in TOKEN_PARTITIONING.get("syntax_markers", []):
            final_tokens.append(token)  # Keep marker as-is
            final_scores.append(score)
            continue
        
        clean_token = token.replace("Ġ", "").replace("##", "").replace("▁", "")
        final_tokens.append(clean_token)
        final_scores.append(score)
    
    token_mapping = [(i, [i]) for i in range(len(final_tokens))]
    
    return final_tokens, np.array(final_scores), token_mapping

def partition_tokens(tokens, variant):
   
    identifier_indices = []
    syntax_indices = []
    
    for i, token in enumerate(tokens):
        if is_identifier_token(token, variant):
            identifier_indices.append(i)
        else:
            syntax_indices.append(i)
    
    return identifier_indices, syntax_indices

def aggregate_shap_values(shap_values, identifier_indices, syntax_indices):
    identifier_shap = np.sum([shap_values[i] for i in identifier_indices]) if identifier_indices else 0.0
    syntax_shap = np.sum([shap_values[i] for i in syntax_indices]) if syntax_indices else 0.0
    
    # Binary vote: which contributes more?
    if abs(identifier_shap) > abs(syntax_shap):
        vote = "identifier"
    elif abs(syntax_shap) > abs(identifier_shap):
        vote = "syntax"
    else:
        vote = "tie"
    
    return {
        "identifier_shap_sum": float(identifier_shap),
        "syntax_shap_sum": float(syntax_shap),
        "identifier_count": len(identifier_indices),
        "syntax_count": len(syntax_indices),
        "vote": vote,
        "identifier_indices": identifier_indices,
        "syntax_indices": syntax_indices
    }

def run_shap_for_model_variant(model_key, variant, output_base_dir, dataset_path=None, k_means_seed=None, random_seed=None, eval_variant=None):
    
    effective_eval_variant = eval_variant if eval_variant is not None else variant
    
    print("\n" + "="*80)
    print(f"Running SHAP for Model: {model_key.upper()}")
    print(f"  Training variant: {variant.upper()} (model)")
    print(f"  Background variant: {effective_eval_variant.upper()} (matches test distribution)")
    print(f"  Evaluation variant: {effective_eval_variant.upper()} (test samples)")
    if eval_variant is not None and eval_variant != variant:
        print(f"  [CROSS-VARIANT] Model trained on {variant.upper()}, background & test from {effective_eval_variant.upper()}")
        print(f"  [CROSS-VARIANT] Background matches test distribution for correct imputation semantics")
    print("="*80)
    
    effective_k_means_seed = k_means_seed if k_means_seed is not None else SHAP_CONFIG.get("k_means_seed", 42)
    effective_random_seed = random_seed if random_seed is not None else EXPERIMENT_CONFIG.get("random_seed", 42)
    
    print(f"  k_means_seed: {effective_k_means_seed} {'(from command-line)' if k_means_seed is not None else '(from config)'}")
    print(f"  random_seed: {effective_random_seed} {'(from command-line)' if random_seed is not None else '(from config)'}")
    
    print(f" Model path: {model_key}, Variant: {variant}")
    model_path = get_model_path(model_key, variant)
    
    if model_path is None:
        print(f"  ERROR: Model path not configured for {model_key}-{variant}")
        return None
    
    if not os.path.exists(model_path):
        print(f"  ERROR: Model path does not exist: {model_path}")
        return None
    
    if variant not in DATASET_VARIANTS:
        print(f"  ERROR: Unknown variant '{variant}'. Available variants: {list(DATASET_VARIANTS.keys())}")
        return None
    
    variant_info = DATASET_VARIANTS[variant]
    if effective_eval_variant not in DATASET_VARIANTS:
        print(f"  ERROR: Unknown eval_variant '{effective_eval_variant}'. Available variants: {list(DATASET_VARIANTS.keys())}")
        return None
    
    eval_variant_info = DATASET_VARIANTS[effective_eval_variant]
    
    if model_key not in MODELS:
        print(f"  ERROR: Unknown model '{model_key}'. Available models: {list(MODELS.keys())}")
        return None
    
    seed_suffix = ""
    if effective_k_means_seed != 42 or effective_random_seed != 42:
        seed_suffix = f"_km{effective_k_means_seed}_rs{effective_random_seed}"
    
    eval_suffix = ""
    if eval_variant is not None and eval_variant != variant:
        eval_suffix = f"_eval{effective_eval_variant}"
    
    output_dir = Path(output_base_dir) / f"{model_key}_{variant}{eval_suffix}{seed_suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    tracker = MetricsTracker(output_dir, model_key, variant, gpu_available=torch.cuda.is_available())
    tracker.effective_k_means_seed = effective_k_means_seed  # Store for metrics
    tracker.effective_random_seed = effective_random_seed  # Store for metrics
    tracker.start_step("setup")
    
    actual_dataset_path = dataset_path if dataset_path is not None else DATASET_PATH
    
    print(f"\nLoading dataset from: {actual_dataset_path}")
    df = pd.read_csv(actual_dataset_path)
    df.columns = df.columns.str.lower()
    
    # Get background data (use eval_variant for cross-variant, variant for in-domain)
    if effective_eval_variant != variant:
        # Cross-variant: Use eval_variant for background (matches test distribution)
        print(f"  [CROSS-VARIANT] Loading background from {effective_eval_variant.upper()} variant (matches test distribution)")
        if eval_variant_info["column"] not in df.columns:
            print(f"  ERROR: Column '{eval_variant_info['column']}' not found in dataset")
            print(f"  Available columns: {list(df.columns)}")
            tracker.end_step()
            return None
        background_texts = df[eval_variant_info["column"]].dropna().tolist()
        background_texts = [str(t).strip() for t in background_texts if str(t).strip()]
        print(f"  Loaded {len(background_texts)} background samples from '{effective_eval_variant}' variant")
    else:
        if variant_info["column"] not in df.columns:
            print(f"  ERROR: Column '{variant_info['column']}' not found in dataset")
            print(f"  Available columns: {list(df.columns)}")
            tracker.end_step()
            return None
        background_texts = df[variant_info["column"]].dropna().tolist()
        background_texts = [str(t).strip() for t in background_texts if str(t).strip()]
        print(f"  [IN-DOMAIN] Using training variant '{variant}' for background (matches test distribution)")
    
    # Get training data (for reference/info, but token dictionary will be built from background_texts)
    if variant_info["column"] not in df.columns:
        print(f"  ERROR: Column '{variant_info['column']}' not found in dataset")
        print(f"  Available columns: {list(df.columns)}")
        tracker.end_step()
        return None
    
    train_texts = df[variant_info["column"]].dropna().tolist()
    train_texts = [str(t).strip() for t in train_texts if str(t).strip()]
    print(f"  Loaded {len(train_texts)} training samples for variant '{variant}' (for reference)")
    
    # Record setup information
    setup_info = {
        "model_path": str(model_path),
        "dataset_path": str(actual_dataset_path),
        "training_variant": variant,
        "training_variant_column": variant_info["column"],
        "background_variant": effective_eval_variant,  # Background matches test distribution
        "background_variant_column": eval_variant_info["column"],
        "eval_variant": effective_eval_variant,
        "eval_variant_column": eval_variant_info["column"],
        "num_training_samples": len(train_texts),
        "num_background_samples": len(background_texts),
        "token_dictionary_source": effective_eval_variant,  # Dictionary built from background/test data
        "output_dir": str(output_dir),
        "is_cross_variant": (eval_variant is not None and eval_variant != variant),
        "note": "Background and token dictionary use eval_variant to match test distribution. This ensures: (1) correct SHAP imputation semantics, (2) all test tokens (e.g., ANON placeholders) are represented in feature space"
    }
    
    tracker.end_step()
    
    tracker.setup_info = setup_info
    # Step 1: Initial state (after setup, before model loading)
    tracker.start_step("initial_state")
    tracker.end_step()
    
    if torch.cuda.is_available():
        allocated_before_load = torch.cuda.memory_allocated(0) / (1024**3)
        reserved_before_load = torch.cuda.memory_reserved(0) / (1024**3)
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        free_before_load = total_memory - reserved_before_load
        
        print(f"  [Initial GPU Memory Check]")
        print(f"    Allocated: {allocated_before_load:.2f} GB")
        print(f"    Reserved: {reserved_before_load:.2f} GB")
        print(f"    Free: {free_before_load:.2f} GB")
        
        if allocated_before_load > 30.0:
            print(f"  WARNING: GPU memory is already high ({allocated_before_load:.2f} GB allocated).")
            print(f"  This may cause OOM errors. Consider restarting the runtime to clear GPU memory.")
            print(f"  Will attempt to proceed with aggressive memory management...")
    
    # Step 2: Model loading
    tracker.start_step("model_loading")
    
    # Load model FIRST (needed to create predictor for tokenization)
    use_cpu_offloading = True  # Enable CPU offloading to prevent OOM
    load_device = "cpu" if use_cpu_offloading else EXPERIMENT_CONFIG["device"]
    
    if use_cpu_offloading:
        print(f"  [CPU Offloading] Loading model directly to CPU (saves GPU memory)")
        # Clear any existing GPU memory before loading
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
        gc.collect()
    
    try:
        model, tokenizer = load_model_and_tokenizer(
            model_path,
            load_device  # Load to CPU if CPU offloading enabled
        )
    except Exception as e:
        print(f"  ERROR: Failed to load model: {e}")
        tracker.end_step()
        return None
    
    tracker.end_step()
    
    print(f"\nLoading label mappings for model...")
    label2id, id2label = load_label_mappings(model_path=model_path)
    if label2id and id2label:
        print(f"  [INFO] Loaded label mappings: {len(label2id)} classes")
        print(f"  [INFO] Classes: {list(label2id.keys())}")
    else:
        print(f"  [WARNING] Label mappings not found. Will use model's config if available.")
        try:
            if hasattr(model, 'config') and hasattr(model.config, 'label2id'):
                label2id = model.config.label2id
                id2label = model.config.id2label
                print(f"  [INFO] Using label mappings from model.config: {len(label2id)} classes")
        except Exception as e:
            print(f"  [WARNING] Could not load label mappings from model.config: {e}")
    
    # Verify model is on correct device
    model_device = next(model.parameters()).device
    print(f"  Model loaded on device: {model_device}")
    if use_cpu_offloading and model_device.type != "cpu":
        print(f"    WARNING: Model is on {model_device} but CPU offloading is enabled. Moving to CPU...")
        model = model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        gc.collect()
        print(f"   Model moved to CPU")
    
    tokenizer_type = SHAP_CONFIG.get("tokenizer_type", "native")
    
    tweet_tokenizer = None
    if tokenizer_type == "tweet":
        tweet_tokenizer = TweetTokenizer()
        print(f"\nUsing TweetTokenizer for SHAP features (model tokenizer still used for encoding)")
    else:
        print(f"\nUsing model's native tokenizer for SHAP features")
    
    # Step 3: Token dictionary creation
    tracker.start_step("token_dictionary_creation")
    
    tokenizer_name = "TweetTokenizer" if tokenizer_type == "tweet" else "model's native tokenizer"
    print(f"Creating token dictionary using {tokenizer_name}...")
    print(f"  Building dictionary from background/test data (variant: {effective_eval_variant.upper()})")
    print(f"  This ensures all tokens in test samples are represented in the feature space")
    token_dict, token_dict_reverse = create_token_dictionary(
        background_texts,  # ← Use background_texts, not train_texts!
        tokenizer, 
        max_seq_length=SHAP_CONFIG["max_seq_length"],
        tokenizer_type=tokenizer_type,
        tweet_tokenizer=tweet_tokenizer
    )
    
    tracker.end_step()
    

    print(f"\n[DEBUG] Config values being used:")
    print(f"  SHAP_CONFIG['k_means_k'] = {SHAP_CONFIG['k_means_k']}")
    print(f"  SHAP_CONFIG['max_seq_length'] = {SHAP_CONFIG['max_seq_length']} ")
    print(f"  SHAP_CONFIG['nsamples'] = {SHAP_CONFIG['nsamples']}")
    print(f"  SHAP_CONFIG['l1_reg'] = {SHAP_CONFIG['l1_reg']}")
    print(f"  SHAP_CONFIG['max_background_before_clustering'] = {SHAP_CONFIG['max_background_before_clustering']}")
    print(f"  SHAP_CONFIG['tokenizer_type'] = {SHAP_CONFIG.get('tokenizer_type', 'native')} ")
    print(f"  EXPERIMENT_CONFIG['gpu_type'] = {EXPERIMENT_CONFIG['gpu_type']}")
    print(f"  EXPERIMENT_CONFIG['gpu_name'] = {EXPERIMENT_CONFIG['gpu_name']}")
    print(f"  EXPERIMENT_CONFIG['sample_percentage'] = {EXPERIMENT_CONFIG.get('sample_percentage', None)}")
    
    # CRITICAL: Validate config values match expected (OOM prevention)
    config_errors = []
    if SHAP_CONFIG["k_means_k"] != 30:
        config_errors.append(f"k_means_k is {SHAP_CONFIG['k_means_k']}, expected 30")
    if SHAP_CONFIG["nsamples"] != 30:
        config_errors.append(f"nsamples is {SHAP_CONFIG['nsamples']}, expected 30")
    if SHAP_CONFIG["l1_reg"] != "num_features(30)":
        config_errors.append(f"l1_reg is {SHAP_CONFIG['l1_reg']}, expected 'num_features(30)'")
    if SHAP_CONFIG["max_background_before_clustering"] != 1300:
        config_errors.append(f"max_background_before_clustering is {SHAP_CONFIG['max_background_before_clustering']}, expected 1300")
    if SHAP_CONFIG.get("max_seq_length", 512) != 512:
        config_errors.append(f"max_seq_length is {SHAP_CONFIG.get('max_seq_length', 512)}, expected 512")
    
    if config_errors:
        print("\n" + "="*80)
        print("CRITICAL CONFIG VALIDATION ERRORS")
        print("="*80)
        for error in config_errors:
            print(f"  ERROR: {error}")
        print("\n  These incorrect values may cause OOM errors!")
        print("  Possible causes:")
        print("    1. Python module cache - restart Python kernel/runtime")
        print("    2. Config file not reloaded - check importlib.reload()")
        print("    3. Wrong config file being imported")
        print("="*80 + "\n")
    else:
        print("\n  Config validation passed - all values match expected (OOM-safe) settings")
    
    if SHAP_CONFIG.get("tokenizer_type", "native") != "native":
        print(f"\n   WARNING: tokenizer_type is '{SHAP_CONFIG.get('tokenizer_type', 'native')}', not 'native'")
    
    # Use config value (should be 30 for A100)
    actual_k = SHAP_CONFIG["k_means_k"]
    
    # Step 4: K-means background building
    tracker.start_step("kmeans_background_building")
    
    # Use background_texts (matches test distribution for correct imputation semantics)
    background_data, background_tokens_ref = build_kmeans_background(
        background_texts,  
        tokenizer,
        token_dict_reverse,
        k=actual_k,
        seed=effective_k_means_seed, 
        max_samples=SHAP_CONFIG["max_background_before_clustering"],
        tokenizer_type=tokenizer_type,
        tweet_tokenizer=tweet_tokenizer
    )
    
    tracker.end_step()
    n_background = get_background_size(background_data, default_k=SHAP_CONFIG["k_means_k"])
    
    background_info = {
        "training_variant": variant,
        "background_variant": effective_eval_variant,
        "k": SHAP_CONFIG["k_means_k"],
        "seed": effective_k_means_seed,
        "n_background": n_background,
        "tokenizer_type": tokenizer_type,
        "background_samples": background_tokens_ref[:10] if isinstance(background_tokens_ref, list) else [], 
        "note": "Background uses eval_variant to match test distribution for correct imputation semantics"
    }
    
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "background_info.json", "w") as f:
        json.dump(background_info, f, indent=2)
    
    # Step 5: Test sample selection
    tracker.start_step("test_sample_selection")
    
    selection_method = EXPERIMENT_CONFIG.get("selection_method", "stratified")
    max_test_samples = EXPERIMENT_CONFIG.get("max_test_samples", len(train_texts))
    sample_percentage = EXPERIMENT_CONFIG.get("sample_percentage", None)
    random_seed = effective_random_seed
    
    if eval_variant_info["column"] not in df.columns:
        print(f"  ERROR: Column '{eval_variant_info['column']}' not found in dataset")
        print(f"  Available columns: {list(df.columns)}")
        tracker.end_step()
        return None
    
    df_variant = df[[eval_variant_info["column"], "pattern"]].dropna(subset=[eval_variant_info["column"]])
    
    if "pattern" in df_variant.columns:
        before_filter_counts = df_variant["pattern"].value_counts().to_dict()
        print(f"  Dataset pattern distribution (from CSV): {before_filter_counts}")
        print(f"  Total samples in eval variant column '{eval_variant_info['column']}': {len(df_variant)}")
    
    if effective_eval_variant == variant:
        df_variant_stripped = df_variant[eval_variant_info["column"]].astype(str).str.strip()
        train_texts_set = set(train_texts)  # Same as background_texts for in-domain
    else:
        print(f"  [CROSS-VARIANT] Filtering test samples to match background distribution ({effective_eval_variant.upper()})")
        print(f"  [CROSS-VARIANT] Background and test samples from same variant for correct imputation semantics")
        df_variant_stripped = df_variant[eval_variant_info["column"]].astype(str).str.strip()
        background_texts_set = set(background_texts)  # Use background_texts for filtering
        train_texts_set = background_texts_set  # Filter by background, not training texts
    
    if train_texts_set is not None:
        matches = df_variant_stripped.isin(train_texts_set)
        n_matches = matches.sum()
        n_total = len(df_variant)
        
        if n_matches < n_total:
            reference_name = "training texts" if effective_eval_variant == variant else "background texts"
            print(f"  WARNING: Only {n_matches}/{n_total} rows match {reference_name} after string normalization")
            if "pattern" in df_variant.columns:
                unmatched = df_variant[~matches]
                if len(unmatched) > 0:
                    unmatched_counts = unmatched["pattern"].value_counts().to_dict()
                    print(f"  Unmatched patterns: {unmatched_counts}")
        
        df_variant = df_variant[matches]
    
    if "pattern" in df_variant.columns:
        dataset_pattern_counts = df_variant["pattern"].value_counts().to_dict()
        print(f"  Dataset pattern distribution (after filtering): {dataset_pattern_counts}")
        print(f"  Total samples available for test selection: {len(df_variant)}")
    
    if selection_method == "stratified" and "pattern" in df_variant.columns and len(df_variant) > 0:
        try:
            patterns = df_variant["pattern"].dropna().unique()
            
            if len(patterns) > 0:
                if sample_percentage is not None and 0 < sample_percentage <= 100:
                    print(f"  Using percentage-based sampling: {sample_percentage}% per pattern")
                    test_rows = []
                    pattern_samples_info = [] 
                    patterns_list = sorted(patterns) 
                    
                    for pattern in patterns_list:
                        pattern_df = df_variant[df_variant["pattern"] == pattern]
                        n_samples = max(1, int(len(pattern_df) * sample_percentage / 100))
                        n_samples = min(n_samples, len(pattern_df)) 
                        
                        if n_samples > 0:
                            pattern_sample = pattern_df.sample(n=n_samples, random_state=random_seed)
                            test_rows.append(pattern_sample)
                            pattern_samples_info.append((pattern, n_samples, len(pattern_df)))
                    
                    if len(test_rows) > 0:
                        df_test = pd.concat(test_rows, ignore_index=True)
                        total_selected = len(df_test)
                        print(f"  Selected {total_selected} test samples (method: percentage-based)")
                        print(f"  Pattern distribution:")
                        for pattern, n_selected, n_available in pattern_samples_info:
                            print(f"    {pattern}: {n_selected}/{n_available} samples ({sample_percentage}% of {n_available} available)")
                    else:
                        df_test = df_variant.sample(n=min(max_test_samples, len(df_variant)), random_state=random_seed).reset_index(drop=True)
                else:
                    base_samples_per_pattern = max_test_samples // len(patterns)
                    remainder = max_test_samples % len(patterns)
                    
                    pattern_counts = df_variant["pattern"].value_counts().to_dict()
                    min_available = min(pattern_counts.values()) if pattern_counts else 0
                    
                    if min_available < base_samples_per_pattern:
                        print(f"  Warning: Some patterns have fewer than {base_samples_per_pattern} samples available")
                        print(f"    Minimum available: {min_available} samples per pattern")
                        base_samples_per_pattern = min_available
                        remainder = 0
                    
                    test_rows = []
                    patterns_list = sorted(patterns) 
                    
                    for i, pattern in enumerate(patterns_list):
                        pattern_df = df_variant[df_variant["pattern"] == pattern]
                        n_samples = base_samples_per_pattern + (1 if i < remainder else 0)
                        n_samples = min(n_samples, len(pattern_df))
                        
                        if n_samples > 0:
                            pattern_sample = pattern_df.sample(n=n_samples, random_state=random_seed)
                            test_rows.append(pattern_sample)
                    
                    if len(test_rows) > 0:
                        df_test = pd.concat(test_rows, ignore_index=True)
                    else:
                        df_test = df_variant.sample(n=min(max_test_samples, len(df_variant)), random_state=random_seed).reset_index(drop=True)
            else:
                df_test = df_variant.sample(n=min(max_test_samples, len(df_variant)), random_state=random_seed).reset_index(drop=True)
        except Exception as e:
            print(f"  Warning: Stratified sampling failed ({e}), using simple random sample")
            df_test = df_variant.sample(n=min(max_test_samples, len(df_variant)), random_state=random_seed).reset_index(drop=True)
    elif selection_method == "random":
        df_test = df_variant.sample(n=min(max_test_samples, len(df_variant)), random_state=random_seed).reset_index(drop=True)
    else:
        df_test = df_variant.head(max_test_samples).reset_index(drop=True)
    
    test_texts = df_test[eval_variant_info["column"]].tolist()
    true_labels = df_test["pattern"].tolist() if "pattern" in df_test.columns else [None] * len(test_texts)
    
    if not (sample_percentage is not None and 0 < sample_percentage <= 100 and selection_method == "stratified"):
        print(f"  Selected {len(test_texts)} test samples (method: {selection_method})")
        if "pattern" in df_test.columns:
            pattern_counts = df_test["pattern"].value_counts().to_dict()
            print(f"  Pattern distribution: {pattern_counts}")
    
    tracker.end_step()
    
    # Step 6: SHAP explainer creation
    tracker.start_step("shap_explainer_creation")
    
    print("\nCreating SHAP KernelExplainer...")

    if torch.cuda.is_available():
        allocated_before = torch.cuda.memory_allocated(0) / (1024**3)
        reserved_before = torch.cuda.memory_reserved(0) / (1024**3)
        print(f"  Memory before explainer: {allocated_before:.2f} GB allocated, {reserved_before:.2f} GB reserved")
        
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize() 
    gc.collect()
    use_cpu_offloading = True
    model_wrapper = ModelWrapper(
        model, 
        tokenizer, 
        token_dict, 
        token_dict_reverse,
        max_length=SHAP_CONFIG["max_seq_length"],
        tokenizer_type=tokenizer_type,
        tweet_tokenizer=tweet_tokenizer,
        use_cpu_offloading=use_cpu_offloading
    )
    
    # Verify model is on CPU 
    model_device = next(model.parameters()).device
    if use_cpu_offloading:
        if model_device.type != "cpu":
            print(f"    WARNING: Model is on {model_device} but should be on CPU. Moving...")
            model = model.to("cpu")
            model_wrapper.model = model_wrapper.model.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            gc.collect()
        else:
            print(f"  [CPU Offloading] Model confirmed on CPU. GPU memory saved.")
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()
        
            allocated = torch.cuda.memory_allocated(0) / (1024**3)
            reserved = torch.cuda.memory_reserved(0) / (1024**3)
            print(f"  [CPU Offloading] GPU memory after clearing: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
        gc.collect()
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated(0) / (1024**3)
        reserved = torch.cuda.memory_reserved(0) / (1024**3)
        total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        free_memory = total_memory - reserved
        print(f"  Memory before explainer: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved, {free_memory:.2f} GB free")
    
        n_bg_original = get_background_size(background_data, default_k=SHAP_CONFIG["k_means_k"])
        print(f"  Using background size from config: {n_bg_original} samples")
        
        # Warn if memory is low, but don't automatically reduce
        if allocated > 30.0:
            print(f"    WARNING: High GPU memory usage ({allocated:.2f} GB allocated).")
            print(f"    Consider reducing k_means_k in config if OOM errors occur.")
        elif free_memory < 10.0:
            print(f"    WARNING: Low free GPU memory ({free_memory:.2f} GB free).")
            print(f"    Consider reducing k_means_k or nsamples in config if OOM errors occur.")
        
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()
        
        allocated_after = torch.cuda.memory_allocated(0) / (1024**3)
        reserved_after = torch.cuda.memory_reserved(0) / (1024**3)
        free_after = total_memory - reserved_after
        print(f"  Memory after clearing: {allocated_after:.2f} GB allocated, {reserved_after:.2f} GB reserved, {free_after:.2f} GB free")
    
    if hasattr(background_data, 'data'):
        if isinstance(background_data.data, memoryview):
            data_array = np.array(background_data.data, dtype=np.int32, copy=True)
            if DenseData is not None:
                effective_background = DenseData(data_array, background_data.group_names)
            else:
                effective_background = data_array
        else:
            if isinstance(background_data.data, torch.Tensor):
                data_array = background_data.data.cpu().numpy().astype(np.int32)
                if DenseData is not None:
                    effective_background = DenseData(data_array, background_data.group_names)
                else:
                    effective_background = data_array
            else:
                effective_background = background_data
    else:
        if isinstance(background_data, memoryview):
            effective_background = np.array(background_data, dtype=np.int32, copy=True)
        elif isinstance(background_data, torch.Tensor):
            effective_background = background_data.cpu().numpy().astype(np.int32)
        elif isinstance(background_data, np.ndarray):
            effective_background = background_data
        else:
            effective_background = np.array(background_data, dtype=np.int32, copy=True)
    
    n_background = get_background_size(effective_background, default_k=0)
    if n_background == 0:
        raise ValueError(
            "Background set is empty – cannot create KernelExplainer. "
            "Check train_texts size and SHAP_CONFIG['k_means_k']."
        )
    
    print(f"  [CPU Offloading] Creating explainer with CPU background data (saves GPU memory)")
    
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()
        gc.collect()
        allocated_final = torch.cuda.memory_allocated(0) / (1024**3)
        reserved_final = torch.cuda.memory_reserved(0) / (1024**3)
        print(f"  [Final check] GPU memory before explainer creation: {allocated_final:.2f} GB allocated, {reserved_final:.2f} GB reserved")
        
        if allocated_final > 30.0:
            print(f"    WARNING: GPU memory is still high ({allocated_final:.2f} GB). This may cause OOM.")
            print(f"  Consider restarting the runtime to clear GPU memory.")
    
    try:
        explainer = shap.KernelExplainer(
            model_wrapper.predict,
            effective_background, 
            link="logit",  
            feature_names=None
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
            print(f"  ERROR: CUDA OOM when creating explainer. Trying with smaller background (error recovery only)...")
            n_bg = get_background_size(effective_background, default_k=SHAP_CONFIG["k_means_k"])
            if n_bg > 10:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                if hasattr(effective_background, 'data'):
                    sliced_data = np.array(effective_background.data[:10], dtype=np.int32, copy=True)
                    if DenseData is not None:
                        effective_background = DenseData(sliced_data, effective_background.group_names)
                    else:
                        effective_background = sliced_data
                else:
                    # Ensure it's a numpy array, not a memoryview, and on CPU
                    effective_background = np.array(effective_background[:10], dtype=np.int32, copy=True)
                print(f"  WARNING: Using error recovery fallback background size (10 samples) due to OOM.")
                print(f"  Original config background size was {n_bg}. Results may differ from config.")
                explainer = shap.KernelExplainer(
                    model_wrapper.predict,
                    effective_background,  # CPU numpy array
                    link="logit",
                    feature_names=None
                )
                print(f"  Created explainer with error recovery fallback background (10 samples)")
            else:
                raise e
        else:
            raise e
    
    # Log the actual background size used (may differ from config only if OOM error recovery was used)
    n_bg = get_background_size(effective_background, default_k=SHAP_CONFIG["k_means_k"])
    print(f"  Created SHAP explainer with {n_bg} background samples (config: {SHAP_CONFIG['k_means_k']})")
    
    # Print memory stats after explainer creation
    if torch.cuda.is_available():
        allocated_after = torch.cuda.memory_allocated(0) / (1024**3)
        reserved_after = torch.cuda.memory_reserved(0) / (1024**3)
        print(f"  Memory after explainer: {allocated_after:.2f} GB allocated, {reserved_after:.2f} GB reserved")
    
    tracker.end_step()
    
    # Step 7: SHAP computation (aggregated across all samples)
    tracker.start_shap_computation()
    
    # Reset max memory tracking at start of SHAP computation to capture true peaks
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)
        print(f"  Reset max memory tracking for accurate peak measurement during SHAP computation")
    
    # Compute SHAP values for test samples
    print(f"\nComputing SHAP values for {len(test_texts)} test samples...")
    if use_cpu_offloading:
        print(f"  [CPU Offloading] Model will be moved to GPU only during forward passes")
        print(f"  [CPU Offloading] Background data is on CPU (saves GPU memory)")
    
    # Convert test texts to indexed format using selected tokenizer
    # DEBUG: Verify max_seq_length matches config
    print(f"\n[DEBUG] Tokenizing test samples with max_seq_length={SHAP_CONFIG['max_seq_length']}")
    idx_test_data, test_token_sequences = tokenize_texts_to_indices(
        test_texts,
        tokenizer,
        token_dict_reverse,
        max_seq_length=SHAP_CONFIG["max_seq_length"],
        tokenizer_type=tokenizer_type,
        tweet_tokenizer=tweet_tokenizer
    )
    print(f"[DEBUG] Test data shape after tokenization: {idx_test_data.shape} (expected: (n_samples, {SHAP_CONFIG['max_seq_length']}))")
    
    # Verify background and test samples have the same sequence length (required by SHAP)
    if hasattr(effective_background, 'data'):
        bg_seq_length = effective_background.data.shape[1]
    else:
        bg_seq_length = effective_background.shape[1]
    test_seq_length = idx_test_data.shape[1]
    
    if bg_seq_length != test_seq_length:
        print(f"\n  WARNING: Sequence length mismatch!")
        print(f"  Background sequence length: {bg_seq_length}")
        print(f"  Test sequence length: {test_seq_length}")
        print(f"  Config max_seq_length: {SHAP_CONFIG['max_seq_length']}")
        print(f"  This will cause SHAP to fail or produce incorrect results.")
        print(f"  Solution: Restart runtime to reload config, or ensure background and test use same max_seq_length")
        raise ValueError(
            f"Sequence length mismatch: background={bg_seq_length}, test={test_seq_length}, "
            f"config={SHAP_CONFIG['max_seq_length']}. Restart runtime to reload config."
        )
    else:
        print(f"[DEBUG]  Background and test sequence lengths match: {bg_seq_length}")
    
    # True labels are already extracted above when selecting test samples
    # (ensures correct matching between test_texts and true_labels)
    
    all_results = []
    all_aggregated = []
    
    # Process test samples one at a time to manage memory
    # SHAP KernelExplainer is memory-intensive, so process individually
    print(f"\nProcessing {len(idx_test_data)} test samples (one at a time for memory efficiency)...")
    
    for test_idx, test_sample in enumerate(idx_test_data):
        import time
        sample_start_time = time.time()
        sample_num = test_idx + 1
        print(f"\n  Sample {sample_num}/{len(idx_test_data)}: {test_texts[test_idx][:80]}...")
        
        # Aggressive memory clearing before each sample
        if torch.cuda.is_available():
            # Multiple rounds of cache clearing
            for _ in range(3):
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            torch.cuda.synchronize()
        # Multiple rounds of garbage collection
        for _ in range(3):
            gc.collect()
        
        # Small delay to allow memory to settle (helps prevent fragmentation)
        time.sleep(0.5)
        
        # Record memory before SHAP computation for this sample
        memory_before_sample = tracker._get_memory_stats()
        tracker.record_memory_snapshot()  # Record memory snapshot at sample start
        
        # Reshape for SHAP (needs 2D array)
        test_sample_2d = test_sample.reshape(1, -1)
        
        # Get model prediction
        # With CPU offloading, model.predict() will handle device movement automatically
        pred_probs = model_wrapper.predict(test_sample_2d)
        pred_class = np.argmax(pred_probs[0])
        confidence = float(pred_probs[0][pred_class])
        predicted_pattern = EXPERIMENT_CONFIG["class_names"][pred_class]
        
        print(f"    Predicted: {predicted_pattern} (confidence: {confidence:.3f})")
        
        # Record memory after prediction
        tracker.record_memory_snapshot()
        
        # Clear memory after prediction (model should already be back on CPU)
        if use_cpu_offloading and torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
        
        # Compute SHAP values
        try:
            print(f"    Computing SHAP values (this may take a while)...")
            
            # Check memory before SHAP computation
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(0) / (1024**3)
                reserved = torch.cuda.memory_reserved(0) / (1024**3)
                total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                free = total_memory - reserved
                print(f"    Memory before SHAP: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved, {free:.2f} GB free")
                
                # Warn if memory is low, but use fixed nsamples from config
                if free < 10.0:
                    print(f"      WARNING: Low free GPU memory ({free:.2f} GB free).")
                    print(f"      Consider reducing nsamples in config if OOM errors occur.")
            
            # Use fixed nsamples from config (no dynamic reduction)
            actual_nsamples = SHAP_CONFIG["nsamples"]
            
            # Aggressive memory clearing and defragmentation before SHAP computation
            if torch.cuda.is_available():
                # Multiple rounds of cache clearing
                for _ in range(3):
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                torch.cuda.synchronize()
                
                # Check memory after clearing
                allocated_after = torch.cuda.memory_allocated(0) / (1024**3)
                reserved_after = torch.cuda.memory_reserved(0) / (1024**3)
                free_after = total_memory - reserved_after
                print(f"    Memory after clearing: {allocated_after:.2f} GB allocated, {reserved_after:.2f} GB reserved, {free_after:.2f} GB free")
            
            # Force garbage collection multiple times
            for _ in range(3):
                gc.collect()
            
            # Use fixed nsamples from config
            print(f'    Using nsamples from config: {actual_nsamples}')
            
            l1_reg_value = SHAP_CONFIG["l1_reg"]
            
            shap_values_result = None
            shap_peak_memory = memory_before_sample.copy()
            
            tracker.record_memory_snapshot()
            
            def check_and_update_peak():
                memory_current = tracker._get_memory_stats(use_max_allocated=True)
                
                if torch.cuda.is_available():
                    max_reserved = torch.cuda.max_memory_reserved(0) / (1024**3)
                    memory_current["reserved_gb"] = max_reserved
                
                if memory_current["allocated_gb"] > shap_peak_memory["allocated_gb"]:
                    shap_peak_memory["allocated_gb"] = memory_current["allocated_gb"]
                if memory_current["reserved_gb"] > shap_peak_memory["reserved_gb"]:
                    shap_peak_memory["reserved_gb"] = memory_current["reserved_gb"]
                if memory_current["free_gb"] < shap_peak_memory.get("free_gb", float('inf')):
                    shap_peak_memory["free_gb"] = memory_current["free_gb"]
                
                tracker.record_memory_snapshot(use_max_allocated=True)
            
            try:
                # CRITICAL: Reset max memory tracking BEFORE SHAP call to capture true peak for this sample
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats(0)
                
                tracker.record_memory_snapshot(use_max_allocated=False) 
                shap_values_result = explainer.shap_values(
                    X=test_sample_2d,
                    nsamples=actual_nsamples,
                    l1_reg=l1_reg_value
                )
                
                # CRITICAL: Check peak memory IMMEDIATELY after SHAP computation
                check_and_update_peak()
            except RuntimeError as e:
                if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                    print(f"      ERROR: CUDA OOM occurred at sample {sample_num}")
                    print(f"      Recording OOM error and stopping execution...")
                    
                    peak_allocated_gb = 0.0
                    peak_reserved_gb = 0.0
                    if torch.cuda.is_available():
                        peak_allocated_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
                        peak_reserved_gb = torch.cuda.max_memory_reserved(0) / (1024**3)
                        print(f"      Peak memory at OOM (DURING allocation): {peak_allocated_gb:.2f} GB allocated, {peak_reserved_gb:.2f} GB reserved")
                    
                    tracker.record_oom_error(sample_num, str(e))                    
                    check_and_update_peak()
                    
                    tracker.record_memory_snapshot()
                    tracker.end_shap_computation(len(all_results))
                    tracker.save()
                    
                    raise RuntimeError(
                        f"CUDA OOM error at sample {sample_num}. "
                        f"Peak memory: {peak_allocated_gb:.2f} GB allocated (exceeded GPU limit). "
                        f"Memory state recorded in execution_metrics.json. "
                        f"Stopping execution. Error: {e}"
                    )
                else:
                    shap_values_result = None
                    raise e
            
            if shap_values_result is None:
                raise RuntimeError("SHAP computation failed - shap_values_result is None")
            
            memory_after_sample = tracker._get_memory_stats(use_max_allocated=False)
            sample_time = time.time() - sample_start_time
            
            tracker.record_shap_sample(sample_time, shap_peak_memory)
            tracker.record_memory_snapshot(use_max_allocated=False)
            
            # Expected feature count = padded sequence length (must match SHAP output length)
            n_features = test_sample_2d.shape[1]
            shap_vals = extract_class_shap_values(shap_values_result, pred_class, n_features)
            shap_vals = np.asarray(shap_vals).ravel()
            n_shap = shap_vals.size
            if n_shap != n_features:
                print(
                    f"    WARNING: SHAP vector length ({n_shap}) != n_features ({n_features}); "
                    f"using length {n_shap} for zero/non-zero stats."
                )
            non_zero_count = int(np.count_nonzero(shap_vals))
            zero_count = n_shap - non_zero_count
            pct_denom = n_shap if n_shap > 0 else 1
            print(f"    SHAP values computed: {non_zero_count} non-zero, {zero_count} zero ({zero_count/pct_denom*100:.1f}% zero)")
            if n_shap > 0 and zero_count / n_shap > 0.7:
                print(f"    WARNING: {zero_count/n_shap*100:.1f}% of SHAP values are zero!")
            
            if torch.cuda.is_available():
                for _ in range(3):
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                torch.cuda.synchronize()
            
            del shap_values_result
            gc.collect()
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            # Ensure model is back on CPU (safety check for CPU offloading)
            if use_cpu_offloading and torch.cuda.is_available():
                model_wrapper.model = model_wrapper.model.to("cpu")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # DEBUG: Verify correct extraction
            if test_idx == 0:
                print(f"    DEBUG: SHAP values shape after extraction: {shap_vals.shape}")
                print(f"    DEBUG: Test sample shape: {test_sample.shape}")
                print(f"    DEBUG: Expected n_features: {n_features}")
                assert shap_vals.shape[0] == n_features, f"SHAP values shape {shap_vals.shape} != n_features {n_features}"
                print(f"    DEBUG: First 10 SHAP values: {shap_vals[:10]}")
                print(f"    DEBUG: First 10 test sample indices: {test_sample[:10]}")
                print(f"    DEBUG: Non-zero SHAP values count: {np.count_nonzero(shap_vals)}")
            
            model_tokens = test_token_sequences[test_idx]  # Subword tokens from model tokenizer
            

            valid_positions = []
            valid_tokens = []
            valid_shap_vals = []
            
            def is_valid_token(token):
                """Filter out invalid tokens like single special characters (ĉ, etc.)"""
                if not token or not isinstance(token, str):
                    return False
                # Remove tokenizer prefixes for checking
                clean_token = token.replace("Ġ", "").replace("##", "").replace("▁", "").strip()
                # Skip empty tokens
                if not clean_token:
                    return False
                if len(clean_token) == 1 and not clean_token.isalnum():
                    return False
                # Skip tokens that are only special characters (no alphanumeric content)
                if not any(c.isalnum() for c in clean_token):
                    return False
                return True
            
            for pos, (token_idx, token) in enumerate(zip(test_sample, model_tokens)):
                if token_idx != 0 and pos < len(shap_vals):  # Skip padding and ensure within bounds
                    # Filter out invalid tokens (single special chars, empty, etc.)
                    if is_valid_token(token):
                        valid_positions.append(pos)
                        valid_tokens.append(token)
                        valid_shap_vals.append(shap_vals[pos])  # Positional alignment: shap_vals[pos]
            
            # Ensure valid_shap_vals is 1D array
            valid_shap_vals = np.array(valid_shap_vals).flatten()
            
            if test_idx == 0:
                print(f"    DEBUG: Aligned {len(valid_tokens)} tokens with {len(valid_shap_vals)} SHAP values")
                print(f"    DEBUG: Non-zero aligned SHAP values: {np.count_nonzero(valid_shap_vals)}")
                if len(valid_tokens) > 0:
                    print(f"    DEBUG: Sample tokens and SHAP values (first 10):")
                    for i in range(min(10, len(valid_tokens))):
                        print(f"      Token: {valid_tokens[i]}, SHAP: {valid_shap_vals[i]:.6f}")
                
                concrete_factory_indices = [i for i, tok in enumerate(valid_tokens) if "ConcreteFactory" in tok or "Concrete" in tok]
                if concrete_factory_indices:
                    print(f"    DEBUG: Found 'Concrete' tokens at indices: {concrete_factory_indices}")
                    for idx in concrete_factory_indices:
                        seq_pos = valid_positions[idx] if idx < len(valid_positions) else None
                        print(f"      Index {idx}: Token='{valid_tokens[idx]}', seq_position={seq_pos}, SHAP={valid_shap_vals[idx]:.6f}")
                        if seq_pos is not None and seq_pos < len(shap_vals):
                            print(f"        Verification: shap_vals[position {seq_pos}]={shap_vals[seq_pos]:.6f}")
                else:
                    print(f"    DEBUG: 'ConcreteFactory' not found in valid_tokens. Searching in model_tokens...")
                    concrete_in_model = [i for i, tok in enumerate(model_tokens) if "Concrete" in tok]
                    if concrete_in_model:
                        print(f"      Found at model_tokens positions: {concrete_in_model}")
                        for pos in concrete_in_model:
                            if pos < len(shap_vals):
                                print(f"        Position {pos}: token='{model_tokens[pos]}', shap_vals[{pos}]={shap_vals[pos]:.6f}")
            
            aggregation_method = SHAP_CONFIG.get("subword_aggregation", "sum")
            
            # DEBUG: Check ConcreteFactory before merging
            if test_idx == 0:
                concrete_before_merge = [(i, tok, val) for i, (tok, val) in enumerate(zip(valid_tokens, valid_shap_vals)) if "Concrete" in tok]
                if concrete_before_merge:
                    print(f"    DEBUG: Before merging - Concrete tokens:")
                    for i, tok, val in concrete_before_merge:
                        print(f"      Index {i}: '{tok}' = {val:.6f}")
            
            # Get tokenizer type from config to determine if merging is needed
            tokenizer_type = SHAP_CONFIG.get("tokenizer_type", "native")
            
            # IMPORTANT: Use effective_eval_variant (not variant) since test samples come from eval_variant
            if effective_eval_variant in ["anonymised", "anonymised_marked"]:
                merged_words, merged_shap_values, token_mapping = merge_subword_tokens_anonymized(
                    valid_tokens, 
                    valid_shap_vals,
                    aggregation_method=aggregation_method,
                    tokenizer_type=tokenizer_type
                )
            else:
                merged_words, merged_shap_values, token_mapping = merge_subword_tokens(
                    valid_tokens, 
                    valid_shap_vals,
                    aggregation_method=aggregation_method,
                    tokenizer_type=tokenizer_type
                )
            
            # DEBUG: Check ConcreteFactory after merging
            if test_idx == 0:
                concrete_after_merge = [(i, tok, val) for i, (tok, val) in enumerate(zip(merged_words, merged_shap_values)) if "Concrete" in tok]
                if concrete_after_merge:
                    print(f"    DEBUG: After merging - Concrete tokens:")
                    for i, tok, val in concrete_after_merge:
                        print(f"      Index {i}: '{tok}' = {val:.6f}")
                else:
                    print(f"    DEBUG: After merging - No 'Concrete' tokens found!")
                    print(f"      Merged words: {merged_words}")
            
            # IMPORTANT: Use effective_eval_variant (not variant) since tokens come from eval_variant test samples
            identifier_indices, syntax_indices = partition_tokens(merged_words, effective_eval_variant)
            
            if test_idx == 0:
                print(f"    DEBUG: Token classification (first {min(10, len(merged_words))} tokens):")
                for idx in range(min(10, len(merged_words))):
                    token_type = "ID" if idx in identifier_indices else "SYN"
                    shap_val = merged_shap_values[idx] if idx < len(merged_shap_values) else 0.0
                    print(f"      [{token_type}] {merged_words[idx]}: {shap_val:.4f}")
                print(f"    DEBUG: Total identifiers: {len(identifier_indices)}, Total syntax: {len(syntax_indices)}")
            
            # Aggregate SHAP values: position-wise Shapley values aggregated by token type
            # (identifier vs syntax) to yield heuristic token-type-level scores
            aggregated = aggregate_shap_values(merged_shap_values, identifier_indices, syntax_indices)
            
            # Add true label and prediction info to aggregated data for summary
            true_pattern = true_labels[test_idx] if test_idx < len(true_labels) and true_labels[test_idx] is not None else None
            aggregated["predicted_pattern"] = predicted_pattern
            aggregated["true_pattern"] = true_pattern
            aggregated["correct"] = predicted_pattern == true_pattern if true_pattern is not None else None
            aggregated["confidence"] = confidence
            
            # DEBUG: Verify ConcreteFactory value before saving
            if test_idx == 0:
                concrete_in_final = [(i, word, val) for i, (word, val) in enumerate(zip(merged_words, merged_shap_values)) if "ConcreteFactory" in word]
                if concrete_in_final:
                    print(f"    DEBUG: Before JSON save - ConcreteFactory:")
                    for i, word, val in concrete_in_final:
                        raw_val = val
                        converted_val = float(np.array(val).item()) if isinstance(val, (np.ndarray, np.generic)) else float(val)
                        print(f"      Index {i}: '{word}' = raw={raw_val}, converted={converted_val}, type={type(val)}")
            
            # Save detailed results
            result_data = {
                "sample_index": sample_num,
                "sample_metadata": {
                    "original_text": test_texts[test_idx],
                    "training_variant": variant,
                    "eval_variant": effective_eval_variant,
                    "is_cross_variant": (eval_variant is not None and eval_variant != variant),
                    "timestamp": datetime.datetime.now().isoformat()
                },
                "prediction": {
                    "predicted_pattern": predicted_pattern,
                    "confidence": confidence,
                    "all_class_probabilities": {
                        EXPERIMENT_CONFIG["class_names"][j]: float(pred_probs[0][j])
                        for j in range(len(EXPERIMENT_CONFIG["class_names"]))
                    }
                },
                "tokens": {
                    "model_tokens": valid_tokens,  # Subword tokens from model tokenizer (before merging)
                    "merged_words": [
                        {
                            "index": idx,
                            "token": word,
                            "type": "identifier" if idx in identifier_indices else "syntax",
                            "shap_value": float(np.array(shap_val).item()) if isinstance(shap_val, (np.ndarray, np.generic)) else float(shap_val)
                        }
                        for idx, (word, shap_val) in enumerate(zip(merged_words, merged_shap_values))
                    ],
                    # Token scores summary: [token, identifier/syntax, shap_value]
                    "token_scores": [
                        [
                            word,
                            "identifier" if idx in identifier_indices else "syntax",
                            float(np.array(shap_val).item()) if isinstance(shap_val, (np.ndarray, np.generic)) else float(shap_val)
                        ]
                        for idx, (word, shap_val) in enumerate(zip(merged_words, merged_shap_values))
                    ]
                },
                "token_partitioning": aggregated
            }
            
            if test_idx < len(true_labels):
                true_pattern = true_labels[test_idx] if true_labels[test_idx] is not None else None
                result_data["ground_truth"] = {
                    "true_pattern": true_pattern,
                    "correct": predicted_pattern == true_pattern if true_pattern is not None else None
                }
            else:
                result_data["ground_truth"] = {
                    "true_pattern": None,
                    "correct": None
                }
            
            sample_file = output_dir / f"explanation_data_{sample_num}.json"
            with open(sample_file, 'w', encoding='utf-8') as f:
                json.dump(result_data, f, indent=2, ensure_ascii=False)
            
            if test_idx == 0:
                concrete_in_saved = [item for item in result_data["tokens"]["merged_words"] if "ConcreteFactory" in item["token"]]
                if concrete_in_saved:
                    print(f"    DEBUG: After JSON save - ConcreteFactory in result_data:")
                    for item in concrete_in_saved:
                        print(f"      Index {item['index']}: '{item['token']}' = {item['shap_value']} (type: {type(item['shap_value'])})")
            
            all_results.append(result_data)
            all_aggregated.append(aggregated)
            
            print(f"     Saved: {sample_file.name}")
            print(f"      Vote: {aggregated['vote']} (ID: {aggregated['identifier_shap_sum']:.4f}, SYN: {aggregated['syntax_shap_sum']:.4f})")
            
            try:
                del shap_vals, pred_probs
            except NameError:
                # Variables don't exist (likely due to exception), skip deletion
                pass
            
            # Multiple rounds of aggressive memory clearing
            if torch.cuda.is_available():
                for _ in range(3):
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
                torch.cuda.synchronize()
            
            # Multiple rounds of garbage collection
            for _ in range(3):
                gc.collect()
            
            # Small delay to allow memory to settle
            import time
            time.sleep(0.5)
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                raise e
            else:
                print(f"     Error computing SHAP for sample {sample_num}: {e}")
                import traceback
                traceback.print_exc()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gc.collect()
                continue
        except Exception as e:
            print(f"     Error computing SHAP for sample {sample_num}: {e}")
            import traceback
            traceback.print_exc()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            continue
    
    tracker.end_shap_computation(len(all_results))
    
    if all_aggregated:
        identifier_votes = sum(1 for a in all_aggregated if a["vote"] == "identifier")
        syntax_votes = sum(1 for a in all_aggregated if a["vote"] == "syntax")
        tie_votes = sum(1 for a in all_aggregated if a["vote"] == "tie")
        
        summary_data = {
            "model": model_key,
            "training_variant": variant,
            "eval_variant": effective_eval_variant,
            "is_cross_variant": (eval_variant is not None and eval_variant != variant),
            "total_samples": len(all_aggregated),
            "syntax_vs_identifier_summary": {
                "identifier_votes": identifier_votes,
                "syntax_votes": syntax_votes,
                "tie_votes": tie_votes,
                "identifier_vote_percentage": (identifier_votes / len(all_aggregated)) * 100,
                "syntax_vote_percentage": (syntax_votes / len(all_aggregated)) * 100,
                "tie_vote_percentage": (tie_votes / len(all_aggregated)) * 100,
                "avg_identifier_shap_sum": np.mean([a["identifier_shap_sum"] for a in all_aggregated]),
                "avg_syntax_shap_sum": np.mean([a["syntax_shap_sum"] for a in all_aggregated]),
                "avg_identifier_count": np.mean([a["identifier_count"] for a in all_aggregated]),
                "avg_syntax_count": np.mean([a["syntax_count"] for a in all_aggregated])
            },
            "all_results": all_aggregated
        }
        
        output_dir.mkdir(parents=True, exist_ok=True)
        
        summary_file = output_dir / "aggregated_results.json"
        try:
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary_data, f, indent=2, ensure_ascii=False)
            
            print(f"\n Saved aggregated summary: {summary_file}")
        except (OSError, IOError) as e:
            print(f"\n Error saving aggregated summary to {summary_file}: {e}")
            print(f"  Output directory: {output_dir}")
            print(f"  Directory exists: {output_dir.exists()}")
            if output_dir.exists():
                print(f"  Directory is writable: {os.access(output_dir, os.W_OK)}")
            raise
        print(f"  Identifier votes: {identifier_votes} ({identifier_votes/len(all_aggregated)*100:.1f}%)")
        print(f"  Syntax votes: {syntax_votes} ({syntax_votes/len(all_aggregated)*100:.1f}%)")
        print(f"  Tie votes: {tie_votes} ({tie_votes/len(all_aggregated)*100:.1f}%)")
    
    print(f"\nCompleted SHAP computation for {model_key}")
    print(f"  Training variant: {variant.upper()} (model & background)")
    print(f"  Evaluation variant: {effective_eval_variant.upper()} (test samples)")
    n_bg = get_background_size(background_data, default_k=SHAP_CONFIG["k_means_k"])
    print(f"  Background samples: {n_bg}")
    print(f"  Test samples processed: {len(all_results)}")
    print(f"  Output directory: {output_dir}")
    
    # Save execution metrics
    metrics_file = tracker.save()
    
    # Print summary
    summary = tracker.get_summary()
    print(f"\n  Execution Summary:")
    print(f"    Total time: {summary['total_time_formatted']}")
    print(f"    Peak GPU allocated: {summary['peak_gpu_memory']['allocated_gb']} GB")
    print(f"    Peak GPU reserved: {summary['peak_gpu_memory']['reserved_gb']} GB")
    if summary.get('shap_computation'):
        sc = summary['shap_computation']
        print(f"    SHAP: {sc['total_samples']} samples in {sc['total_time_seconds']:.1f}s")
        print(f"    Average: {sc['avg_time_per_sample_seconds']:.2f}s per sample")
    
    return {
        "model": model_key,
        "training_variant": variant,
        "eval_variant": effective_eval_variant,
        "is_cross_variant": (eval_variant is not None and eval_variant != variant),
        "output_dir": str(output_dir),
        "num_samples_processed": len(all_results),
        "num_background_samples": n_bg,
        "metrics_file": str(metrics_file)
    }

def main(dataset_path=None, k_means_seed=None, random_seed=None, eval_variant=None):
    print("="*80)
    print("Comprehensive SHAP Experiments for Design Pattern Detection")
    print("="*80)
    
    label2id, id2label = load_label_mappings()
    if label2id and id2label:
        print(f"\n[INFO] Found label mappings: {len(label2id)} classes")
        print(f"[INFO] Classes: {list(label2id.keys())}")
        print(f"[INFO] Note: Each model will load mappings from its own directory if available")
    else:
        print(f"\n[WARNING] Label mappings not found in global location. Will check model directories individually.")
    
    configured_models = get_configured_models()
    
    if configured_models:
        print(f"\n[INFO] Found {sum(len(v) for v in configured_models.values())} configured models:")
        for model_key, variants in configured_models.items():
            print(f"  {model_key}: {variants}")
        
        model_variant_combinations = [
            (model_key, variant)
            for model_key, variants in configured_models.items()
            for variant in variants
        ]
    else:
        print(f"\n[INFO] No configured models found in MODEL_PATHS")
        model_variant_combinations = [
            (model_key, variant)
            for model_key in MODELS.keys()
            for variant in DATASET_VARIANTS.keys()
        ]
    
    output_base_dir = Path(EXPERIMENT_CONFIG["output_dir"])
    output_base_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    
    for model_key, variant in model_variant_combinations:
        try:
            result = run_shap_for_model_variant(
                model_key, variant, output_base_dir, 
                dataset_path=dataset_path,
                k_means_seed=k_means_seed,
                random_seed=random_seed,
                eval_variant=eval_variant
            )
            if result:
                results.append(result)
        except Exception as e:
            print(f"\nERROR in {model_key}-{variant}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    shap_config_serializable = {k: v for k, v in SHAP_CONFIG.items() if not callable(v)}
    experiment_config_serializable = {}
    for k, v in EXPERIMENT_CONFIG.items():
        if isinstance(v, (str, int, float, bool, list, dict, type(None))):
            experiment_config_serializable[k] = v
        elif isinstance(v, Path):
            experiment_config_serializable[k] = str(v)
        else:
            continue
    
    summary = {
        "total_experiments": len(results),
        "experiments": results,
        "config": {
            "shap_config": shap_config_serializable,
            "experiment_config": experiment_config_serializable
        }
    }
    
    with open(output_base_dir / "experiment_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    print("\n" + "="*80)
    print(f"Completed {len(results)} experiments")
    print(f"Results saved to: {output_base_dir}")
    print("="*80)

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run SHAP experiments for design pattern detection")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Path to dataset CSV file. If not provided, uses DATASET_PATH from config."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Specific model to run (e.g., 'graphcodebert'). If not provided, runs all models."
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Training variant for model and background (e.g., 'raw', 'clean'). If not provided, runs all variants."
    )
    parser.add_argument(
        "--eval-variant",
        type=str,
        default=None,
        help="Evaluation variant for test samples (e.g., 'anonymised'). If not provided, uses same as --variant (in-domain). Allows cross-variant evaluation (e.g., model trained on RAW, tested on ANON)."
    )
    parser.add_argument(
        "--k-means-seed",
        type=int,
        default=None,
        help="Random seed for k-means background selection (overrides config). Default: use config value."
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=None,
        help="Random seed for test sample selection (overrides config). Default: use config value."
    )
    
    args = parser.parse_args()
    
    if args.k_means_seed is not None and args.k_means_seed < 0:
        parser.error("--k-means-seed must be a non-negative integer")
    if args.random_seed is not None and args.random_seed < 0:
        parser.error("--random-seed must be a non-negative integer")
    
    if args.model or args.variant:
        if not args.model or not args.variant:
            print("ERROR: Both --model and --variant must be specified together")
            parser.print_help()
            sys.exit(1)
        
        if args.model not in MODELS:
            print(f"ERROR: Unknown model '{args.model}'. Available models: {list(MODELS.keys())}")
            sys.exit(1)
        
        if args.variant not in DATASET_VARIANTS:
            print(f"ERROR: Unknown variant '{args.variant}'. Available variants: {list(DATASET_VARIANTS.keys())}")
            sys.exit(1)
        
        if args.eval_variant is not None:
            if args.eval_variant not in DATASET_VARIANTS:
                print(f"ERROR: Unknown eval_variant '{args.eval_variant}'. Available variants: {list(DATASET_VARIANTS.keys())}")
                sys.exit(1)
        
        # Use configured output directory (consistent with main())
        output_base_dir = Path(EXPERIMENT_CONFIG["output_dir"])
        output_base_dir.mkdir(parents=True, exist_ok=True)
        
        run_shap_for_model_variant(
            model_key=args.model,
            variant=args.variant,
            output_base_dir=output_base_dir,
            dataset_path=args.dataset,
            k_means_seed=args.k_means_seed,
            random_seed=args.random_seed,
            eval_variant=args.eval_variant
        )
    else:
        # Run all combinations (original behavior)
        main(dataset_path=args.dataset, k_means_seed=args.k_means_seed, random_seed=args.random_seed, eval_variant=args.eval_variant)

