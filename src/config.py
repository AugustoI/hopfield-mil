from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"
ANALYSIS_OUTPUTS_DIR = PROJECT_ROOT / "analysis_outputs"
FIGURES_DIR = ANALYSIS_OUTPUTS_DIR / "figures"
TABLES_DIR = ANALYSIS_OUTPUTS_DIR / "tables"

DATASETS = ["tiger", "fox", "elephant", "musk1", "musk2"]
METHODS = ["hopfield_pooling", "attention_mil", "mean_pooling"]
MAIN_METHODS = ["hopfield_pooling", "attention_mil"]

DATASET_INFO = {
    "tiger": {
        "domain": "image",
        "description": "Each bag is an image; each instance is an image segment.",
    },
    "fox": {
        "domain": "image",
        "description": "Each bag is an image; each instance is an image segment.",
    },
    "elephant": {
        "domain": "image",
        "description": "Each bag is an image; each instance is an image segment.",
    },
    "musk1": {
        "domain": "molecule",
        "description": "Each bag is a molecule; each instance is a molecular conformation.",
    },
    "musk2": {
        "domain": "molecule",
        "description": "Each bag is a molecule; each instance is a molecular conformation.",
    },
}

DEFAULT_SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 4
DEFAULT_NUM_WORKERS = 0
DEFAULT_EPOCHS = 50
DEFAULT_PATIENCE = 15
DEFAULT_THRESHOLD = 0.5

DEFAULT_HPARAMS = {
    "hidden_dim": 64,
    "dropout": 0.0,
    "learning_rate": 1e-3,
    "weight_decay": 0.0,
    "attention_dim": 64,
    "gated_attention": False,
    "num_heads": 1,
    "num_queries": 1,
    "update_steps": 1,
    "scaling": 1.0,
    "normalize_patterns": True,
}

PRESETS = {
    "quick": {
        "datasets": ["tiger"],
        "methods": ["hopfield_pooling", "attention_mil"],
        "epochs": 5,
        "hidden_dims": [64],
        "dropouts": [0.0],
        "learning_rates": [1e-3],
        "seeds": [42],
        "hopfield_num_heads": [1],
        "hopfield_update_steps": [1],
        "hopfield_scalings": [1.0],
        "attention_dims": [64],
        "gated_attention": [False],
    },
    "main": {
        "datasets": DATASETS,
        "methods": MAIN_METHODS,
        "epochs": 80,
        "hidden_dims": [64, 128],
        "dropouts": [0.0, 0.25],
        "learning_rates": [1e-3, 3e-4],
        "seeds": [42, 7, 13],
        "hopfield_num_heads": [1, 4],
        "hopfield_update_steps": [1],
        "hopfield_scalings": [1.0],
        "attention_dims": [64],
        "gated_attention": [False, True],
    },
    "hyperspectral": {
        "datasets": [],
        "methods": MAIN_METHODS,
        "epochs": 80,
        "hidden_dims": [64, 128],
        "dropouts": [0.0, 0.25],
        "learning_rates": [1e-3],
        "seeds": [42, 7, 13],
        "hopfield_num_heads": [1],
        "hopfield_update_steps": [1],
        "hopfield_scalings": [1.0],
        "attention_dims": [64],
        "gated_attention": [False],
    },
    "hopfield_ablation": {
        "datasets": DATASETS,
        "methods": ["hopfield_pooling"],
        "epochs": 80,
        "hidden_dims": [64],
        "dropouts": [0.0],
        "learning_rates": [1e-3],
        "seeds": [42, 7, 13],
        "hopfield_num_heads": [1, 4],
        "hopfield_update_steps": [1, 3],
        "hopfield_scalings": [0.5, 1.0, 2.0],
        "attention_dims": [64],
        "gated_attention": [False],
    },
}
