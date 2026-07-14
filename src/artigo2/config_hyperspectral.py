from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pathlib import Path

from config import DATA_DIR, PROCESSED_DATA_DIR


RAW_HYPERSPECTRAL_DIR = DATA_DIR / "raw" / "hyperspectral"

# Per-dataset configuration: .mat file names, variable keys, SLIC parameters,
# and human-readable class names (1-indexed, matching the GT files).
HYPERSPECTRAL_DATASETS: dict[str, dict] = {
    "indian_pines": {
        "image_file": "Indian_pines_corrected.mat",
        "label_file": "Indian_pines_gt.mat",
        "image_keys": ["indian_pines_corrected", "indian_pines"],
        "label_keys": ["indian_pines_gt"],
        "n_classes": 16,
        "n_segments": 200,
        "compactness": 30,
        "sigma": 1,
        "domain": "hyperspectral",
        "description": "AVIRIS sensor, 145x145 pixels, 200 bands, 16 land-cover classes.",
        "class_names": {
            1: "Alfalfa", 2: "Corn-notill", 3: "Corn-mintill", 4: "Corn",
            5: "Grass-pasture", 6: "Grass-trees", 7: "Grass-pasture-mowed",
            8: "Hay-windrowed", 9: "Oats", 10: "Soybean-notill",
            11: "Soybean-mintill", 12: "Soybean-clean", 13: "Wheat",
            14: "Woods", 15: "Buildings-Grass-Trees-Drives",
            16: "Stone-Steel-Towers",
        },
    },
    "salinas": {
        "image_file": "Salinas_corrected.mat",
        "label_file": "Salinas_gt.mat",
        "image_keys": ["salinas_corrected", "salinas"],
        "label_keys": ["salinas_gt"],
        "n_classes": 16,
        "n_segments": 1000,
        "compactness": 30,
        "sigma": 1,
        "domain": "hyperspectral",
        "description": "AVIRIS sensor, 512x217 pixels, 204 bands, 16 vegetation classes.",
        "class_names": {
            1: "Brocoli_green_weeds_1", 2: "Brocoli_green_weeds_2",
            3: "Fallow", 4: "Fallow_rough_plow", 5: "Fallow_smooth",
            6: "Stubble", 7: "Celery", 8: "Grapes_untrained",
            9: "Soil_vinyard_develop", 10: "Corn_senesced_green_weeds",
            11: "Lettuce_romaine_4wk", 12: "Lettuce_romaine_5wk",
            13: "Lettuce_romaine_6wk", 14: "Lettuce_romaine_7wk",
            15: "Vinyard_untrained", 16: "Vinyard_vertical_trellis",
        },
    },
    "pavia_university": {
        "image_file": "PaviaU.mat",
        "label_file": "PaviaU_gt.mat",
        "image_keys": ["paviaU", "pavia_u", "PaviaU"],
        "label_keys": ["pavia_u_gt", "paviaU_gt", "PaviaU_gt"],
        "n_classes": 9,
        "n_segments": 1500,
        "compactness": 30,
        "sigma": 1,
        "domain": "hyperspectral",
        "description": "ROSIS sensor, 610x340 pixels, 103 bands, 9 urban classes.",
        "class_names": {
            1: "Asphalt", 2: "Meadows", 3: "Gravel", 4: "Trees",
            5: "Painted_metal_sheets", 6: "Bare_Soil", 7: "Bitumen",
            8: "Self_Blocking_Bricks", 9: "Shadows",
        },
    },
    "pavia_center": {
        "image_file": "Pavia.mat",
        "label_file": "Pavia_gt.mat",
        "image_keys": ["pavia", "Pavia"],
        "label_keys": ["pavia_gt", "Pavia_gt"],
        "n_classes": 9,
        "n_segments": 3000,
        "compactness": 30,
        "sigma": 1,
        "domain": "hyperspectral",
        "description": "ROSIS sensor, 1096x1096 pixels, 102 bands, 9 urban classes.",
        "class_names": {
            1: "Water", 2: "Trees", 3: "Asphalt", 4: "Self_Blocking_Bricks",
            5: "Bitumen", 6: "Tiles", 7: "Shadows", 8: "Meadows", 9: "Bare_Soil",
        },
    },
    "ksc": {
        "image_file": "KSC.mat",
        "label_file": "KSC_gt.mat",
        "image_keys": ["KSC", "ksc"],
        "label_keys": ["KSC_gt", "ksc_gt"],
        "n_classes": 13,
        "n_segments": 300,
        "compactness": 30,
        "sigma": 1,
        "domain": "hyperspectral",
        "description": "AVIRIS sensor, Kennedy Space Center, 512x614 pixels, 176 bands, 13 land-cover classes.",
        "class_names": {
            1: "Scrub", 2: "Willow_swamp", 3: "Cabbage_palm_hammock",
            4: "Cabbage_palm_hammock_oak", 5: "Slash_pine", 6: "Oak_broadleaf_hammock",
            7: "Hardwood_swamp", 8: "Graminoid_marsh", 9: "Spartina_marsh",
            10: "Cattail_marsh", 11: "Salt_marsh", 12: "Mud_flats", 13: "Water",
        },
    },
}

HYPERSPECTRAL_DATASET_NAMES = list(HYPERSPECTRAL_DATASETS.keys())


def binary_dataset_name(base: str, class_id: int) -> str:
    """Return the processed-directory name for one-vs-rest binary problem."""
    return f"{base}_c{class_id:02d}"


def all_binary_dataset_names(base: str) -> list[str]:
    """Return all binary dataset names for a hyperspectral base dataset."""
    n_classes = HYPERSPECTRAL_DATASETS[base]["n_classes"]
    return [binary_dataset_name(base, c) for c in range(1, n_classes + 1)]


def binary_processed_dir(base: str, class_id: int, processed_root: Path = PROCESSED_DATA_DIR) -> Path:
    return processed_root / binary_dataset_name(base, class_id)
