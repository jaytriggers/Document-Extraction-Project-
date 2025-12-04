# invoice_ie/config.py

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, List, Dict

from invoice_ie.logging_config import configure_logging

logger = configure_logging()

# ----------------------------------------------------
# PROJECT ROOT (absolute path to invoice_ie directory)
# ----------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent


# ----------------------------------------------------
# MODEL CONFIG
# ----------------------------------------------------
@dataclass
class ModelConfig:
    trained_dir: Optional[str] = None
    hub_model_id: Optional[str] = None
    base_model: str = "microsoft/layoutlmv3-base"

    def resolve_paths(self, project_root: Path):
        if self.trained_dir and not os.path.isabs(self.trained_dir):
            self.trained_dir = str(project_root / self.trained_dir)


# ----------------------------------------------------
# PATH CONFIG
# ----------------------------------------------------
@dataclass
class PathConfig:
    root_dir: str = "data"
    train_images: str = "train_images"
    inference_images: str = "inference_images"
    from_label_studio: str = "from_label_studio.json"
    to_label_studio: str = "to_label_studio.json"
    dataset_dir: str = "dataset"
    processed_dataset_dir: str = "processed_dataset"
    paddle_ocr_json: str = "paddleocr_results.json"

    def _resolve(self, base: Path, relative_path: str):
        """Absolute paths pass through unchanged."""
        p = Path(relative_path)
        return p if p.is_absolute() else (base / p)

    def resolve_paths(self, project_root: Path):
        root = project_root / self.root_dir

        self.train_images = str(self._resolve(root, self.train_images))
        self.inference_images = str(self._resolve(root, self.inference_images))
        self.from_label_studio = str(self._resolve(root, self.from_label_studio))
        self.to_label_studio = str(self._resolve(root, self.to_label_studio))
        self.dataset_dir = str(self._resolve(root, self.dataset_dir))
        self.processed_dataset_dir = str(self._resolve(root, self.processed_dataset_dir))
        self.paddle_ocr_json = str(self._resolve(root, self.paddle_ocr_json))

# ----------------------------------------------------
# TRAINING CONFIG
# ----------------------------------------------------
@dataclass
class TrainingConfig:
    output_dir: str = "layoutlmv3-finetuned-cord_1000"
    max_steps: int = 2500
    train_batch_size: int = 5
    eval_batch_size: int = 5
    learning_rate: float = 1e-5
    eval_strategy: str = "steps"
    eval_steps: int = 250
    load_best_model: bool = True
    metric_for_best_model: str = "accuracy"
    push_to_hub: bool = True
    hub_model_id: Optional[str] = "layoutlmv3-finetuned-cord_1000"
    report_to: List[str] = field(default_factory=lambda: ["wandb", "tensorboard"])


# ----------------------------------------------------
# INFERENCE CONFIG
# ----------------------------------------------------
@dataclass
class InferenceConfig:
    output_dir: str = "layoutlmv3-finetuned-cord"
    do_train: bool = False
    do_predict: bool = True
    per_device_eval_batch_size: int = 5
    dataloader_drop_last: bool = False
    report_to: str = "none"
    logging_strategy: str = "no"


# ----------------------------------------------------
# DICTIONARY CONFIG (labels)
# ----------------------------------------------------
@dataclass
class DictConfig:
    root_dir: str = "data"
    
    label_list_path: Optional[str] = None
    label2id_path: Optional[str] = None
    id2label_path: Optional[str] = None

    label_list: Optional[List[str]] = None
    label2id: Optional[Dict[str, int]] = None
    id2label: Optional[Dict[int, str]] = None

    def _resolve(self, base: Path, relative_path: Optional[str]) -> Optional[Path]:
        """Return absolute path if given relative, or None if path is None."""
        if relative_path is None:
            return None
        p = Path(relative_path)
        return p if p.is_absolute() else (base / p)

    def resolve_paths(self, project_root: Path):
        """Resolve all JSON paths relative to the root_dir under project_root."""
        root = project_root / self.root_dir

        self.label_list_path = str(self._resolve(root, self.label_list_path))
        self.label2id_path = str(self._resolve(root, self.label2id_path))
        self.id2label_path = str(self._resolve(root, self.id2label_path))

    def load(self):
        """Load label dictionaries if files exist."""
        for attr_name, path in [
            ("label_list", self.label_list_path),
            ("label2id", self.label2id_path),
            ("id2label", self.id2label_path),
        ]:
            if path and os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    setattr(self, attr_name, json.load(f))
            else:
                logger.warning("%s does not exist: %s", attr_name, path)


# ----------------------------------------------------
# PROJECT CONFIG
# ----------------------------------------------------
@dataclass
class ProjectConfig:
    model: ModelConfig
    paths: PathConfig
    training: TrainingConfig
    inference: InferenceConfig
    dicts: DictConfig = field(default_factory=DictConfig)
    random_seed: int = 42

    @classmethod
    def from_dict(cls, cfg_dict: dict):
        """Create ProjectConfig from YAML dict and resolve all paths."""
        proj = cls(
            model=ModelConfig(**cfg_dict.get("model", {})),
            paths=PathConfig(**cfg_dict.get("paths", {})),
            training=TrainingConfig(**cfg_dict.get("training", {})),
            inference=InferenceConfig(**cfg_dict.get("inference", {})),
            dicts=DictConfig(**cfg_dict.get("dicts", {})),
            random_seed=cfg_dict.get("random_seed", 42),
        )

        # Resolve absolute paths
        proj.model.resolve_paths(PROJECT_ROOT)
        proj.paths.resolve_paths(PROJECT_ROOT)
        proj.dicts.resolve_paths(PROJECT_ROOT)

        # Load dictionary files if available
        proj.dicts.load()

        return proj

