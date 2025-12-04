# invoice_ie/datasetbuilder/training_dataset_builder.py
import os
import json
import random
from typing import List, Tuple, Dict, Optional
from PIL import Image

from datasets import Dataset, DatasetDict, Features, Sequence, Value
from datasets import Array2D
from datasets.features import Image as HfImage

from invoice_ie.config import ProjectConfig
from invoice_ie.logging_config import configure_logging

logger = configure_logging()


class TrainingDatasetBuilder:
    """
    Build Hugging Face DatasetDict from Label Studio manual annotations.
    Integrates with ProjectConfig for paths and config-driven behavior.
    """

    def __init__(self, config: ProjectConfig):
        self.config = config
        self.images_dir = config.paths.train_images
        self.label_studio_json = config.paths.from_label_studio

    # -----------------------------
    # Step 1: Label mappings
    # -----------------------------
    def create_id2label_dict(self, json_file_path: Optional[str] = None) -> Tuple[Dict, Dict, int]:
        """Creates label2id and id2label mapping using BIO format."""
        if json_file_path is None:
            json_file_path = self.label_studio_json

        with open(json_file_path, 'r', encoding='utf-8') as f:
            label_studio_data = json.load(f)

        all_labels = set()
        for task in label_studio_data:
            for annotation in task.get('annotations', []):
                for item in annotation.get('result', []):
                    if 'value' in item and isinstance(item['value'], dict):
                        labels = item['value'].get('labels', [])
                        if labels:
                            all_labels.add(labels[0])

        label_to_id = {"O": 0}
        id_to_label = {0: "O"}
        current_id = 1

        for label in sorted(all_labels):
            if label.lower() == "others":
                logger.info("Label 'others' mapped to 'O'. Skipping BIO labels.")
                continue
            # B- and I- tags
            label_to_id[f"B-{label}"] = current_id
            id_to_label[current_id] = f"B-{label}"
            current_id += 1
            label_to_id[f"I-{label}"] = current_id
            id_to_label[current_id] = f"I-{label}"
            current_id += 1

        logger.info("Created label mappings: %s", label_to_id)
        return label_to_id, id_to_label, len(id_to_label)

    # -----------------------------
    # Step 2: Load images
    # -----------------------------
    @staticmethod
    def load_image_from_folder(image_name: str, images_dir: str) -> Image.Image:
        """Load image from folder as PIL Image."""
        image_path = os.path.join(images_dir, os.path.basename(image_name))
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        return Image.open(image_path).convert("RGB")

    # -----------------------------
    # Step 3: Process annotations
    # -----------------------------
    @staticmethod
    def group_annotations_by_id(task: dict) -> Dict[str, dict]:
        """Group manual annotations by annotation ID."""
        groups = {}
        for annotation in task.get("annotations", []):
            for item in annotation.get("result", []):
                ann_id = item.get("id")
                if ann_id not in groups:
                    groups[ann_id] = {}
                from_name = item.get("from_name")
                groups[ann_id][from_name] = item
        return groups

    @staticmethod
    def has_complete_annotation(ann_data: dict) -> bool:
        """Check if annotation has transcription and label."""
        return 'transcription' in ann_data and 'label' in ann_data

    @staticmethod
    def distribute_bbox_to_words(bbox: List[float], num_words: int) -> List[List[float]]:
        """Distribute a bounding box evenly across words."""
        x, y, width, height = bbox
        if num_words == 1:
            return [bbox]
        word_width = width / num_words
        word_bboxes = []
        for i in range(num_words):
            word_bboxes.append([x + i * word_width, y, word_width, height])
        return word_bboxes

    @staticmethod
    def extract_from_annotation(ann_data: dict, label_to_id: dict) -> Tuple[List[str], List[List[float]], List[int]]:
        """Extract words, bounding boxes, and NER tags from annotation."""
        transcription_item = ann_data['transcription']
        text = transcription_item['value']['text'][0]
        label_item = ann_data['label']
        field_label = label_item['value']['labels'][0]
        bbox_item = ann_data['label']
        bbox = [bbox_item['value']['x'], bbox_item['value']['y'], bbox_item['value']['width'], bbox_item['value']['height']]
        words = text.split()
        if not words:
            return [], [], []

        # Special case: 'others' label
        if field_label.lower() == "others":
            ner_tags = [label_to_id["O"]] * len(words)
            word_bboxes = TrainingDatasetBuilder.distribute_bbox_to_words(bbox, len(words))
            return words, word_bboxes, ner_tags

        # Normal labels (BIO)
        word_bboxes = TrainingDatasetBuilder.distribute_bbox_to_words(bbox, len(words))
        b_tag_id = label_to_id[f"B-{field_label}"]
        i_tag_id = label_to_id[f"I-{field_label}"]
        ner_tags = [b_tag_id] + [i_tag_id] * (len(words) - 1)
        return words, word_bboxes, ner_tags

    def process_groups(self, groups: dict, label_to_id: dict) -> Tuple[List[str], List[List[float]], List[int]]:
        """Process grouped annotations and extract words, bboxes, ner_tags."""
        all_words, all_bboxes, all_ner_tags = [], [], []
        for ann_id, ann_data in groups.items():
            if self.has_complete_annotation(ann_data):
                words, bboxes, ner_tags = self.extract_from_annotation(ann_data, label_to_id)
                if words:
                    all_words.extend(words)
                    all_bboxes.extend(bboxes)
                    all_ner_tags.extend(ner_tags)
        return all_words, all_bboxes, all_ner_tags

    def extract_annotations(self, label_to_id: dict, json_file_path: Optional[str] = None) -> List[dict]:

        """Extract annotations from Label Studio JSON."""
        if json_file_path is None:
            json_file_path = self.label_studio_json

        with open(json_file_path, 'r', encoding='utf-8') as f:
            label_studio_data = json.load(f)

        logger.info("Loaded %d tasks from Label Studio", len(label_studio_data))
        all_data = []
        for task in label_studio_data:
            task_id = task['id']
            groups = self.group_annotations_by_id(task)
            if not groups:
                logger.warning("No manual annotations found for task %s", task_id)
                continue
            
            all_words, all_bboxes, all_ner_tags = self.process_groups(groups,label_to_id)
            if all_words:
                int_bboxes = [[int(coord) for coord in bbox] for bbox in all_bboxes]
                sample = {
                    "id": str(task_id),
                    "words": all_words,
                    "bboxes": int_bboxes,
                    "ner_tags": all_ner_tags,
                    "image": self.load_image_from_folder(task['data']['image'], self.images_dir),
                }
                all_data.append(sample)
                logger.info("Task %s processed: %d words", task_id, len(all_words))
            else:
                logger.warning("No valid manual data extracted from task %s", task_id)

        logger.info("Processed %d tasks with manual annotations", len(all_data))
        return all_data

    # -----------------------------
    # Step 4: Hugging Face Dataset
    # -----------------------------
    @staticmethod
    def create_hf_dataset_from_data(data: List[dict], test_size: float = 0.1, val_size: float = 0.1, random_seed: int = 42) -> DatasetDict:
        """Create HF DatasetDict from processed data."""
        if not data:
            raise ValueError("No manual data provided")

        random.seed(random_seed)
        random.shuffle(data)

        n = len(data)
        train_end = int((1 - test_size - val_size) * n)
        val_end = int((1 - test_size) * n)

        train_data = data[:train_end]
        val_data = data[train_end:val_end]
        test_data = data[val_end:]

        logger.info("Split sizes — Train: %d, Val: %d, Test: %d", len(train_data), len(val_data), len(test_data))

        features = Features({
            "id": Value("string"),
            "words": Sequence(Value("string")),
            "bboxes": Array2D(dtype="int64", shape=(None, 4)),
            "ner_tags": Sequence(Value("int64")),
            "image": HfImage(),
        })

        dataset = DatasetDict({
            "train": Dataset.from_list(train_data, features=features),
            "validation": Dataset.from_list(val_data, features=features),
            "test": Dataset.from_list(test_data, features=features),
        })
        return dataset

    # -----------------------------
    # Step 5: Complete pipeline
    # -----------------------------
    def build(self) -> Tuple[DatasetDict, Dict, Dict, List[str]]:
        """Full pipeline: Label mapping → extract annotations → HF Dataset"""
        logger.info("Starting training dataset pipeline...")

        label_to_id, id_to_label, _ = self.create_id2label_dict()
        data = self.extract_annotations(label_to_id)
        dataset = self.create_hf_dataset_from_data(data)
        label_list = list(label_to_id.keys())

        logger.info("Training dataset pipeline complete: %d samples", len(data))
        return dataset, label_to_id, id_to_label, label_list

