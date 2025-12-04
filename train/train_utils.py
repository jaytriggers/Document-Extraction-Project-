import os 
import random
from invoice_ie.logging_config import configure_logging
from datasets import Features, Value, Sequence, Array2D, Array3D
from transformers import AutoProcessor

logger = configure_logging()

class HFProcessorPipeline:
    def __init__(self, config):
        self.config = config

        trained_dir = config.model.trained_dir
        base_model = config.model.base_model

        # Check if trained_dir exists AND contains an HF model
        if trained_dir and self._is_valid_hf_model_dir(trained_dir):
            model_name = trained_dir
            logger.info(f"Loading processor from trained model directory: {trained_dir}")
        else:
            model_name = base_model
            logger.info(
                f"Trained model directory not found or invalid. "
                f"Falling back to base model: {base_model}"
            )

        try:
            self.processor = AutoProcessor.from_pretrained(
                model_name,
                apply_ocr=False
            )
        except Exception:
            logger.exception(f"Failed to load processor from: {model_name}")
            raise

        logger.debug("Processor successfully initialized.")

    @staticmethod
    def _is_valid_hf_model_dir(path):
        """
        Checks if a directory is a valid HuggingFace model folder.
        """
        required_files = [
            "config.json",
            "preprocessor_config.json",     # for AutoProcessor
            # You may add tokenizer.json or others as needed
        ]

        if not os.path.isdir(path):
            return False

        files = os.listdir(path)
        for req in required_files:
            if req not in files:
                return False

        return True

    @staticmethod
    def percent_bbox_to_layoutlm(bbox, orig_w, orig_h):
        return [
            int((bbox[0] / 100 * orig_w) / orig_w * 1000),
            int((bbox[1] / 100 * orig_h) / orig_h * 1000),
            int(((bbox[0] + bbox[2]) / 100 * orig_w) / orig_w * 1000),
            int(((bbox[1] + bbox[3]) / 100 * orig_h) / orig_h * 1000),
        ]

    def convert_lsbbox(self, dataset_split):
        logger.info(f"Converting {len(dataset_split)} examples to LayoutLM bbox format.")

        def _convert(example):
            img = example["image"]
            orig_w, orig_h = img.size

            example["bboxes"] = [
                self.percent_bbox_to_layoutlm(b, orig_w, orig_h)
                for b in example["bboxes"]
            ]
            return example

        return dataset_split.map(_convert)
    def _apply_processor(self, examples):
        logger.debug(f"Applying processor on batch of size {len(examples['words'])}")

        try:
            return self.processor(
                examples["image"],
                examples["words"],
                boxes=examples["bboxes"],
                word_labels=examples["ner_tags"],
                truncation=True,
                padding="max_length"
            )
        except Exception as e:
            logger.exception("Failed during processor encoding.")
            raise

    def run(self, dataset):
        logger.info("Starting processor pipeline on HF dataset.")

        # Step 1: bbox conversion
        dataset["train"] = self.convert_lsbbox(dataset["train"])
        dataset["validation"] = self.convert_lsbbox(dataset["validation"])
        dataset["test"] = self.convert_lsbbox(dataset["test"])

        logger.info("BBox conversion completed.")

        # Step 2: processor mapping
        logger.info("Applying processor to train/val/test splits.")
        train_dataset = dataset["train"].map(
            self._apply_processor, batched=True, remove_columns=dataset["train"].column_names
        )
        val_dataset = dataset["validation"].map(
            self._apply_processor, batched=True, remove_columns=dataset["validation"].column_names
        )
        test_dataset = dataset["test"].map(
            self._apply_processor, batched=True, remove_columns=dataset["test"].column_names
        )

        logger.info("Processor mapping completed.")

        # Step 3: feature casting
        logger.debug("Casting dataset to final HF features schema.")

        features = Features({
            "pixel_values": Array3D(dtype="float32", shape=(3, 224, 224)),
            "input_ids": Sequence(Value("int64")),
            "attention_mask": Sequence(Value("int64")),
            "bbox": Array2D(dtype="int64", shape=(512, 4)),
            "labels": Sequence(Value("int64")),
        })

        train_dataset = train_dataset.cast(features)
        val_dataset = val_dataset.cast(features)
        test_dataset = test_dataset.cast(features)

        logger.info("Processor pipeline completed successfully.")

        return train_dataset, val_dataset, test_dataset, self.processor
