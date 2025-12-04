import os
import json
import pickle
from evaluate import load
from invoice_ie.logging_config import configure_logging
import numpy as np
from datasets import load_dataset
from transformers import LayoutLMv3ForTokenClassification, TrainingArguments, Trainer, default_data_collator
from invoice_ie.datasetbuilder.train_dataset_builder import TrainingDatasetBuilder
from invoice_ie.config import ProjectConfig
from invoice_ie.train.train_utils import HFProcessorPipeline

logger = configure_logging()

class TrainingPipeline:
    """
    Class-based training pipeline for LayoutLMv3 token classification.
    Encapsulates:
        - Dataset extraction from Label Studio
        - Processor setup
        - Model initialization
        - Training & evaluation
    """

    def __init__(self, config: ProjectConfig):
        self.config = config
        self.dataset = None
        self.train_dataset = None
        self.eval_dataset = None
        self.test_dataset = None
        self.processor_pipeline = None
        self.processor = None
        self.model = None
        self.label2id = None
        self.id2label = None
        self.label_list = None
        self.trainer = None
        self.metrics = None

    # -----------------------------
    # Step 1: Prepare Dataset
    # -----------------------------
    def prepare_dataset(self):
        builder = TrainingDatasetBuilder(config=self.config)
        self.dataset, self.label2id, self.id2label, self.label_list = builder.build()

        # Save raw test dataset and label mappings
        os.makedirs(self.config.paths.dataset_dir, exist_ok=True)
        with open(os.path.join(self.config.paths.dataset_dir, "test_dataset.pkl"), "wb") as f:
            pickle.dump(self.dataset["test"], f)
        with open(self.config.dicts.label2id_path, "w") as f:
            json.dump(self.label2id, f, indent=4)
        with open(self.config.dicts.id2label_path, "w") as f:
            json.dump(self.id2label, f, indent=4)
        with open(self.config.dicts.label_list_path, "w") as f:
            json.dump(self.label_list, f, indent=4)

        logger.info("✅ Dataset and label mappings saved successfully.")

    # -----------------------------
    # Step 2: Build HF processor pipeline
    # -----------------------------
    def build_processor_pipeline(self):
        """
        Initialize the HFProcessorPipeline and store processor reference.
        """
        self.processor_pipeline = HFProcessorPipeline(self.config)
        self.processor = self.processor_pipeline.processor
        logger.info("✅ HF processor pipeline initialized.")

    # -----------------------------
    # Step 3: Prepare HF datasets
    # -----------------------------
    def apply_processor(self):
        """
        Convert HF datasets using the HFProcessorPipeline.
        """
        self.train_dataset, self.eval_dataset, self.test_dataset, self.processor = self.processor_pipeline.run(self.dataset)

        # Save processed datasets
        os.makedirs(self.config.paths.processed_dataset_dir, exist_ok=True)
        with open(os.path.join(self.config.paths.processed_dataset_dir, "train_dataset.pkl"), "wb") as f:
            pickle.dump(self.train_dataset, f)
        with open(os.path.join(self.config.paths.processed_dataset_dir, "eval_dataset.pkl"), "wb") as f:
            pickle.dump(self.eval_dataset, f)
        with open(os.path.join(self.config.paths.processed_dataset_dir, "test_dataset.pkl"), "wb") as f:
            pickle.dump(self.test_dataset, f)

        logger.info("✅ Processed HF datasets saved successfully.")

    # -----------------------------
    # Step 4: Initialize model
    # -----------------------------
    def init_model(self):
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(
            self.config.model.base_model,
            id2label=self.id2label,
            label2id=self.label2id
        )
        logger.info(f"✅ Model initialized from checkpoint: {self.model}")

    # -----------------------------
    # Step 5: Compute metrics
    # -----------------------------
    def compute_metrics(self, p):
        return_entity_level_metrics = False
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)
        true_predictions = [
            [self.label_list[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [self.label_list[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        metric = load("seqeval")
        results = metric.compute(predictions=true_predictions, references=true_labels)
        if return_entity_level_metrics:
           # Unpack nested dictionaries
           final_results = {}
           for key, value in results.items():
               if isinstance(value, dict):
                   for n, v in value.items():
                       final_results[f"{key}_{n}"] = v
               else:
                   final_results[key] = value
           return final_results
        else:
            return {
                "precision": results["overall_precision"],
                "recall": results["overall_recall"],
                "f1": results["overall_f1"],
                "accuracy": results["overall_accuracy"],
        }

    # -----------------------------
    # Step 6: Train model
    # -----------------------------
    def train(self):
        training_args = TrainingArguments(
            output_dir=self.config.training.output_dir,
            max_steps=self.config.training.max_steps,
            per_device_train_batch_size=self.config.training.train_batch_size,
            per_device_eval_batch_size=self.config.training.eval_batch_size,
            learning_rate=float(self.config.training.learning_rate),
            eval_strategy=self.config.training.eval_strategy,
            eval_steps=self.config.training.eval_steps,
            load_best_model_at_end=self.config.training.load_best_model,
            metric_for_best_model=self.config.training.metric_for_best_model,
            push_to_hub=self.config.training.push_to_hub,
            push_to_hub_model_id=self.config.training.hub_model_id,
            report_to=self.config.training.report_to
        )

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.eval_dataset,
            data_collator=default_data_collator,
            compute_metrics=self.compute_metrics,
            processing_class=self.processor,  # preserve your processing class usage
        )

        # Train
        self.trainer.train()
        model_save_path = self.config.model.trained_dir or "./model/final_trained"
        os.makedirs(model_save_path, exist_ok=True)
        self.trainer.save_model(model_save_path)

        # Evaluate on test set
        self.metrics = self.trainer.evaluate(self.test_dataset)
        logger.info("✅ Training and evaluation completed.")
        return self.metrics

