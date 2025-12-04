import os
import json
import pickle
import numpy as np
from invoice_ie.logging_config import configure_logging
from tqdm import tqdm
from transformers import AutoModelForTokenClassification, LayoutLMv3ForTokenClassification, Trainer, TrainingArguments
from evaluate import load
from invoice_ie.config import ProjectConfig
from invoice_ie.inference.extraction_utils import extract_fields_from_predictions, clean_extracted_data

# -----------------------------
# Setup logger
# -----------------------------
logger = configure_logging()

class InferencePipeline:
    """
    Class-based inference pipeline for post-training evaluation.
    Includes:
        - model loading
        - trainer setup
        - evaluation
        - field extraction from predictions
    """

    def __init__(self, config: ProjectConfig):
        self.config = config
        self.model = None
        self.trainer = None
        self.label_list = None
        self.id2label = None
        self.processed_testset = None 
        self.original_dataset = None 
    # -----------------------------
    # Load label mappings
    # -----------------------------
    def load_data(self):
        dict_config = self.config.dicts
        processed_testset_path = self.config.paths.processed_dataset_dir
        original_dataset_path =  self.config.paths.dataset_dir 

        with open(os.path.join(processed_testset_path, 'test_dataset.pkl'), "rb") as f:
             self.processed_testset = pickle.load(f)
        
        with open(os.path.join(original_dataset_path, 'test_dataset.pkl'), "rb") as f:
             self.original_testset = pickle.load(f)
        
        with open(dict_config.label_list_path, "r") as f:
            self.label_list = json.load(f)
        logger.info(f"Loaded label list from {dict_config.label_list_path}")

        with open(dict_config.id2label_path, "r") as f:
            self.id2label = {int(k): v for k, v in json.load(f).items()}
        logger.info(f"Loaded id2label mapping from {dict_config.id2label_path}")


    # -----------------------------
    # Compute metrics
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
    # Load model
    # -----------------------------
    def load_model(self):
        model_dir = self.config.model.trained_dir
        hub_model_id = self.config.training.hub_model_id
        base_model = self.config.model.base_model

        if model_dir and os.path.exists(model_dir):
            logger.info(f"Loading trained model from directory: {model_dir}")
            self.model = AutoModelForTokenClassification.from_pretrained(model_dir)
        elif hub_model_id:
            logger.info(f"Loading model from HuggingFace Hub: {hub_model_id}")
            self.model = AutoModelForTokenClassification.from_pretrained("Jaytriggers/" + hub_model_id)
        else:
            logger.warning(f"No trained model found. Loading base checkpoint: {base_model}")
            self.model = LayoutLMv3ForTokenClassification.from_pretrained(base_model)

    # -----------------------------
    # Prepare Trainer
    # -----------------------------
    def prepare_trainer(self):
        inference_args = self.config.inference.__dict__
        training_args = TrainingArguments(
            output_dir=inference_args.get("output_dir", "./inference_output"),
            do_train=inference_args.get("do_train", False),
            do_predict=inference_args.get("do_predict", True),
            per_device_eval_batch_size=inference_args.get("per_device_eval_batch_size", 5),
            dataloader_drop_last=inference_args.get("dataloader_drop_last", False),
            report_to=inference_args.get("report_to", "none"),
            logging_strategy=inference_args.get("logging_strategy", "no")
        )

        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            compute_metrics=self.compute_metrics
        )
        logger.info("Trainer initialized successfully.")

    # -----------------------------
    # Evaluate on HF dataset
    # -----------------------------
    def evaluate(self):
        if self.trainer is None:
            raise ValueError("Trainer not initialized. Call prepare_trainer() first.")
        logger.info("Starting evaluation on dataset...")
        metrics = self.trainer.evaluate(self.processed_testset)
        logger.info(f"Evaluation metrics: {metrics}")
        return metrics

    # -----------------------------
    # Extract structured fields
    # -----------------------------
    def extract_fields(self):
        """
        Use trainer to predict on processed dataset, then extract structured fields
        using original dataset words.
        Returns list of cleaned structured data and metrics
        """
        # Predict
        logger.info("Running predictions on processed dataset...")
        predictions_output = self.trainer.predict(self.processed_testset)
        predictions, labels, metrics = predictions_output
        pred_ids = np.argmax(predictions, axis=2)

        all_extracted_data = []

        total_examples = min(len(self.processed_testset), len(self.original_testset))
        logger.info(f"Extracting fields for {total_examples} documents...")

        for i in tqdm(range(total_examples), desc="Extracting fields"):
            processed_example = self.processed_testset[i]
            original_example = self.original_testset[i]

            words = original_example["words"]
            preds = pred_ids[i]
            processed_labels = processed_example.get("labels", [-100] * len(preds))

            extracted_data = extract_fields_from_predictions(
                words=words,
                predictions=preds,
                labels=processed_labels,
                id2label=self.id2label,
                label_format="auto"
            )

            cleaned_data = clean_extracted_data(extracted_data)
            cleaned_data["document_id"] = original_example["id"]

            all_extracted_data.append(cleaned_data)

        logger.info(f"Successfully extracted data from {len(all_extracted_data)} documents")
        return all_extracted_data, metrics

