# invoice_ie/inference/production_inference.py
import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from transformers import AutoModelForTokenClassification, AutoProcessor
from invoice_ie.logging_config import configure_logging
from invoice_ie.config import ProjectConfig
from invoice_ie.datasetbuilder.production_inference_dataset_builder import ProductionInferenceDatasetBuilder
from invoice_ie.inference.extraction_utils import  extract_document_fields
from invoice_ie.ocr.ocr_runner import PaddleOCRRunner 

# -----------------------------
# Setup logger
# -----------------------------
# logger
logger = configure_logging()
    
class ProductionInferencePipeline:
      """
      Class based production pipeline 
      Includes:
              - Build Dataset from Ocr 
              - Load the model 
              - Load labels 
              - Instantiate processor 
              - Predict and extract extract_fields_from_predictions
      """

      def __init__ (self , config: ProjectConfig, runner: PaddleOCRRunner, max_length: int = 512):
          self.config = config 
          self.runner = runner 
          self.dataset_builder = None 
          self.model = None
          self.id2label = None 
          self.processor_name = None
          self.device = None
          self.max_length = max_length 

      def run_ocr(self):
          self.ocr_results = self.runner.run()
          return self.ocr_results
          logger.info("OCR extracted %d entries", len(ocr_results))
          
      def build_dataset(self):
          builder = ProductionInferenceDatasetBuilder(self.config)
          dataset = builder.build(self.ocr_results)
          self.dataset = dataset['inference']
          return self.dataset
      
      def _is_valid_model_dir(self, path):
          required_files = ["config.json", "pytorch_model.bin"]
          return all(os.path.exists(os.path.join(path, f)) for f in required_files)

      def load_model(self, source: str = None):
          model_dir = self.config.model.trained_dir
          hub_model_id = self.config.training.hub_model_id
          base_model = self.config.model.base_model

          if source == "hub":
             if not hub_model_id:
                raise RuntimeError("hub_model_id must be set when loading from hub.")
             logger.info(f"Force-loading model from HuggingFace Hub: {hub_model_id}")
             self.model = AutoModelForTokenClassification.from_pretrained(
                 "Jaytriggers/" + hub_model_id
             )
             self.processor_name = base_model
             return self.model

          if model_dir and os.path.exists(model_dir) and self._is_valid_model_dir(model_dir):
             logger.info(f"Loading trained model from: {model_dir}")
             self.model = AutoModelForTokenClassification.from_pretrained(model_dir)
             self.processor_name = model_dir

          elif hub_model_id:
               logger.info(f"Loading model from HuggingFace Hub: {hub_model_id}")
               self.model = AutoModelForTokenClassification.from_pretrained(
                    "Jaytriggers/" + hub_model_id
               )
               self.processor_name = base_model

          else:
               raise RuntimeError(
                   f"Failed to load model from directory ({model_dir}) or HuggingFace Hub."
               )

          # -----------------------
          # Device setup
          # -----------------------     
          self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

          logger.info("Using device: %s", self.device)

          self.model.to(self.device)
          self.model.eval()

          logger.info(f"Model moved to device: {self.device}")
          return self.model
      
      def load_labelmap(self):
          if getattr(self.config.dicts,"id2label_path",None) is None:
             raise ValueError("Config.dicts.id2label_path not set")
          with open(self.config.dicts.id2label_path, "r", encoding="utf-8") as f:
             id2label_raw = json.load(f)
          # convert label keys to int 
          self.id2label = {int(k):v for k,v in id2label_raw.items()}
          logger.info("Loaded self.id2label mapping with %d labels", len(self.id2label))
      
      def instantiate_processor(self):
          logger.info("Loading processor from: %s",self.processor_name)
          self.processor = AutoProcessor.from_pretrained(self.processor_name, apply_ocr=False)

      @staticmethod 
      def normalize_box_to_1000(bbox, width: int, height: int):
          x0, y0, x1, y1 = bbox
          return [
            int(x0 / width * 1000),
            int(y0 / height * 1000),
            int(x1 / width * 1000),
            int(y1 / height * 1000),
           ]
      
      def run(self, source : int = 0.9):
          self.confidence_threshold = source 
          all_extracted_data = {}
          logger.info("Starting inference loop for %d documents...", len(self.dataset))
          for example in tqdm(self.dataset, desc="Running inference"):
              image_id = example['id']
              pil_image = example["image"].convert("RGB")
              width , height = pil_image.size

              words = example.get("words", [])
              raw_bboxes = example.get("bboxes", [])

              # normalize bboxes into LayoutLM 0-1000
              normalized_boxes = [self.normalize_box_to_1000(b, width, height) for b in raw_bboxes]
              
              # encode with processor
              encoding = self.processor(
                  pil_image,
                  words,
                  boxes=normalized_boxes,
                  truncation=True,
                  padding="max_length",
                  max_length=self.max_length,
                  return_tensors="pt",
                  return_offsets_mapping=True,
              )
              # move tensors to device
              for k, v in encoding.items():
                  encoding[k] = v.to(self.device)
              
              # forward pass
              with torch.no_grad():
                   outputs = self.model(
                      input_ids=encoding["input_ids"],
                      attention_mask=encoding["attention_mask"],
                      bbox=encoding["bbox"],
                      pixel_values=encoding["pixel_values"],
                   )
                   logits = outputs.logits  # shape: (1, seq_len, num_labels)

              probs = F.softmax(logits, dim=-1).cpu().squeeze(0).numpy()  # (seq_len, num_labels)
              preds = probs.argmax(axis=-1)  # token-level predictions

              offsets = encoding["offset_mapping"].cpu().squeeze(0).numpy()  # (seq_len, 2)
              token_bboxes = encoding["bbox"].cpu().squeeze(0).numpy()  # (seq_len, 4)

              is_padding_or_special = (offsets[:, 0] == 0) & (offsets[:, 1] == 0)
              is_word_start = (~is_padding_or_special) & (offsets[:, 0] == 0)
              selected_indices = is_word_start.nonzero()[0]

              # word-level arrays
              word_level_preds = preds[selected_indices]
              word_level_probs = probs[selected_indices]
              word_level_bboxes = token_bboxes[selected_indices]



              # Build a label list for extraction filtering.
              # There is no ground-truth label at production time; use a non -100 value so extraction keeps tokens.
              #labels_for_extraction = [0] * len(word_level_preds)

              # call extraction helper (it expects predictions as integer IDs and id2label mapping)
              #extracted_data = extract_fields_from_predictions(
                 #words=words,
                 #predictions=word_level_preds.tolist() if isinstance(word_level_preds, np.ndarray) else list(word_level_preds),
                 #labels=labels_for_extraction,
                 #id2label=self.id2label,
                 #label_format="auto"
              #)

              #cleaned = clean_extracted_data(extracted_data)
              #cleaned["document_id"] = image_id
              #all_extracted_data.append(cleaned)
              
              image_results = []
              for i, label_id in enumerate(word_level_preds):
                  conf = float(word_level_probs[i, label_id])
                  bbox1000 = word_level_bboxes[i].tolist()

                  # Convert LayoutLM 0-1000 -> pixel coordinates
                  x0 = int(bbox1000[0] * width / 1000)
                  y0 = int(bbox1000[1] * height / 1000)
                  x1 = int(bbox1000[2] * width / 1000)
                  y1 = int(bbox1000[3] * height / 1000)

                  label_name = self.id2label.get(str(label_id), str(label_id))
                  image_results.append(((x0, y0, x1, y1), int(label_id), label_name, conf))

              all_extracted_data[image_id] = image_results


          logger.info("Inference completed for %d documents", len(all_extracted_data))

          # extract fields
          structured_outputs = extract_document_fields(all_extracted_data, self.dataset, self.id2label, confidence_threshold=self.confidence_threshold)
          return structured_outputs


          #No evaluation metrics in production pipeline by default
          #return all_extracted_data, None

