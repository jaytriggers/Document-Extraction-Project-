# invoice_ie/ocr_io.py
import os
import json
from typing import List, Dict, Optional
from tqdm import tqdm
from invoice_ie.logging_config import configure_logging
from invoice_ie.config import ProjectConfig
from paddleocr import PaddleOCR

logger = configure_logging()

class PaddleOCRRunner:
    """
    Handles OCR extraction using PaddleOCR and saves results in a Label Studio-ready JSON format.
    """

    def __init__(
        self,
        ocr: PaddleOCR,
        config: ProjectConfig,
        mode: str = "inference",
        images_folder: Optional[str] = None,
        output_json_path: Optional[str] = None,
    ):
        """
        Args:
            ocr: PaddleOCR instance
            config: ProjectConfig object
            mode: "train" or "inference"
            images_folder: optionally override the image folder path
            output_json_path: optionally override the output JSON path
        """

        self.ocr = ocr(lang = 'en')
        self.config = config
        self.mode = mode

        # resolve paths
        if images_folder is not None:
            self.images_folder = images_folder
        else:
            if mode == "train":
                self.images_folder = config.paths.train_images
            elif mode == "inference":
                self.images_folder = config.paths.inference_images
            else:
                logger.warning("This should appear in console, not in a file.")
                raise ValueError("mode must be 'train' or 'inference'")

        self.output_json_path = output_json_path or config.paths.paddle_ocr_json

        if not os.path.exists(self.images_folder):
            raise FileNotFoundError(f"Images folder does not exist: {self.images_folder}")

    def run(self) -> List[Dict]:
        """
        Run OCR on all images in the folder and save results to JSON.
        Returns:
            List of dicts, each ready for Label Studio.
        """
        logger.info("🚀 Starting OCR run in mode: %s", self.mode)
        logger.info("Images folder: %s", self.images_folder)
        logger.info("Output JSON path: %s", self.output_json_path)

        if not os.path.exists(self.images_folder):
            raise FileNotFoundError(f"Images folder does not exist: {self.images_folder}")

        # List images
        image_files = [
            f for f in os.listdir(self.images_folder)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        logger.info("Found %d image(s) to process.", len(image_files))
    
        if len(image_files) == 0:
            logger.warning("⚠️ No images found in folder: %s", self.images_folder)

        results_list = []

        for image_name in tqdm(image_files, desc=f"Processing {self.mode} images"):
            image_path = os.path.join(self.images_folder, image_name)
            logger.info("Processing image: %s", image_path)

            try:
                result = self.ocr.ocr(image_path)
                cleaned_result = []

                for page in result:
                    if isinstance(page, dict) and "rec_texts" in page:
                        texts = page["rec_texts"]
                        scores = page["rec_scores"]
                        polys = page["rec_polys"]

                        for text, score, poly in zip(texts, scores, polys):
                            cleaned_result.append({
                                "text": text,
                                "confidence": float(score),
                                "bounding_box": poly.tolist() if hasattr(poly, "tolist") else poly
                            })

                logger.info("✅ %s: extracted %d text boxes", image_name, len(cleaned_result))

                task = {
                    "data": {
                        "image": image_path,
                        "ocr_text": cleaned_result,
                    }
                }
                results_list.append(task)

            except Exception as e:
                 logger.exception("⚠️ OCR failed for image %s", image_name)

        # Save JSON results
        try:
            with open(self.output_json_path, "w", encoding="utf-8") as f:
                json.dump(results_list, f, ensure_ascii=False, indent=2)
            logger.info("🎉 OCR results successfully saved to: %s", self.output_json_path)
        except Exception as e:
            logger.exception("❌ Failed to save OCR results to JSON: %s", self.output_json_path)

        logger.info("🏁 OCR run completed. Total images processed: %d", len(results_list))
        return results_list
