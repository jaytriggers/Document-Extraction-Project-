# invoice_ie/labelstudio_io.py

import os
import json
import uuid
from PIL import Image
from tqdm import tqdm

from invoice_ie.logging_config import configure_logging
from invoice_ie.config import ProjectConfig
from invoice_ie.ocr.ocr_runner import PaddleOCRRunner   # <-- integrated here

logger = configure_logging()


class LabelStudioConverter:
    """
    Converts PaddleOCR output into Label Studio prediction format.
    Fully modular and integrated with PaddleOCRRunner + ProjectConfig.
    """

    def __init__(
        self,
        runner: PaddleOCRRunner,
        config: ProjectConfig,
    ):
        self.runner = runner               # <-- OCR IS NOW FROM THE RUNNER
        self.config = config

        # resolve images folder 
        self.images_folder = config.paths.train_images
        if not self.images_folder:
           logger.error("Train images folder is missing in config.paths")
           raise ValueError("Missing train_images folder in config.paths")

        # where to save Label Studio JSON
        self.output_path = config.paths.to_label_studio
        if not self.output_path:
            logger.error("label_studio.to_label_studio is not set in config")
            raise ValueError("Missing Label Studio output path")

        logger.info("Initialized LabelStudioConverter")
        logger.info("Images folder: %s", self.images_folder)
        logger.info("Output JSON path: %s", self.output_path)

    # ----------------------------------------------------------------------

    def convert(self, save: bool = True):
        """
        Convert PaddleOCR output (from PaddleOCRRunner) → Label Studio predictions.
        """

        # ------------------ GET OCR RESULTS FROM RUNNER ------------------
        logger.info("Running PaddleOCRRunner to extract OCR results...")
        try:
            ocr_results = self.runner.run()   # <-- INTEGRATION FIXED
        except Exception:
            logger.exception("Failed to run PaddleOCRRunner")
            raise

        logger.info("OCR extracted %d entries", len(ocr_results))

        labelstudio_data = []

        # ------------------ CONVERSION LOOP ------------------
        for item in tqdm(ocr_results, desc="Converting to Label Studio predictions"):

            image_path = item["data"]["image"]

            # Fix image path if not absolute
            if not image_path.startswith(self.images_folder):
                image_path = os.path.join(self.images_folder, os.path.basename(image_path))

            # Load image to compute percentages
            try:
                with Image.open(image_path) as img:
                    width, height = img.size
            except Exception as e:
                logger.warning("Could not open %s: %s", image_path, e)
                width, height = 1, 1

            results = []

            # ------------------ REGIONS ------------------
            for region in item["data"].get("ocr_text", []):
                bbox = region["bounding_box"]
                text = region["text"]
                score = region.get("confidence", 1.0)

                # bounding box normalization
                x_min = min(p[0] for p in bbox)
                y_min = min(p[1] for p in bbox)
                x_max = max(p[0] for p in bbox)
                y_max = max(p[1] for p in bbox)

                x_perc = (x_min / width) * 100
                y_perc = (y_min / height) * 100
                w_perc = ((x_max - x_min) / width) * 100
                h_perc = ((y_max - y_min) / height) * 100

                uid = str(uuid.uuid4())[:10]

                # rectangle
                rect_result = {
                    "id": f"{uid}-r",
                    "from_name": "bbox",
                    "to_name": "image",
                    "type": "rectangle",
                    "value": {
                        "x": x_perc,
                        "y": y_perc,
                        "width": w_perc,
                        "height": h_perc,
                        "rotation": 0,
                    },
                }

                # transcription
                text_result = {
                    "id": f"{uid}-t",
                    "from_name": "transcription",
                    "to_name": "image",
                    "type": "textarea",
                    "value": {
                        "text": [text],
                        "x": x_perc,
                        "y": y_perc,
                        "width": w_perc,
                        "height": h_perc,
                        "rotation": 0,
                    },
                    "score": score,
                }

                results.extend([rect_result, text_result])

            # final Label Studio item
            labelstudio_data.append({
                "data": {
                    "image": f"http://localhost:8080/{os.path.basename(image_path)}",
                    "ocr": f"http://localhost:8080/{os.path.basename(image_path)}",
                },
                "predictions": [{
                    "result": results,
                    "score": 0.97,
                    "model_version": "paddleocr",
                }],
            })

        # ------------------ SAVE OUTPUT ------------------
        if save:
            try:
                with open(self.output_path, "w", encoding="utf-8") as f:
                    json.dump(labelstudio_data, f, ensure_ascii=False, indent=2)
                logger.info("Saved Label Studio predictions to %s", self.output_path)
            except Exception:
                logger.exception("❌ Failed to save Label Studio output JSON")
                raise

        logger.info("Total images converted: %d", len(labelstudio_data))
        return labelstudio_data
