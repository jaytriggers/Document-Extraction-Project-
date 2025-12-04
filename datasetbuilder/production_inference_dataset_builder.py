# invoice_ie/datasetbuilder/production_inference_dataset_builder.py
import os
from PIL import Image
from datasets import Dataset, DatasetDict, Features, Value, Sequence, Array2D
from datasets import Image as HfImage
from invoice_ie.ocr.ocr_io import OCRIO
from invoice_ie.logging_config import configure_logging
from invoice_ie.config import ProjectConfig

logger = configure_logging()


class ProductionInferenceDatasetBuilder:
    """
    Production-ready builder for inference datasets.
    Converts images + OCR JSON entries into a Hugging Face DatasetDict
    with raw pixel bounding boxes.
    """

    def __init__(self, config: ProjectConfig):
        """
        Accepts ProjectConfig and automatically retrieves:
            - Inference images folder
            - PaddleOCR JSON path
        """
        self.images_folder = config.paths.inference_images
        self.ocr_io = OCRIO()

    def build(self, data) -> DatasetDict:
        """
        Builds a Hugging Face DatasetDict for inference.
        """

        # Handle case where OCR JSON may be nested under 'results'
        if isinstance(data, dict) and "results" in data:
            data = data["results"]
        
        # -----------------------
        # 1️⃣ Build OCR lookup
        # -----------------------
        lookup = self.ocr_io.build_lookup(data)
        all_data = []

        # -----------------------
        # 2️⃣ Process all images
        # -----------------------
        for file_name in os.listdir(self.images_folder):
            if not file_name.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            image_path = os.path.join(self.images_folder, file_name)

            if file_name not in lookup:
                logger.warning("No OCR entry found for %s — skipping", file_name)
                continue

            data = lookup[file_name]

            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as e:
                logger.error("Failed to open image %s: %s", image_path, e)
                continue

            words = []
            bboxes = []

            for item in data.get("ocr_text", []):
                text = item.get("text", "").strip()
                box = item.get("bounding_box", [])
                if text and len(box) == 4:
                    x0, y0 = box[0]
                    x1, y1 = box[2]
                    raw_box = [int(x0), int(y0), int(x1), int(y1)]
                    words.append(text)
                    bboxes.append(raw_box)

            all_data.append({
                "id": os.path.splitext(file_name)[0],
                "words": words,
                "bboxes": bboxes,
                "image": image
            })

            logger.info("Processed image: %s — %d words", file_name, len(words))

        # -----------------------
        # 3️⃣ Define Hugging Face features
        # -----------------------
        features = Features({
            "id": Value("string"),
            "words": Sequence(Value("string")),
            "bboxes": Array2D(dtype="int64", shape=(None, 4)),
            "image": HfImage(),
        })

        dataset = DatasetDict({
            "inference": Dataset.from_list(all_data).cast(features)
        })

        logger.info("✅ Processed %d images into Hugging Face dataset.", len(all_data))
        return dataset

