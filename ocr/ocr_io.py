# invoice_ie/ocr_io.py
import os
import json
from typing import Dict, List
from invoice_ie.logging_config import configure_logging

logger = configure_logging()

class OCRIO:
    def build_lookup(self, data) -> Dict[str, Dict]:

        lookup = {}

        for entry in data:
            image_path = entry["data"]["image"]
            key = os.path.basename(image_path)
            lookup[key] = entry["data"]

        return lookup
