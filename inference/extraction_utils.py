from invoice_ie.logging_config import configure_logging
import re 
from collections import defaultdict
import math


import numpy as np

logger = configure_logging()


def extract_fields_from_predictions(words, predictions, labels, id2label, label_format="auto"):
    """
    Extract structured data from model predictions - supports both BIO and plain labeling schemes

    Args:
        words: List of words
        predictions: List of prediction IDs
        labels: List of label IDs (for filtering padding tokens)
        id2label: Dictionary mapping ID to label name
        label_format: "bio", "plain", or "auto" (auto-detect)
    Returns:
        Dict[str, str]: Extracted fields mapped to concatenated text
    """
    # Step 1: Filter out padding tokens
    true_predictions, true_labels = [], []
    for pred, label in zip(predictions, labels):
        if label != -100:
            true_predictions.append(id2label[pred])
            true_labels.append(id2label[label])

    # Step 2: Align words with filtered predictions
    min_len = min(len(words), len(true_predictions))
    valid_words = words[:min_len]
    valid_predictions = true_predictions[:min_len]

    if not valid_words:
        logger.warning("No valid words found after filtering padding tokens.")
        return {}

    # Step 3: Auto-detect label format if needed
    if label_format == "auto":
        label_format = "bio" if any(pred.startswith(("B-", "I-")) for pred in valid_predictions) else "plain"

    extracted_data = {}

    if label_format == "bio":
        current_field, current_text = None, []
        for word, prediction in zip(valid_words, valid_predictions):
            if prediction.startswith("B-"):
                if current_field and current_text:
                    extracted_data[current_field] = " ".join(current_text)
                current_field = prediction[2:]
                current_text = [word]
            elif prediction.startswith("I-"):
                field_name = prediction[2:]
                if current_field == field_name:
                    current_text.append(word)
                else:
                    if current_field and current_text:
                        extracted_data[current_field] = " ".join(current_text)
                    current_field = field_name
                    current_text = [word]
            else:  # O tag
                if current_field and current_text:
                    extracted_data[current_field] = " ".join(current_text)
                    current_field, current_text = None, []

        # Save final field
        if current_field and current_text:
            extracted_data[current_field] = " ".join(current_text)

    else:  # plain labeling
        current_prediction = valid_predictions[0]
        current_text = [valid_words[0]]
        for word, prediction in zip(valid_words[1:], valid_predictions[1:]):
            if prediction == current_prediction:
                current_text.append(word)
            else:
                if current_prediction != "O" and current_text:
                    if current_prediction in extracted_data:
                        extracted_data[current_prediction] += " " + " ".join(current_text)
                    else:
                        extracted_data[current_prediction] = " ".join(current_text)
                current_prediction = prediction
                current_text = [word]

        # Save final span
        if current_prediction != "O" and current_text:
            if current_prediction in extracted_data:
                extracted_data[current_prediction] += " " + " ".join(current_text)
            else:
                extracted_data[current_prediction] = " ".join(current_text)

    return extracted_data

def clean_extracted_data(extracted_data):
    """
    Clean up the extracted text (remove field labels, etc.)
    """
    cleaned = {}

    for field, text in extracted_data.items():
        # Remove common field labels
        if field == "invoice_number":
            text = text.replace("INVOICE", "").replace("INV", "").replace("#", "").replace("ID", "").strip()
            text = text.lstrip(":").strip()
        elif field == "invoice_date":
            text = text.replace("DATE", "").replace("INVOICE DATE", "").strip()
            text = text.lstrip(":").strip()
        elif field == "total":
            text = text.replace("TOTAL", "").replace("AMOUNT", "").replace("$", "").strip()
            text = text.lstrip(":").strip()
        # Add more cleaning rules as needed

        cleaned[field] = text

    return cleaned


def clean_label(label_name: str):
    """Remove BIO prefixes and normalize keys."""
    return label_name.replace("B-", "").replace("I-", "").strip()

def postprocess_value(label, text):
    """Apply cleaning rules depending on the field type."""
    t = text.strip()

    if label == "Invoice Number":
        t = re.sub(r"(?i)^invoice\s*number[: ]*", "", t).strip()
        t = re.sub(r"(?i)po\s*number[: ]*\S+", "", t).strip()

    elif label == "Buyer Name":
        t = re.sub(r"^[^:]*:\s*", "", t).strip()

    elif label == "Buyer Address":
        t = re.sub(r"(?i)^address[: ]*", "", t).strip()

    elif label == "Buyer Email":
        t = re.sub(r"^[^:]*:\s*", "", t).strip()

    elif label == "Total":
        t = re.sub(r"(?i)^balance\s*due[: ]*", "", t).strip()

    elif label == "Invoice Date":
        t = re.sub(r"(?i)^date[: ]*", "", t).strip()

    elif label == "Due Date":
        t = re.sub(r"(?i)^due\s*date[: ]*", "", t).strip()

    return t.strip()

def bbox_center(bbox):
    """Return the (cx, cy) center of a bbox = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = bbox
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def find_nearest_value(anchor_bbox, candidates):
    """
    Given:
      anchor_bbox = (x0, y0, x1, y1)
      candidates = list of (word, bbox)

    Return:
      text of the word whose bbox is closest to anchor_bbox.
    """
    if not candidates:
        return None

    anchor_cx, anchor_cy = bbox_center(anchor_bbox)

    best_word = None
    best_dist = float("inf")

    for word, bbox in candidates:
        try:
            cx, cy = bbox_center(bbox)
            dist = math.sqrt((cx - anchor_cx) ** 2 + (cy - anchor_cy) ** 2)
        except:
            continue

        if dist < best_dist:
            best_dist = dist
            best_word = word

    return best_word



def extract_document_fields(results, dataset, label_map=None, confidence_threshold=0.5):
    """
    Converts model predictions into structured key-value pairs.
    Special rule: Buyer Email selection is based on closest bbox to Buyer Name bbox.
    """

    structured_outputs = {}

    # Which fields should use proximity logic?
    proximity_sensitive_labels = {"Buyer Email"}  # ONLY Buyer Email as requested
    buyer_name_label = "Buyer Name"

    for example in dataset:
        image_id = example["id"]
        words = example["words"]

        if image_id not in results:
            continue

        preds = results[image_id]

        grouped = defaultdict(list)              # label -> list of predicted words
        bboxes_per_label = defaultdict(list)     # label -> list of (word, bbox)
        label_bboxes = {}                        # label -> FIRST bbox from prediction

        # ---------------------- STEP 1 — COLLECT TOKENS ----------------------
        for i, ((x0, y0, x1, y1), label_id, raw_label, conf) in enumerate(preds):

            if conf < confidence_threshold:
                continue

            label_name = label_map.get(label_id, raw_label) if label_map else raw_label
            if label_name.startswith("O"):
                continue

            norm_label = clean_label(label_name)
            if not norm_label:
                continue

            if i >= len(words):
                continue

            word = words[i]

            grouped[norm_label].append(word)
            bboxes_per_label[norm_label].append((word, (x0, y0, x1, y1)))

            if norm_label not in label_bboxes:
                label_bboxes[norm_label] = (x0, y0, x1, y1)

        # ---------------------- STEP 2 — BUILD RESULTS ----------------------
        final_fields = {}

        for label, word_list in grouped.items():

            # -------- SPECIAL CASE: BUYER EMAIL PROXIMITY TO BUYER NAME -------
            if label == "Buyer Email":

                if buyer_name_label in label_bboxes:
                    anchor_bbox = label_bboxes[buyer_name_label]   # Buyer Name is anchor
                    candidates = bboxes_per_label.get(label, [])

                    if candidates:
                       # Keep only candidate words that look like emails
                       email_candidates = [(w, b) for w, b in candidates if "@" in w]
    
                       if email_candidates:
                          nearest_text = find_nearest_value(anchor_bbox, email_candidates)
                          if nearest_text:
                             cleaned = postprocess_value(label, nearest_text)
                             final_fields[label] = cleaned
                             continue  # skip fallback

                # Fallback: join everything normally
                combined = " ".join(word_list)
                cleaned = postprocess_value(label, combined)
                final_fields[label] = cleaned
                continue

            # -------- NORMAL PROCESSING FOR OTHER FIELDS -------
            combined = " ".join(word_list)
            cleaned = postprocess_value(label, combined)
            final_fields[label] = cleaned

        structured_outputs[image_id] = final_fields

    return structured_outputs