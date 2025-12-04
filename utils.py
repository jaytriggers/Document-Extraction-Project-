# invoice_ie/utils.py
import random, os, numpy as np, torch

from PyPDF2 import PdfReader
from io import BytesIO

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def safe_mkdir(path: str):
    os.makedirs(path, exist_ok=True)



def get_pdf_page_count(file_bytes: bytes) -> int:
    reader = PdfReader(BytesIO(file_bytes))
    return len(reader.pages)
