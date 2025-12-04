# Doc_Extr_Project/logging_config.py
import logging
from logging import Logger

def configure_logging(level=logging.INFO) -> Logger:
    fmt = "%(asctime)s — %(name)s — %(levelname)s — %(message)s"
    logging.basicConfig(level=level, format=fmt)
    logger = logging.getLogger("Doc_Extr_Project")
    return logger

