# Fast Api imports
from fastapi import FastAPI, Depends, UploadFile, File, HTTPException, status
from typing import List
from invoice_ie.app.auth.auth import get_current_user, router as auth_router
from invoice_ie.app.validators import validate
import invoice_ie.app.auth.models as models 
from invoice_ie.app.auth.database import engine

import os 
import yaml
from paddleocr import PaddleOCR

# import local modules 
from invoice_ie import config
from invoice_ie.ocr import ocr_runner
from invoice_ie.inference.PRinference import ProductionInferencePipeline

# --------------------------------
# Instantiate Config class and Ocr 
# --------------------------------
cfg = config.ProjectConfig.from_dict(yaml.safe_load(open("invoice_ie/config.yaml")))
ocr = ocr_runner.PaddleOCRRunner(PaddleOCR, cfg, "inference")
app = FastAPI()

# include /auth/ routes
app.include_router(auth_router)

#binds and create models
models.Base.metadata.create_all(bind=engine)

# =========================================================
#  UPLOAD ENDPOINT
# =========================================================
@app.post("/upload")
async def upload(
    user: dict = Depends(get_current_user),
    files: List[UploadFile] = File(...)
):
    MAX_DOCS_PER_BATCH = 5

    if len(files) > MAX_DOCS_PER_BATCH:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Max {MAX_DOCS_PER_BATCH} documents allowed"
        )

    # 1️⃣ Clear old inference images
    inference_dir = cfg.paths.inference_images
    for f in os.listdir(inference_dir):
        os.remove(os.path.join(inference_dir, f))

    # 2️⃣ Save uploaded files
    saved_files = []
    for file in files:
        await validate(file)

        dest_path = os.path.join(inference_dir, file.filename)
        with open(dest_path, "wb") as f:
            f.write(await file.read())

        saved_files.append(file.filename)

    return {
        "message": "Upload successful",
        "files_received": saved_files
    }

# =========================================================
#  EXTRACT ENDPOINT 
# =========================================================
@app.post("/extract")
async def extract(user: dict = Depends(get_current_user)):

    # Read files from inference_images/
    inference_dir = cfg.paths.inference_images
    saved_files = [
        f for f in os.listdir(inference_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]

    if not saved_files:
        raise HTTPException(
            status_code=400,
            detail="No uploaded images found. Please upload documents first."
        )

    # 1️⃣ Re-initialize pipeline
    pipeline = ProductionInferencePipeline(cfg, ocr)

    pipeline.run_ocr()
    pipeline.build_dataset()
    pipeline.load_model()
    pipeline.instantiate_processor()
    pipeline.load_labelmap()

    # 2️⃣ Run inference
    extracted = pipeline.run()

    # 3️⃣ Prepare response
    results = []
    for filename, doc_result in zip(saved_files, extracted):
        results.append({
            "filename": filename,
            "status": "success",
            "extracted": extracted[doc_result]
        })

    return {"documents": results}
