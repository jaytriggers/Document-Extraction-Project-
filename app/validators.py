import sys
import os

# Add project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import magic
from fastapi import UploadFile, HTTPException, status
from utils import get_pdf_page_count

MAX_FILE_SIZE_MB = 5 
MAX_PDF_PAGES = 10
MAX_DOC_PER_BATCH = 5 

ALLOWED_EXT = {"png","jpg","jpeg","pdf"}
ALLOWED_MIME_TYPES = {"application/pdf",
    "image/png",
    "image/jpeg"}

async def validate(file:UploadFile):
         # verify file extension 
          filename = file.filename.lower()
          if not any(filename.endswith(ext) for ext in ALLOWED_EXT):
              raise HTTPException(status_code =status.HTTP_400_BAD_REQUEST, 
                                  detail = "Unsupported File Type")

         # read file as byte 
          file_byte = await file.read()

         # return to start of file 
          await file.seek(0)

         # check file size 
          file_byte_mb = len(file_byte) / (1024 * 1024)
          if file_byte_mb >  MAX_FILE_SIZE_MB : 
                 raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                                     detail=f"file size must not exceed{MAX_FILE_SIZE_MB}")
         
         # MIME check (using python-magic) 
          mime_type = magic.from_buffer(file_byte , mime = True )
          if mime_type not in ALLOWED_MIME_TYPES:
                 raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                                     detail=f"unsupported MIME_TYPE : {mime_type}")
         
          # check pdf pages
          if filename.endswith('pdf'):
             page_count = get_pdf_page_count(file_byte)
             if page_count > MAX_PDF_PAGES :
                   raise HTTPException(status_code= status.HTTP_413_CONTENT_TOO_LARGE,
                                       detail=f"pages of file exceeds the maximum acceptable pages : {MAX_PDF_PAGES }")
             
        
       

             


          