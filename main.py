from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import pdfplumber
import tempfile
import os
from datetime import datetime, timedelta
import traceback
import re
import requests
import json
from typing import Dict, List, Any, Tuple, Optional
from openai import OpenAI
import dotenv
import base64
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import io
import cv2
import pytesseract
from dataclasses import dataclass
from dateutil import parser as dateparser
from pytesseract import Output
from werkzeug.utils import secure_filename
import subprocess
import time
import uuid
from flask import jsonify
from datetime import datetime
import shutil
import PyPDF2
import easyocr
import fitz  # PyMuPDF
import logging
import warnings
import gc  # For garbage collection
import concurrent.futures
from functools import partial

# New imports for enhanced OCR
try:
    from paddleocr import PaddleOCR
    PADDLEOCR_AVAILABLE = True
except ImportError:
    PADDLEOCR_AVAILABLE = False
    print("PaddleOCR not available. Install with: pip install paddleocr")

try:
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    import torch
    TROCR_AVAILABLE = True
except ImportError:
    TROCR_AVAILABLE = False
    print("TrOCR not available. Install with: pip install transformers torch")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Suppress PyTorch warning about pin_memory
warnings.filterwarnings("ignore", message=".*pin_memory.*")

# Load environment variables
dotenv.load_dotenv()

# Define Flask app
app = Flask(__name__)
CORS(app, origins=["*"], supports_credentials=True)

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

# Configuration for processing
CONFIG = {
    "process_all_pages": True,  # Process all pages in the document
    "max_workers": 4,  # Number of parallel workers for processing
    "ocr_engines_to_use": ["openai_vision"],  # Use only the most effective OCR engine for speed
    "fast_mode": True,  # Enable fast processing mode
    "page_batch_size": 5,  # Process pages in batches for memory efficiency
    "progress_tracking": True  # Track progress for multi-page documents
}

# Initialize EasyOCR reader with memory optimization
try:
    # Initialize with GPU if available, memory optimization
    easyocr_reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available(), 
                                   detector=True, recognizer=True,
                                   quantize=True)  # Enable quantization to reduce memory
except Exception as e:
    logger.error(f"Failed to initialize EasyOCR: {e}")
    # Fallback to CPU version with memory optimization
    easyocr_reader = easyocr.Reader(['en'], gpu=False, 
                                   detector=True, recognizer=True,
                                   quantize=True)

# Initialize enhanced OCR engines
paddleocr_reader = None
trocr_processor = None
trocr_model = None

# Initialize PaddleOCR if available
if PADDLEOCR_AVAILABLE:
    try:
        paddleocr_reader = PaddleOCR(use_angle_cls=True, lang='en', show_log=False, 
                               use_mp=True, use_tensorrt=True, 
                               use_gpu=torch.cuda.is_available())
        logger.info("PaddleOCR initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize PaddleOCR: {e}")
        paddleocr_reader = None

# Initialize TrOCR if available
if TROCR_AVAILABLE:
    try:
        trocr_processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
        trocr_model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')
        logger.info("TrOCR initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize TrOCR: {e}")
        trocr_processor = None
        trocr_model = None

# Scanner configuration
SCANNER_MODEL = "Brother ADS-4900W"
SCANNER_INTERFACE = "twain"  # Could be "twain" or "sane" depending on platform
SCANNER_SETTINGS = {
    "resolution": 300,  # DPI
    "color_mode": "color",  # color, grayscale, or black_white
    "paper_size": "a4",  # a4, letter, etc.
    "duplex": True,  # Scan both sides
    "auto_crop": True,  # Auto-crop pages
    "despeckle": True,  # Remove speckles
    "brightness": 0,  # -100 to 100
    "contrast": 0,  # -100 to 100
}

# Create uploads directory if it doesn't exist
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Create scans directory for direct scanner output
SCANS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scans')
os.makedirs(SCANS_DIR, exist_ok=True)

# Create history directory with 24-hour retention
HISTORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'history')
os.makedirs(HISTORY_DIR, exist_ok=True)

# --------------------------------------------------------------------
# Enhanced PDF Validation and Processing with Advanced OCR
# --------------------------------------------------------------------
class EnhancedPDFProcessor:
    """Enhanced PDF validation and processing with advanced OCR capabilities"""
    
    def __init__(self):
        self.min_dpi = 200
        self.max_file_size_mb = 100  # Increased to handle larger documents
        self.client = client
        self.ocr_engines = {
            'tesseract': self._ocr_with_tesseract,
            'easyocr': self._ocr_with_easyocr,
            'openai_vision': self._ocr_with_openai_vision,
        }
        
        # Add advanced OCR engines if available
        if paddleocr_reader:
            self.ocr_engines['paddleocr'] = self._ocr_with_paddleocr
        
        if trocr_processor and trocr_model:
            self.ocr_engines['trocr'] = self._ocr_with_trocr
        
        # Critical fields with specific scoring thresholds
        self.critical_fields = {
            "patient_name": 60,  # 60% when name is present
            "patient_id": 75,    # 75% when ID is present
            "diagnosis": 80,      # 80% when diagnosis is present
            "service_dates": 90,  # 90% for other qualifications
            "facility": 90,
            "declarations": 90,
            "physician_name": 90,
            "icd_codes": 90  # New required field
        }
        
        # Define field extraction patterns
        self.field_patterns = {
            'patient_name': [
                r'(?i)surname[:\s]+([A-Za-z\s]+)',
                r'(?i)other\s*names[:\s]+([A-Za-z\s]+)',
                r'(?i)patient\s*name[:\s]+([A-Za-z\s]+)',
                r'(?i)name[:\s]+([A-Za-z\s]+)',
                r'(?i)patient[:\s]+([A-Za-z\s]+)',
                r'(?i)full\s*name[:\s]+([A-Za-z\s]+)',
                r'(?i)margaret\s*wanjau\s*notes[:\s]+([A-Za-z\s]+)',  # Specific to the document
                # New patterns for birth notification
                r'(?i)first\s*name[:\s]+([A-Za-z\s]+)',
                r'(?i)other\s*name[:\s]+([A-Za-z\s]+)',
                r'(?i)father\'s\s*name[:\s]+([A-Za-z\s]+)',
                r'(?i)name[:\s]*-?\s*first\s*name[:\s]+([A-Za-z\s]+)',
                r'(?i)name[:\s]*-?\s*other\s*name[:\s]+([A-Za-z\s]+)',
                # Enhanced birth notification patterns
                r'(?i)first\s*name:\s*([A-Za-z\s]+)',
                r'(?i)other\s*name:\s*([A-Za-z\s]+)',
                r'(?i)father\'s\s*name:\s*([A-Za-z\s]+)',
            ],
            'patient_id': [
                r'(?i)patient\s*id[:\s]+([A-Za-z0-9\-]+)',
                r'(?i)ip\s*no[:\s]+([A-Za-z0-9\-]+)',
                r'(?i)id\s*no[:\s]+([A-Za-z0-9\-]+)',
                r'(?i)patient\s*no[:\s]+([A-Za-z0-9\-]+)',
                r'(?i)identification[:\s]+([A-Za-z0-9\-]+)',
                # New patterns for birth notification
                r'(?i)serial\s*no[:\s]+([A-Za-z0-9\-]+)',
                r'(?i)form\s*no[:\s]+([A-Za-z0-9\-]+)',
                r'(?i)reference\s*no[:\s]+([A-Za-z0-9\-]+)',
                # Enhanced birth notification patterns
                r'(?i)serial\s*no\.\s*b1:\s*([A-Za-z0-9\-]+)',
            ],
            'diagnosis': [
                r'(?i)diagnosis[:\s]+([A-Za-z0-9\s\,\.\-]+)',
                r'(?i)diagnosis\s*code[:\s]+([A-Za-z0-9\s\,\.\-]+)',
                r'(?i)clinical\s*diagnosis[:\s]+([A-Za-z0-9\s\,\.\-]+)',
                r'(?i)provisional\s*diagnosis[:\s]+([A-Za-z0-9\s\,\.\-]+)',
                r'(?i)final\s*diagnosis[:\s]+([A-Za-z0-9\s\,\.\-]+)',
            ],
            'date_of_birth': [
                r'(?i)date\s*of\s*birth[:\s]+([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})',
                r'(?i)d\.o\.b[:\s]+([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})',
                r'(?i)dob[:\s]+([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})',
                r'(?i)birth\s*date[:\s]+([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})',
                # New patterns for birth notification
                r'(?i)date\s*of\s*birth[:\s]*-?\s*day[:\s]+([0-9]{1,2})',
                r'(?i)date\s*of\s*birth[:\s]*-?\s*month[:\s]+([0-9]{1,2})',
                r'(?i)date\s*of\s*birth[:\s]*-?\s*year[:\s]+([0-9]{2,4})',
                r'(?i)day[:\s]+([0-9]{1,2})\s*month[:\s]+([0-9]{1,2})\s*year[:\s]+([0-9]{2,4})',
                # Enhanced birth notification patterns
                r'(?i)day:\s*([0-9]{1,2})',
                r'(?i)month:\s*([0-9]{1,2})',
                r'(?i)year:\s*([0-9]{2,4})',
            ],
            'gender': [
                r'(?i)gender[:\s]+(male|female|m|f)',
                r'(?i)sex[:\s]+(male|female|m|f)',
                # New patterns for birth notification
                r'(?i)male[:\s]*\[✓\]',
                r'(?i)female[:\s]*\[✓\]',
                r'(?i)sex[:\s]*-?\s*male[:\s]*\[✓\]',
                r'(?i)sex[:\s]*-?\s*female[:\s]*\[✓\]',
                # Enhanced birth notification patterns
                r'\[\s*\]\s*Male\s*\[\s*✓\s*\]\s*Female',
                r'\[\s*✓\s*\]\s*Male\s*\[\s*\]\s*Female',
            ],
            'facility_name': [
                r'(?i)facility\s*name[:\s]+([A-Za-z0-9\s\.\-]+)',
                r'(?i)hospital\s*name[:\s]+([A-Za-z0-9\s\.\-]+)',
                r'(?i)clinic\s*name[:\s]+([A-Za-z0-9\s\.\-]+)',
            ],
            'physician_name': [
                r'(?i)physician\s*name[:\s]+([A-Za-z\s\.]+)',
                r'(?i)doctor\s*name[:\s]+([A-Za-z\s\.]+)',
                r'(?i)attending\s*physician[:\s]+([A-Za-z\s\.]+)',
                r'(?i)consultant[:\s]+([A-Za-z\s\.]+)',
                r'(?i)treating\s*doctor[:\s]+([A-Za-z\s\.]+)',
                r'(?i)physician[:\s]+([A-Za-z\s\.]+)',
                r'(?i)dr\.?\s*([A-Za-z\s\.]+)',
            ],
            'service_date': [
                r'(?i)service\s*date[:\s]+([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})',
                r'(?i)date\s*of\s*service[:\s]+([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})',
                r'(?i)admission\s*date[:\s]+([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})',
                r'(?i)discharge\s*date[:\s]+([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})',
                r'(?i)date[:\s]+([0-9]{1,2}[\/\-][0-9]{1,2}[\/\-][0-9]{2,4})',
            ],
            'icd_codes': [
                r'(?i)icd\s*code[:\s]+([A-Za-z0-9\.]+)',
                r'(?i)icd-10[:\s]+([A-Za-z0-9\.]+)',
                r'(?i)icd-11[:\s]+([A-Za-z0-9\.]+)',
                r'(?i)diagnosis\s*code[:\s]+([A-Za-z0-9\.]+)',
                r'(?i)icd\s*code\s*\(icd-11\)[:\s]+([A-Za-z0-9\.]+)',
                r'(?i)icd-11\s*code[:\s]+([A-Za-z0-9\.]+)',
            ],
            'sha_membership_number': [
                r'(?i)sha\s*membership[:\s]+([A-Za-z0-9\-]+)',
                r'(?i)membership\s*no[:\s]+([A-Za-z0-9\-]+)',
                r'(?i)sha\s*id[:\s]+([A-Za-z0-9\-]+)',
            ],
            'benefit_package': [
                r'(?i)benefit\s*package[:\s]+([A-Za-z\s]+)',
                r'(?i)package[:\s]+([A-Za-z\s]+)',
                r'(?i)coverage[:\s]+([A-Za-z\s]+)',
            ],
            'authorization_code': [
                r'(?i)authorization\s*code[:\s]+([A-Za-z0-9\-]+)',
                r'(?i)auth\s*code[:\s]+([A-Za-z0-9\-]+)',
                r'(?i)pre-authorization[:\s]+([A-Za-z0-9\-]+)',
            ],
            'total_cost': [
                r'(?i)total\s*cost[:\s]+([0-9\.\,]+)',
                r'(?i)total\s*amount[:\s]+([0-9\.\,]+)',
                r'(?i)amount[:\s]+([0-9\.\,]+)',
                r'(?i)cost[:\s]+([0-9\.\,]+)',
            ]
        }
        
    def process_document(self, file_path: str, original_filename: str) -> Dict[str, Any]:
        """Process document with enhanced validation and advanced OCR"""
        result = {
            "success": False,
            "validation": {},
            "extracted_data": {},
            "confidence_score": 0,
            "is_compliant": False,
            "requirements_met": False,
            "requirements_status": {},
            "field_status": {},
            "recommendations": [],
            "processing_time": 0,
            "errors": [],
            "ocr_info": {},
            "debug_info": {},
            "document_type": "",
            "pages_processed": 0,
            "total_pages": 0,
            "page_requirements": {}  # New field to track requirements per page
        }
        
        start_time = time.time()
        
        try:
            # Step 1: Validate PDF
            validation = self._validate_pdf(file_path)
            result["validation"] = validation
            result["total_pages"] = validation.get("pages", 0)
            
            if not validation["is_valid"]:
                result["errors"] = validation["issues"]
                return result
            
            # Step 2: Extract text based on PDF type
            if validation["is_scanned"]:
                # Use advanced OCR for scanned PDFs
                extracted_text, ocr_info, page_requirements = self._extract_text_from_scanned_pdf_advanced(file_path)
                result["ocr_info"] = ocr_info
                result["pages_processed"] = ocr_info.get("pages_processed", 0)
                result["page_requirements"] = page_requirements
                
                if not extracted_text:
                    result["errors"].append("Failed to extract text from scanned PDF")
                    return result
            else:
                # Use standard text extraction for digital PDFs
                extracted_text, page_requirements = self._extract_text_from_digital_pdf(file_path)
                result["ocr_info"] = {"method": "direct_extraction", "confidence": 1.0}
                result["pages_processed"] = validation.get("pages", 0)
                result["page_requirements"] = page_requirements
            
            # Store extracted text for debugging
            result["debug_info"]["extracted_text_length"] = len(extracted_text)
            result["debug_info"]["extracted_text_preview"] = extracted_text[:500] + "..." if len(extracted_text) > 500 else extracted_text
            
            # Step 3: Determine document type
            document_type = self._determine_document_type(extracted_text)
            result["document_type"] = document_type
            
            # Step 4: Extract fields using pattern matching
            extracted_fields = self._extract_fields_with_patterns(extracted_text)
            result["debug_info"]["pattern_extracted_fields"] = extracted_fields
            
            # Step 5: Extract structured data and analyze with enhanced validation
            analysis_result = self._analyze_document_with_enhanced_validation(extracted_text, validation, extracted_fields, document_type, page_requirements)
            result["extracted_data"] = analysis_result["extracted_data"]
            result["confidence_score"] = analysis_result["confidence_score"]
            result["is_compliant"] = analysis_result["is_compliant"]
            result["requirements_met"] = analysis_result["requirements_met"]
            result["requirements_status"] = analysis_result["requirements_status"]
            result["field_status"] = analysis_result["field_status"]
            result["recommendations"] = analysis_result["recommendations"]
            result["debug_info"]["analysis_details"] = analysis_result.get("debug_info", {})
            result["page_requirements"] = analysis_result.get("page_requirements", {})
            
            result["success"] = True
            result["processing_time"] = time.time() - start_time
            
        except Exception as e:
            result["errors"].append(f"Processing error: {str(e)}")
            logger.error(f"Processing error: {e}")
        
        return result
    
    def _determine_document_type(self, text: str) -> str:
        """Determine type of document based on its content"""
        text_lower = text.lower()
        
        # Check for birth notification
        if any(keyword in text_lower for keyword in ["birth notification", "acknowledgement of birth", "form b1", "births and deaths registration"]):
            return "birth_notification"
        
        # Check for medical document
        if any(keyword in text_lower for keyword in ["diagnosis", "patient", "treatment", "medication", "hospital", "clinic"]):
            return "medical_document"
        
        # Check for insurance document
        if any(keyword in text_lower for keyword in ["insurance", "coverage", "benefit", "claim", "policy"]):
            return "insurance_document"
        
        # Default to general document
        return "general_document"
    
    def _validate_pdf(self, file_path: str) -> Dict[str, Any]:
        """Validate PDF with detailed information"""
        validation = {
            "is_valid": True,
            "is_scanned": False,
            "pages": 0,
            "file_size_mb": 0,
            "dpi": 0,
            "has_text": False,
            "has_images": False,
            "quality_score": 0,
            "issues": []
        }
        
        try:
            # Check file size
            file_size = os.path.getsize(file_path)
            validation["file_size_mb"] = file_size / (1024 * 1024)
            
            if validation["file_size_mb"] > self.max_file_size_mb:
                validation["is_valid"] = False
                validation["issues"].append(f"File too large: {validation['file_size_mb']:.2f}MB (max: {self.max_file_size_mb}MB)")
            
            # Quick check with PyMuPDF
            doc = fitz.open(file_path)
            validation["pages"] = len(doc)
            
            # Check first few pages for text and images
            pages_to_check = min(3, len(doc))
            total_text = 0
            has_images = False
            
            for page_num in range(pages_to_check):
                page = doc.load_page(page_num)
                
                # Check for text
                text = page.get_text()
                if text.strip():
                    validation["has_text"] = True
                    total_text += len(text)
                
                # Check for images
                image_list = page.get_images(full=True)
                if image_list:
                    has_images = True
            
            # Determine if it's likely a scanned PDF
            if has_images and not validation["has_text"]:
                validation["is_scanned"] = True
            elif has_images and total_text < 100:
                validation["is_scanned"] = True
            
            # Calculate quality score
            score = 100
            if validation["is_scanned"]:
                score -= 10
                
            if validation["file_size_mb"] > 20:
                score -= 10
                
            if not validation["has_text"] and not has_images:
                score -= 50
                
            validation["quality_score"] = max(0, score)
            
            doc.close()
            
        except Exception as e:
            validation["is_valid"] = False
            validation["issues"].append(f"PDF validation error: {str(e)}")
            logger.error(f"PDF validation error: {e}")
        
        return validation
    
    def _extract_text_from_digital_pdf(self, file_path: str) -> Tuple[str, Dict[str, Any]]:
        """Extract text from digital PDF with per-page requirement tracking"""
        text = ""
        page_requirements = {}
        
        try:
            with pdfplumber.open(file_path) as pdf:
                for page_num, page in enumerate(pdf.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"\n--- Page {page_num + 1} ---\n{page_text}\n"
                        
                        # Track requirements found on this page
                        page_requirements[page_num + 1] = self._track_page_requirements(page_text)
        except Exception as e:
            logger.error(f"Error extracting text from digital PDF: {e}")
        
        return text, page_requirements
    
    def _extract_text_from_scanned_pdf_advanced(self, file_path: str) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        """Extract text from scanned PDF with advanced OCR and region detection"""
        text = ""
        ocr_info = {
            "method": "advanced_ocr",
            "confidence": 0,
            "pages_processed": 0,
            "engines_used": [],
            "regions_detected": 0,
            "preprocessing_steps": []
        }
        page_requirements = {}
        
        try:
            # Open PDF with PyMuPDF
            doc = fitz.open(file_path)
            total_pages = len(doc)
            ocr_info["pages_processed"] = total_pages
            
            # Process all pages or limit based on configuration
            max_pages = total_pages if CONFIG["process_all_pages"] else min(5, total_pages)
            
            # Create a progress callback if enabled
            progress_callback = None
            if CONFIG["progress_tracking"]:
                def progress_callback(page_num, total_pages, page_text):
                    logger.info(f"Processed page {page_num+1}/{total_pages}")
            
            # Process pages in parallel for faster processing
            if CONFIG["fast_mode"] and total_pages > 1:
                # Process pages in parallel batches
                batch_size = CONFIG["page_batch_size"]
                page_texts = []
                
                with concurrent.futures.ThreadPoolExecutor(max_workers=CONFIG["max_workers"]) as executor:
                    # Create batches of pages
                    page_batches = [list(range(i, min(i + batch_size, max_pages))) 
                                   for i in range(0, max_pages, batch_size)]
                    
                    # Process each batch
                    for batch in page_batches:
                        batch_futures = []
                        for page_num in batch:
                            future = executor.submit(self._process_page, doc, page_num)
                            batch_futures.append((future, page_num))
                        
                        # Collect results from this batch
                        for future, page_num in batch_futures:
                            try:
                                page_text = future.result(timeout=30)  # 30 second timeout per page
                                if page_text:
                                    page_texts.append((page_num, page_text))
                                    if progress_callback:
                                        progress_callback(page_num, max_pages, page_text)
                            except Exception as e:
                                logger.error(f"Error processing page {page_num}: {e}")
                                page_texts.append((page_num, f"\n--- Page {page_num + 1} ---\nError processing page: {str(e)}\n"))
                
                # Sort pages by page number and combine text
                page_texts.sort(key=lambda x: x[0])
                for page_num, page_text in page_texts:
                    text += page_text
                    # Track requirements found on this page
                    page_requirements[page_num + 1] = self._track_page_requirements(page_text)
            else:
                # Process pages sequentially
                for page_num in range(max_pages):
                    page_text = self._process_page(doc, page_num)
                    if page_text:
                        text += page_text
                        # Track requirements found on this page
                        page_requirements[page_num + 1] = self._track_page_requirements(page_text)
                        if progress_callback:
                            progress_callback(page_num, max_pages, page_text)
            
            doc.close()
            
        except Exception as e:
            logger.error(f"Error extracting text from scanned PDF: {e}")
        
        return text, ocr_info, page_requirements
    
    def _track_page_requirements(self, page_text: str) -> Dict[str, Any]:
        """Track which requirements are found on a specific page"""
        page_requirements = {
            "patient_name": False,
            "patient_id": False,
            "diagnosis": False,
            "icd_codes": False,
            "physician_name": False,
            "service_date": False,
            "facility_name": False
        }
        
        # Check for each requirement in the page text
        for field_name in page_requirements:
            if field_name in self.field_patterns:
                for pattern in self.field_patterns[field_name]:
                    if re.search(pattern, page_text, re.IGNORECASE | re.MULTILINE):
                        page_requirements[field_name] = True
                        break
        
        return page_requirements
    
    def _process_page(self, doc, page_num: int) -> str:
        """Process a single page of the document"""
        try:
            page = doc.load_page(page_num)
            
            # Get page as image with optimized DPI
            pix = page.get_pixmap(dpi=200)  # Reduced DPI for memory efficiency
            img_data = pix.tobytes("png")
            
            # Convert to PIL Image
            image = Image.open(io.BytesIO(img_data))
            
            # Fast preprocessing if in fast mode
            if CONFIG["fast_mode"]:
                processed_image, preprocessing_steps = self._fast_preprocess_image(image)
            else:
                processed_image, preprocessing_steps = self._advanced_preprocess_image(image)
            
            # Detect text regions
            regions = self._detect_text_regions(processed_image)
            
            # Extract text from each region using best OCR engine
            page_text = f"\n--- Page {page_num + 1} ---\n"
            for i, region in enumerate(regions):
                region_text, engine, confidence = self._ocr_with_best_engine(region)
                page_text += f"\n--- Region {i+1} ({engine}) ---\n{region_text}\n"
            
            return page_text
            
        except Exception as e:
            logger.error(f"Error processing page {page_num}: {e}")
            return f"\n--- Page {page_num + 1} ---\nError processing page: {str(e)}\n"
    
    def _fast_preprocess_image(self, image: Image.Image) -> Tuple[Image.Image, List[str]]:
        """Fast image preprocessing for better OCR results"""
        steps = []
        
        # Convert to numpy array for OpenCV processing
        img_array = np.array(image)
        
        # Step 1: Convert to grayscale if needed
        if len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            steps.append("grayscale_conversion")
        
        # Step 2: Resize if image is too large to reduce memory usage
        if img_array.shape[0] > 1200 or img_array.shape[1] > 1200:
            # Calculate new size maintaining aspect ratio
            h, w = img_array.shape
            if h > w:
                new_h = 1200
                new_w = int(w * 1200 / h)
            else:
                new_w = 1200
                new_h = int(h * 1200 / w)
            
            img_array = cv2.resize(img_array, (new_w, new_h), interpolation=cv2.INTER_AREA)
            steps.append(f"resized_to_{new_w}x{new_h}")
        
        # Step 3: Apply adaptive thresholding
        img_array = cv2.adaptiveThreshold(
            img_array, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        steps.append("adaptive_thresholding")
        
        # Convert back to PIL Image
        return Image.fromarray(img_array), steps
    
    def _advanced_preprocess_image(self, image: Image.Image) -> Tuple[Image.Image, List[str]]:
        """Advanced image preprocessing for better OCR results"""
        steps = []
        
        # Convert to numpy array for OpenCV processing
        img_array = np.array(image)
        
        # Step 1: Convert to grayscale if needed
        if len(img_array.shape) == 3:
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            steps.append("grayscale_conversion")
        
        # Step 2: Resize if image is too large to reduce memory usage
        if img_array.shape[0] > 1500 or img_array.shape[1] > 1500:
            # Calculate new size maintaining aspect ratio
            h, w = img_array.shape
            if h > w:
                new_h = 1500
                new_w = int(w * 1500 / h)
            else:
                new_w = 1500
                new_h = int(h * 1500 / w)
            
            img_array = cv2.resize(img_array, (new_w, new_h), interpolation=cv2.INTER_AREA)
            steps.append(f"resized_to_{new_w}x{new_h}")
        
        # Step 3: Denoise
        img_array = cv2.fastNlMeansDenoising(img_array, None, 10, 7, 21)
        steps.append("denoising")
        
        # Step 4: Enhance contrast using CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_array = clahe.apply(img_array)
        steps.append("contrast_enhancement")
        
        # Step 5: Deskew if needed
        angle = self._get_skew_angle(img_array)
        if angle:
            img_array = self._rotate_image(img_array, angle)
            steps.append(f"deskewing_{angle}deg")
        
        # Step 6: Apply adaptive thresholding
        img_array = cv2.adaptiveThreshold(
            img_array, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, 11, 2
        )
        steps.append("adaptive_thresholding")
        
        # Step 7: Remove small noise
        kernel = np.ones((1, 1), np.uint8)
        img_array = cv2.morphologyEx(img_array, cv2.MORPH_CLOSE, kernel)
        img_array = cv2.morphologyEx(img_array, cv2.MORPH_OPEN, kernel)
        steps.append("morphological_operations")
        
        # Convert back to PIL Image
        return Image.fromarray(img_array), steps
    
    def _get_skew_angle(self, img_array: np.ndarray) -> float:
        """Detect skew angle in image"""
        # Edge detection
        edges = cv2.Canny(img_array, 50, 150, apertureSize=3)
        
        # Hough line transform
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
        
        if lines is None:
            return 0
        
        # Calculate angles
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if abs(angle) < 45:  # Only consider angles less than 45 degrees
                angles.append(angle)
        
        if not angles:
            return 0
        
        # Return median angle
        return np.median(angles)
    
    def _rotate_image(self, img_array: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by given angle"""
        height, width = img_array.shape
        center = (width // 2, height // 2)
        
        # Calculate rotation matrix
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Calculate new dimensions
        cos_angle = np.abs(rotation_matrix[0, 0])
        sin_angle = np.abs(rotation_matrix[0, 1])
        new_width = int((height * sin_angle) + (width * cos_angle))
        new_height = int((height * cos_angle) + (width * sin_angle))
        
        # Adjust rotation matrix for new dimensions
        rotation_matrix[0, 2] += (new_width / 2) - center[0]
        rotation_matrix[1, 2] += (new_height / 2) - center[1]
        
        # Rotate image
        return cv2.warpAffine(img_array, rotation_matrix, (new_width, new_height), borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    
    def _detect_text_regions(self, image: Image.Image) -> List[Image.Image]:
        """Detect text regions in image using OpenCV"""
        # Convert to numpy array
        img_array = np.array(image)
        
        # Use morphological operations to detect text blocks
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        dilated = cv2.dilate(img_array, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        
        # Sort contours by size
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        
        # Extract regions
        regions = []
        for contour in contours[:10]:  # Limit to top 10 regions
            x, y, w, h = cv2.boundingRect(contour)
            
            # Skip very small regions
            if w < 50 or h < 20:
                continue
                
            # Extract region with some padding
            padding = 10
            x_start = max(0, x - padding)
            y_start = max(0, y - padding)
            x_end = min(img_array.shape[1], x + w + padding)
            y_end = min(img_array.shape[0], y + h + padding)
            
            region = image.crop((x_start, y_start, x_end, y_end))
            regions.append(region)
        
        # If no regions detected, use the whole image
        if not regions:
            regions.append(image)
        
        return regions
    
    def _ocr_with_best_engine(self, image: Image.Image) -> Tuple[str, str, float]:
        """Try OCR engines in order of preference and return best result"""
        results = []
        
        # Use only the configured OCR engines for speed
        engines_to_try = CONFIG["ocr_engines_to_use"]
        
        # Try all available OCR engines
        for engine_name in engines_to_try:
            if engine_name in self.ocr_engines:
                try:
                    engine_func = self.ocr_engines[engine_name]
                    text, confidence = engine_func(image)
                    if text and len(text.strip()) > 10:  # Only consider meaningful results
                        results.append((text, engine_name, confidence))
                except Exception as e:
                    logger.warning(f"{engine_name} OCR failed: {e}")
        
        # If no results, return empty text
        if not results:
            return "", "none", 0.0
        
        # Sort by confidence and return best result
        results.sort(key=lambda x: x[2], reverse=True)
        return results[0]
    
    def _ocr_with_tesseract(self, image: Image.Image) -> Tuple[str, float]:
        """OCR with Tesseract"""
        try:
            tesseract_config = "--psm 6"
            tesseract_result = pytesseract.image_to_string(
                image, config=tesseract_config
            )
            
            # Get confidence data
            data = pytesseract.image_to_data(image, output_type=Output.DICT, config=tesseract_config)
            confidences = [int(c) for c in data['conf'] if int(c) > 0]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            return tesseract_result, avg_confidence / 100.0
        except Exception as e:
            logger.warning(f"Tesseract OCR failed: {e}")
            return "", 0.0
    
    def _ocr_with_easyocr(self, image: Image.Image) -> Tuple[str, float]:
        """OCR with EasyOCR - Memory-optimized version"""
        try:
            # Convert PIL image to numpy array with memory optimization
            img_array = np.array(image)
            
            # Check if image is too large and resize if needed
            if img_array.shape[0] > 1000 or img_array.shape[1] > 1000:
                h, w = img_array.shape
                if h > w:
                    new_h = 1000
                    new_w = int(w * 1000 / h)
                else:
                    new_w = 1000
                    new_h = int(h * 1000 / w)
                
                img_array = cv2.resize(img_array, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            # Use readtext method with memory optimization
            easyocr_result = easyocr_reader.readtext(
                img_array, 
                detail=0,  # Faster mode with less detail
                paragraph=False,  # Disable paragraph detection
                width_ths=0.9,  # Width threshold for line detection
                height_ths=0.9,  # Height threshold for line detection
                x_ths=0.9,  # X threshold for line detection
                y_ths=0.9,  # Y threshold for line detection
                mag_ratio=1.5  # Magnification ratio
            )
            
            easyocr_text = " ".join([item[1] for item in easyocr_result])
            
            if easyocr_result:
                easyocr_confidence = np.mean([item[2] for item in easyocr_result])
                return easyocr_text, easyocr_confidence
            return "", 0.0
        except Exception as e:
            logger.warning(f"EasyOCR failed: {e}")
            return "", 0.0
    
    def _ocr_with_openai_vision(self, image: Image.Image) -> Tuple[str, float]:
        """OCR with OpenAI Vision"""
        try:
            buffered = io.BytesIO()
            image.save(buffered, format="JPEG")
            img_str = base64.b64encode(buffered.getvalue()).decode()
            
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "Extract all text from this document image. Format output clearly, preserving the structure of the document. Pay special attention to form fields, checkboxes, and any filled-in information."
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{img_str}"
                                }
                            }
                        ]
                    }
                ],
                max_tokens=1500,
                temperature=0.1
            )
            
            openai_text = response.choices[0].message.content
            return openai_text, 0.9
        except Exception as e:
            logger.warning(f"OpenAI Vision failed: {e}")
            return "", 0.0
    
    def _ocr_with_paddleocr(self, image: Image.Image) -> Tuple[str, float]:
        """OCR with PaddleOCR"""
        if not paddleocr_reader:
            return "", 0.0
            
        try:
            result = paddleocr_reader.ocr(np.array(image), cls=True)
            
            # Extract text and calculate confidence
            texts = []
            confidences = []
            
            for line in result:
                for word_info in line:
                    texts.append(word_info[1][0])
                    confidences.append(word_info[1][1])
            
            text = " ".join(texts)
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            
            return text, avg_confidence
        except Exception as e:
            logger.warning(f"PaddleOCR failed: {e}")
            return "", 0.0
    
    def _ocr_with_trocr(self, image: Image.Image) -> Tuple[str, float]:
        """OCR with TrOCR"""
        if not trocr_processor or not trocr_model:
            return "", 0.0
            
        try:
            # Convert PIL to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Process with TrOCR
            pixel_values = trocr_processor(images=image, return_tensors="pt").pixel_values
            generated_ids = trocr_model.generate(pixel_values)
            text = trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            return text, 0.85  # TrOCR doesn't provide confidence, use a default
        except Exception as e:
            logger.warning(f"TrOCR failed: {e}")
            return "", 0.0
    
    def _extract_fields_with_patterns(self, text: str) -> Dict[str, Any]:
        """Extract fields using regex patterns"""
        extracted_fields = {}
        
        for field_name, patterns in self.field_patterns.items():
            for pattern in patterns:
                matches = re.findall(pattern, text, re.IGNORECASE | re.MULTILINE)
                if matches:
                    # Take the first match and clean it up
                    if isinstance(matches[0], tuple):
                        # Handle patterns with multiple capture groups
                        value = " ".join([str(m).strip() for m in matches[0] if str(m).strip()])
                    else:
                        value = matches[0].strip()
                    
                    # Remove extra whitespace
                    value = re.sub(r'\s+', ' ', value)
                    # Remove trailing punctuation
                    value = re.sub(r'[,\.\:]+$', '', value)
                    
                    # Store the field if it's not empty
                    if value and value.lower() not in ['n/a', 'not specified', 'none', 'null']:
                        extracted_fields[field_name] = value
                        break  # Stop after finding the first match
        
        return extracted_fields
    
    def _analyze_document_with_enhanced_validation(self, text: str, validation: Dict[str, Any], pattern_fields: Dict[str, Any], document_type: str, page_requirements: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze document with enhanced validation logic and field extraction"""
        result = {
            "extracted_data": {},
            "confidence_score": 0,
            "is_compliant": False,
            "requirements_met": False,
            "requirements_status": {},
            "field_status": {},
            "recommendations": [],
            "debug_info": {},
            "page_requirements": page_requirements
        }
        
        try:
            # First, check if we have any meaningful text
            if len(text.strip()) < 20:
                result["confidence_score"] = 50  # Set to minimum score of 50%
                result["is_compliant"] = False
                result["recommendations"].append("Very little or no text could be extracted from document")
                result["debug_info"]["text_extraction_issue"] = "Insufficient text extracted"
                return result
            
            # Start with pattern-extracted fields
            extracted_data = pattern_fields.copy()
            
            # Define required fields based on document type
            if document_type == "birth_notification":
                required_fields = [
                    "patient_name",  # First name + Other name
                    "date_of_birth",  # Day + Month + Year
                    "gender",  # Male/Female
                    "patient_id"  # Serial No.
                ]
                optional_fields = [
                    "father_name",
                    "mother_name",
                    "place_of_birth",
                    "type_of_birth",
                    "nature_of_birth"
                ]
            else:
                # Default medical document fields - updated with new required fields
                required_fields = [
                    "patient_name",
                    "patient_id",
                    "diagnosis",
                    "service_date",
                    "physician_name",
                    "icd_codes"  # New required field
                ]
                optional_fields = [
                    "facility_name",
                    "total_cost"
                ]
            
            # Initialize field status tracking
            field_status = {}
            
            # Check required fields and update field status
            for field in required_fields:
                field_found = field in extracted_data and extracted_data[field]
                field_status[field] = {
                    "present": field_found,
                    "value": extracted_data[field] if field_found else None,
                    "critical": field in self.critical_fields,
                    "score": self.critical_fields.get(field, 0) if field_found else 0
                }
            
            # Check optional fields and update field status
            for field in optional_fields:
                field_found = field in extracted_data and extracted_data[field]
                field_status[field] = {
                    "present": field_found,
                    "value": extracted_data[field] if field_found else None,
                    "critical": field in self.critical_fields,
                    "score": self.critical_fields.get(field, 0) if field_found else 0
                }
            
            # Update field status in result
            result["field_status"] = field_status
            
            # Calculate confidence score based on critical fields with specific thresholds
            confidence_score = 50  # Start with minimum score of 50%
            
            # Check for patient name (60% threshold)
            if field_status.get("patient_name", {}).get("present", False):
                # Additional validation for patient name quality
                patient_name = field_status["patient_name"]["value"]
                if patient_name and len(patient_name) > 1 and patient_name.lower() not in ['n/a', 'not specified', 'none', 'null']:
                    confidence_score = max(confidence_score, 60)
                else:
                    result["recommendations"].append("Patient name appears to be a placeholder or invalid value")
            
            # Check for patient ID (75% threshold)
            if field_status.get("patient_id", {}).get("present", False):
                # Additional validation for patient ID quality
                patient_id = field_status["patient_id"]["value"]
                if patient_id and len(patient_id) > 1 and patient_id.lower() not in ['n/a', 'not specified', 'none', 'null']:
                    confidence_score = max(confidence_score, 75)
                else:
                    result["recommendations"].append("Patient ID appears to be a placeholder or invalid value")
            
            # Check for diagnosis (80% threshold) - only for medical documents
            if document_type != "birth_notification" and field_status.get("diagnosis", {}).get("present", False):
                # Additional validation for diagnosis quality
                diagnosis = field_status["diagnosis"]["value"]
                if diagnosis and len(diagnosis) > 3 and diagnosis.lower() not in ['n/a', 'not specified', 'none', 'null']:
                    confidence_score = max(confidence_score, 80)
                else:
                    result["recommendations"].append("Diagnosis appears to be a placeholder or invalid value")
            
            # Check for ICD codes (add 5%)
            if document_type != "birth_notification" and field_status.get("icd_codes", {}).get("present", False):
                # Additional validation for ICD codes quality
                icd_codes = field_status["icd_codes"]["value"]
                if icd_codes and len(icd_codes) > 1 and icd_codes.lower() not in ['n/a', 'not specified', 'none', 'null']:
                    confidence_score = min(confidence_score + 5, 100)  # Add 5% but cap at 100
                else:
                    result["recommendations"].append("ICD codes appear to be a placeholder or invalid value")
            
            # Check for physician name (add 5%)
            if document_type != "birth_notification" and field_status.get("physician_name", {}).get("present", False):
                # Additional validation for physician name quality
                physician_name = field_status["physician_name"]["value"]
                if physician_name and len(physician_name) > 1 and physician_name.lower() not in ['n/a', 'not specified', 'none', 'null']:
                    confidence_score = min(confidence_score + 5, 100)  # Add 5% but cap at 100
                else:
                    result["recommendations"].append("Physician name appears to be a placeholder or invalid value")
            
            # Check for service date (add 5%)
            if document_type != "birth_notification" and field_status.get("service_date", {}).get("present", False):
                # Additional validation for service date quality
                service_date = field_status["service_date"]["value"]
                if service_date and len(service_date) > 1 and service_date.lower() not in ['n/a', 'not specified', 'none', 'null']:
                    confidence_score = min(confidence_score + 5, 100)  # Add 5% but cap at 100
                else:
                    result["recommendations"].append("Service date appears to be a placeholder or invalid value")
            
            # Check for other qualifications (90% threshold)
            other_fields_present = False
            
            if document_type == "birth_notification":
                # For birth notifications, check for date_of_birth and gender
                if field_status.get("date_of_birth", {}).get("present", False) and field_status.get("gender", {}).get("present", False):
                    other_fields_present = True
            else:
                # For medical documents, check for facility_name
                other_fields_present = field_status.get("facility_name", {}).get("present", False)
            
            if other_fields_present:
                confidence_score = max(confidence_score, 90)
            
            # Check for complete compliance (100% threshold)
            all_required_present = all([
                field_status.get(field, {}).get("present", False) for field in required_fields
            ])
            
            if all_required_present:
                confidence_score = 100
            
            # Add quality score adjustment (max 5 points)
            quality_score = validation.get("quality_score", 0)
            confidence_score += min(quality_score / 20, 5)  # Max 5 points for quality
            
            # Ensure confidence score doesn't exceed 100 or go below 50
            confidence_score = max(50, min(confidence_score, 100))
            
            result["confidence_score"] = confidence_score
            
            # Determine if document is compliant (score >= 75)
            result["is_compliant"] = confidence_score >= 75
            
            # Prepare prompt for comprehensive analysis with enhanced validation
            prompt = f"""
            Analyze this document for compliance and extract structured information.
            
            DOCUMENT TYPE: {document_type}
            DOCUMENT TEXT:
            {text[:3000]}  # Limit text length to avoid token limits
            
            DOCUMENT TYPE: {"Scanned PDF" if validation["is_scanned"] else "Digital PDF"}
            QUALITY SCORE: {validation["quality_score"]}/100
            TEXT LENGTH: {len(text)} characters
            
            PATTERN-EXTRACTED FIELDS:
            {json.dumps(pattern_fields, indent=2)}
            
            TASKS:
            1. Extract the following information (use null if not found):
               - patient_name
               - patient_id
               - sha_membership_number
               - date_of_birth
               - gender
               - facility_name
               - facility_id
               - physician_name
               - diagnosis
               - icd_codes
               - service_dates
               - service_tariff_codes
               - service_cost
               - total_cost
               - benefit_package
               - authorization_code
            
            2. Pay special attention to these critical fields:
               - patient_name: Must be a valid name (not "Not specified" or "N/A")
               - patient_id: Must be a valid ID number (not "N/A")
               - diagnosis: Must contain actual diagnosis information (not "Not specified")
               - icd_codes: Must contain valid ICD-11 codes (not "N/A")
               - physician_name: Must be a valid physician name (not "N/A")
               - service_date: Must be a valid date (not "N/A")
            
            3. If the pattern-extracted fields are valid, use them. Otherwise, extract from the text.
            
            4. Determine if the document is compliant (score >= 75)
            
            5. Provide specific recommendations for improvement
            
            Return the result as JSON with this structure:
            {{
                "extracted_data": {{
                    "patient_name": "...",
                    "patient_id": "...",
                    // ... other fields
                }},
                "confidence_score": {confidence_score},
                "is_compliant": {confidence_score >= 75},
                "recommendations": ["...", "..."],
                "debug_info": {{
                    "fields_found": {sum(1 for field in field_status if field_status[field]["present"])},
                    "total_fields": {len(field_status)},
                    "final_score": {confidence_score},
                    "pattern_fields_used": {len(pattern_fields)},
                    "llm_fields_extracted": 0
                }}
            }}
            """
            
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": f"You are a compliance expert for {document_type} documents. Analyze documents and provide structured JSON output with accurate scoring based on the provided formula. Pay special attention to patient name, patient ID, diagnosis, ICD codes, physician name, and service date fields - ensure they contain actual values and not placeholders."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=2000
            )
            
            analysis = json.loads(response.choices[0].message.content)
            
            # Merge pattern-extracted fields with LLM-extracted fields
            # Give priority to pattern-extracted fields for critical fields
            critical_fields = ['patient_name', 'patient_id', 'diagnosis', 'icd_codes', 'physician_name', 'service_date']
            for field in critical_fields:
                if field in pattern_fields and field in analysis.get("extracted_data", {}):
                    # Use pattern-extracted value if it's not a placeholder
                    pattern_value = pattern_fields[field].lower()
                    llm_value = analysis["extracted_data"][field].lower() if analysis["extracted_data"][field] else ""
                    
                    if (pattern_value not in ['n/a', 'not specified', 'none', 'null'] and 
                        llm_value in ['n/a', 'not specified', 'none', 'null']):
                        analysis["extracted_data"][field] = pattern_fields[field]
            
            result = analysis
            
            # Update field status in result
            result["field_status"] = field_status
            
            # Enhanced scoring for birth notifications
            if document_type == "birth_notification":
                # Check if all required fields are present
                requirements_status = {}
                all_requirements_met = True
                
                for field in required_fields:
                    if field in result["extracted_data"] and result["extracted_data"][field]:
                        requirements_status[field] = {"found": True, "value": result["extracted_data"][field]}
                    else:
                        requirements_status[field] = {"found": False, "value": None}
                        all_requirements_met = False
                
                # Update requirements status
                result["requirements_status"] = requirements_status
                result["requirements_met"] = all_requirements_met
                
                # Adjust score for birth notifications
                if all_requirements_met:
                    result["confidence_score"] = max(result["confidence_score"], 85)
                    result["is_compliant"] = True
                    result["recommendations"].append("All required fields for birth notification are present.")
                else:
                    missing_fields = [field for field, status in requirements_status.items() if not status["found"]]
                    result["recommendations"].append(f"Missing required fields for birth notification: {', '.join(missing_fields)}")
            else:
                # For medical documents, check if all required fields are present
                requirements_status = {}
                all_requirements_met = True
                
                for field in required_fields:
                    if field in result["extracted_data"] and result["extracted_data"][field]:
                        requirements_status[field] = {"found": True, "value": result["extracted_data"][field]}
                    else:
                        requirements_status[field] = {"found": False, "value": None}
                        all_requirements_met = False
                
                # Update requirements status
                result["requirements_status"] = requirements_status
                result["requirements_met"] = all_requirements_met
                
                # Adjust score for medical documents
                if all_requirements_met:
                    result["confidence_score"] = max(result["confidence_score"], 85)
                    result["is_compliant"] = True
                    result["recommendations"].append("All required fields for medical document are present.")
                else:
                    missing_fields = [field for field, status in requirements_status.items() if not status["found"]]
                    result["recommendations"].append(f"Missing required fields for medical document: {', '.join(missing_fields)}")
            
            # Create detailed missing requirements per page
            missing_requirements_per_page = {}
            for page_num, requirements in page_requirements.items():
                missing = []
                for field, found in requirements.items():
                    if not found and field in required_fields:
                        missing.append(field)
                if missing:
                    missing_requirements_per_page[page_num] = missing
            
            # Add missing requirements information to the result
            if missing_requirements_per_page:
                result["missing_requirements_per_page"] = missing_requirements_per_page
                result["recommendations"].append("Some pages are missing required fields. See missing_requirements_per_page for details.")
            
            # Additional validation to ensure reasonable scoring
            if result["confidence_score"] < 50:
                # Ensure score never goes below 50%
                result["confidence_score"] = 50
                result["recommendations"].append("Document has significant compliance issues but minimum score applied.")
            
            # Check for critical fields with placeholder values
            for field in critical_fields:
                if field in result.get("extracted_data", {}):
                    value = result["extracted_data"][field]
                    if value and value.lower() in ['n/a', 'not specified', 'none', 'null']:
                        result["recommendations"].append(f"Critical field '{field}' contains placeholder value instead of actual information.")
            
        except Exception as e:
            logger.error(f"Error analyzing document: {e}")
            result["recommendations"].append(f"Analysis error: {str(e)}")
            result["debug_info"]["analysis_error"] = str(e)
            # Ensure minimum score even in case of error
            result["confidence_score"] = 50
        
        return result

# --------------------------------------------------------------------
# Scanner Integration Functions
# --------------------------------------------------------------------
def initialize_scanner():
    """Initialize Brother ADS-4900W scanner"""
    try:
        # Check if scanner is available
        if SCANNER_INTERFACE == "twain":
            # For Windows with TWAIN
            import twain
            sm = twain.SourceManager(0)
            scanners = sm.ListSources()
            if not scanners:
                raise Exception("No TWAIN scanners found")
            
            # Find Brother ADS-4900W
            scanner_name = None
            for scanner in scanners:
                if "ADS-4900W" in scanner:
                    scanner_name = scanner
                    break
            
            if not scanner_name:
                print(f"Brother ADS-4900W not found, using first available scanner: {scanners[0]}")
                scanner_name = scanners[0]
            
            return {"interface": "twain", "name": scanner_name}
            
        elif SCANNER_INTERFACE == "sane":
            # For Linux with SANE
            result = subprocess.run(["scanimage", "-L"], capture_output=True, text=True)
            if result.returncode != 0:
                raise Exception("Failed to list SANE scanners")
            
            # Parse scanner list
            scanners = []
            for line in result.stdout.split('\n'):
                if line.startswith('device'):
                    scanners.append(line.split('`')[1].split("'")[0])
            
            if not scanners:
                raise Exception("No SANE scanners found")
            
            # Find Brother ADS-4900W
            scanner_name = None
            for scanner in scanners:
                if "ADS-4900W" in scanner:
                    scanner_name = scanner
                    break
            
            if not scanner_name:
                print(f"Brother ADS-4900W not found, using first available scanner: {scanners[0]}")
                scanner_name = scanners[0]
            
            return {"interface": "sane", "name": scanner_name}
            
        else:
            raise Exception(f"Unsupported scanner interface: {SCANNER_INTERFACE}")
            
    except Exception as e:
        print(f"Error initializing scanner: {e}")
        return None

def scan_document(scanner_info, settings=None):
    """Scan a document using the Brother ADS-4900W scanner"""
    if not scanner_info:
        raise Exception("Scanner not initialized")
    
    # Use default settings if none provided
    if not settings:
        settings = SCANNER_SETTINGS
    
    # Generate unique filename
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    unique_id = str(uuid.uuid4())[:8]
    filename = f"scan_{timestamp}_{unique_id}.pdf"
    filepath = os.path.join(SCANS_DIR, filename)
    
    try:
        if scanner_info["interface"] == "twain":
            # For Windows with TWAIN
            import twain
            sm = twain.SourceManager(0)
            sd = sm.OpenSource(scanner_info["name"])
            
            # Configure scanner
            sd.SetCapability(twain.ICAP_XRESOLUTION, twain.TWTY_FIX32, settings["resolution"])
            sd.SetCapability(twain.ICAP_YRESOLUTION, twain.TWTY_FIX32, settings["resolution"])
            
            if settings["color_mode"] == "color":
                sd.SetCapability(twain.ICAP_PIXELTYPE, twain.TWTY_UINT16, twain.TWPT_RGB)
            elif settings["color_mode"] == "grayscale":
                sd.SetCapability(twain.ICAP_PIXELTYPE, twain.TWTY_UINT16, twain.TWPT_GRAY)
            else:  # black_white
                sd.SetCapability(twain.ICAP_PIXELTYPE, twain.TWTY_UINT16, twain.TWPT_BW)
            
            # Set duplex mode if supported
            if settings["duplex"]:
                try:
                    sd.SetCapability(twain.ICAP_DUPLEX, twain.TWTY_BOOL, True)
                except:
                    print("Duplex mode not supported or failed to set")
            
            # Scan the document
            sd.RequestAcquire(0, 0)
            rv = sd.XferImageNatively()
            if rv[0] == twain.TWRC_XFERDONE:
                img = twain.DIBToBitmap(rv[1])
                img.SaveFile(filepath)
                twain.GlobalHandleFree(rv[1])
            else:
                raise Exception("Failed to transfer image from scanner")
            
            sd.CloseSource()
            sm.DestroySourceManager()
            
        elif scanner_info["interface"] == "sane":
            # For Linux with SANE
            cmd = [
                "scanimage",
                "--device-name", scanner_info["name"],
                "--resolution", str(settings["resolution"]),
                "--format", "pdf",
                "--output-file", filepath
            ]
            
            # Add color mode
            if settings["color_mode"] == "color":
                cmd.extend(["--mode", "Color"])
            elif settings["color_mode"] == "grayscale":
                cmd.extend(["--mode", "Gray"])
            else:  # black_white
                cmd.extend(["--mode", "Lineart"])
            
            # Add duplex mode
            if settings["duplex"]:
                cmd.append("--duplex")
            
            # Add other settings
            if settings["auto_crop"]:
                cmd.extend(["--batch-prompt"])
            
            # Run the scan command
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                raise Exception(f"Scanner error: {result.stderr}")
        
        # Verify the file was created
        if not os.path.exists(filepath):
            raise Exception("Scan completed but no file was created")
        
        return filepath
        
    except Exception as e:
        print(f"Error scanning document: {e}")
        # Clean up any partial files
        if os.path.exists(filepath):
            os.remove(filepath)
        raise e

# --------------------------------------------------------------------
# SHA Requirements Definition
# --------------------------------------------------------------------
SHA_REQUIREMENTS = {
    "domain": "Kenya Social Health Insurance (SHA) Compliance",
    "description": (
        "Defines mandatory structural, semantic, and regulatory requirements for "
        "processing clinical documents under Kenya's Social Health Insurance Act, 2023. "
        "Ensures compliance with SHA regulations, benefit packages, and clinical coding standards."
    ),
    
    # Legal Framework References
    "legal_framework": {
        "primary_act": "Social Health Insurance Act, 2023",
        "regulations": "Social Health Insurance (General) Regulations, 2024",
        "implementation_body": "Social Health Authority (SHA)",
        "transitional_provisions": "Social Health Insurance Bill & Transitional Provisions"
    },
    
    # Required Patient Identification Fields
    "required_fields": [
        # Patient Identity (SHA Registration)
        "patient_name",
        "patient_id",  # SHA number
        "national_id_number",
        "date_of_birth",
        "sex",
        
        # SHA Membership Details
        "sha_membership_number",
        "benefit_package",  # Primary, Secondary, Tertiary
        "contribution_status",  # Active, Inactive, Exempted
        "dependents_information",
        
        # Clinical Content
        "diagnosis",
        "icd_codes",  # ICD-10 or ICD-11 as per SHA guidelines
        "treatment_plan",
        "clinical_notes",
        "medications",
        "allergies",
        "service_dates",
        
        # Facility + Provider
        "facility_id",  # FID from Health Facilities Registry
        "facility_name",
        "facility_level",  # L1-L6 as per Kenya health system
        "physician_name",
        "physician_id",
        "department",
        "signature_or_stamp",
        
        # SHA Service Details
        "service_level",  # Outpatient, Inpatient, etc.
        "service_tariff_code",  # SHA/PFMS intervention codes
        "service_cost",
        "pre_authorization_code",  # If applicable
        
        # Billing + Administrative
        "service_costs",
        "total_cost",
        "insurance_provider",
        "insurance_number",
        "authorization_code",
        
        # Document Metadata
        "submission_date",
        "document_type",
        "document_version",
        "page_number",
        "total_pages",
        
        # Compliance + Declarations
        "patient_consent",
        "physician_declaration",
        "facility_declaration",
        "medical_necessity_justification"
    ],
    
    # Validation Rules
    "validation_rules": {
        "patient_name": "Must be non-empty, alphabetic, and consistent with SHA registration",
        "patient_id": "Must match SHA number format as per Social Health Insurance Act, 2023",
        "sha_membership_number": "Must be valid SHA membership number",
        "date_of_birth": "Must be a valid past date and cannot be after any service_dates",
        "benefit_package": "Must be one of: Primary, Secondary, Tertiary as per SHA Benefit Package",
        "facility_id": "Must match FID from Kenya Health Facilities Registry",
        "facility_level": "Must be L1-L6 as per Kenya health system structure",
        "diagnosis": "Must contain at least one diagnosis description if present in the source text",
        "icd_codes": "Each ICD-10/ICD-11 code must match WHO coding standards",
        "service_dates": "Must contain at least one valid date; should be chronological",
        "service_tariff_code": "Must match SHA/PFMS intervention codes for the service provided",
        "service_cost": "Must align with SHA tariff structure for the benefit package",
        "total_cost": "Sum of all service_costs; must be numeric and >= 0",
        "submission_date": "Must be a valid date not earlier than earliest service_date and within 7 days of discharge",
        "signature_or_stamp": "Required for document authenticity as per SHA regulations",
        "medical_necessity_justification": "Required for certain services as per SHA benefit package"
    },
    
    # OCR Requirements
    "ocr_requirements": {
        "minimum_dpi": 300,
        "supported_formats": ["jpeg", "jpg", "png", "tiff", "pdf"],
        "handwriting_support": True,
        "fallback_engines": ["tesseract", "easyocr", "openai_vision", "paddleocr", "trocr"],
        "confidence_threshold": 0.40,
        "image_preprocessing": [
            "grayscale_normalization",
            "noise_reduction",
            "adaptive_thresholding",
            "deskew",
            "contrast_enhancement",
            "morphological_operations",
            "region_detection"
        ],
    },
    
    # LLM Extraction Requirements
    "llm_requirements": {
        "temperature": 0.0,
        "hallucination_prevention": [
            "Do not invent or guess clinical data that is not present in the OCR text.",
            "Do not create SHA codes or benefit package information that does not appear in the OCR text.",
            "For each field, rely solely on the OCR text provided.",
            "Cross-reference with Kenya's SHA Act and Benefit Package when validating information."
        ],
        "output_format": "strict_json",
        "fallback_mode": "extraction_only_no_inference",
    },
    
    # Error Handling, Retries & Fallbacks
    "error_handling": {
        "ocr_failure": "Retry with enhanced preprocessing; escalate to manual review after 2 failures.",
        "llm_extraction_failure": "Retry with same OCR text and lower temperature; if still failing, flag document for manual extraction.",
        "missing_required_fields": (
            "Flag document as incomplete; return list of missing fields with reasons "
            "and confidence information for fields that were low-confidence."
        ),
        "low_confidence_data": "Tag field with confidence metadata and include in manual review queue.",
        "date_conflicts": (
            "If service_dates and submission_date conflict (e.g., submission before service), "
            "raise validation error and require manual resolution."
        ),
        "tariff_mismatch": (
            "If service cost does not align with SHA tariff for the benefit package, "
            "flag for review and possible adjustment."
        )
    },
    
    # Audit & Traceability
    "audit": {
        "retain_raw_ocr_text": True,
        "retain_preprocessed_image": True,
        "record_llm_prompt_and_response": True,
        "record_ocr_confidence_scores": True,
        "tracking_id_format": "UUIDv4",
        "sha_compliance_reference": "Social Health Insurance Act, 2023",
        "benefit_package_reference": "SHA Benefit Package Summary"
    },
    
    # SHA Benefit Package Specifics
    "benefit_packages": {
        "primary": {
            "description": "Basic healthcare services at primary level facilities",
            "facilities": "L1-L3 (Dispensaries, Health Centers, Sub-county Hospitals)",
            "services": ["Outpatient services", "Maternity services", "Health promotion", "Preventive care"],
            "coverage_percentage": 90
        },
        "secondary": {
            "description": "Specialized healthcare services at secondary level facilities",
            "facilities": "L4-L5 (County Referral Hospitals)",
            "services": ["Inpatient services", "Specialized outpatient", "Diagnostic services", "Emergency care"],
            "coverage_percentage": 85
        },
        "tertiary": {
            "description": "Advanced healthcare services at tertiary level facilities",
            "facilities": "L6 (National Referral Hospitals)",
            "services": ["Specialized surgeries", "Advanced diagnostics", "Complex treatments", "Rehabilitation"],
            "coverage_percentage": 80
        }
    },
    
    # Clinical Coding Standards
    "coding_standards": {
        "primary_system": "ICD-10",
        "transition_system": "ICD-11",
        "procedure_coding": "ICD-10-PCS / ICD-11-PCS",
        "reference": "WHO International Classification of Diseases",
        "kenya_specific_guidelines": "Kenya Ministry of Health Clinical Guidelines"
    },
    
    # Timeliness Requirements
    "timeliness": {
        "claim_submission": "Within 7 days of patient discharge",
        "pre_authorization": "Before service delivery for specialized procedures",
        "appeal_window": "30 days from claim determination",
        "documentation_retention": "Minimum 5 years"
    }
}

# Initialize services
enhanced_processor = EnhancedPDFProcessor()
scanner_info = None

# Document history management with 24-hour retention
def save_document_to_history(filename, original_filename, file_path, analysis_result):
    """Save document information to history database with 24-hour retention"""
    try:
        # Create directory if it doesn't exist
        history_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'history')
        os.makedirs(history_dir, exist_ok=True)
        
        # Create a simple JSON file to store history
        history_file = os.path.join(history_dir, 'document_history.json')
        
        # Load existing history
        history = []
        if os.path.exists(history_file):
            try:
                with open(history_file, 'r') as f:
                    history = json.load(f)
            except:
                history = []
        
        # Clean up old documents (older than 24 hours)
        current_time = datetime.now()
        cleaned_history = []
        for doc in history:
            try:
                doc_time = datetime.fromisoformat(doc.get('upload_date', ''))
                # Keep document if it's less than 24 hours old
                if current_time - doc_time < timedelta(hours=24):
                    cleaned_history.append(doc)
            except:
                # If date parsing fails, keep document
                cleaned_history.append(doc)
        
        history = cleaned_history
        
        # Create new document entry
        document_entry = {
            'id': len(history) + 1,
            'filename': filename,
            'original_filename': original_filename,
            'upload_date': datetime.now().isoformat(),
            'file_path': file_path,
            'validation': analysis_result.get('validation', {}),
            'confidence_score': analysis_result.get('confidence_score', 0),
            'is_compliant': analysis_result.get('is_compliant', False),
            'requirements_met': analysis_result.get('requirements_met', False),
            'requirements_status': analysis_result.get('requirements_status', {}),
            'field_status': analysis_result.get('field_status', {}),
            'extracted_data': analysis_result.get('extracted_data', {}),
            'recommendations': analysis_result.get('recommendations', []),
            'processing_time': analysis_result.get('processing_time', 0),
            'ocr_info': analysis_result.get('ocr_info', {}),
            'debug_info': analysis_result.get('debug_info', {}),
            'document_type': analysis_result.get('document_type', ''),
            'pages_processed': analysis_result.get('pages_processed', 0),
            'total_pages': analysis_result.get('total_pages', 0),
            'page_requirements': analysis_result.get('page_requirements', {}),
            'missing_requirements_per_page': analysis_result.get('missing_requirements_per_page', {})
        }
        
        # Add to history
        history.append(document_entry)
        
        # Save updated history
        with open(history_file, 'w') as f:
            json.dump(history, f, indent=2)
        
        return document_entry['id']
    except Exception as e:
        print(f"Error saving document to history: {e}")
        return None

def get_document_history(limit=50):
    """Retrieve document history from database"""
    try:
        history_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'history')
        history_file = os.path.join(history_dir, 'document_history.json')
        
        if not os.path.exists(history_file):
            return []
        
        with open(history_file, 'r') as f:
            history = json.load(f)
        
        # Return limited number of most recent documents
        return sorted(history, key=lambda x: x.get('upload_date', ''), reverse=True)[:limit]
    except Exception as e:
        print(f"Error retrieving document history: {e}")
        return []

def get_document_by_id(document_id):
    """Retrieve a specific document from database"""
    try:
        history_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'history')
        history_file = os.path.join(history_dir, 'document_history.json')
        
        if not os.path.exists(history_file):
            return None
        
        with open(history_file, 'r') as f:
            history = json.load(f)
        
        # Find document by ID
        for document in history:
            if document.get('id') == document_id:
                return document
        
        return None
    except Exception as e:
        print(f"Error retrieving document: {e}")
        return None

# --------------------------------------------------------------------
# API Endpoints
# --------------------------------------------------------------------
@app.after_request
def after_request(response):
    """Add CORS headers to EVERY response"""
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization,Accept,Origin,X-Requested-With')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    response.headers.add('Access-Control-Allow-Credentials', 'true')
    return response

@app.route('/api/upload', methods=['POST', 'OPTIONS'])
def upload_document():
    """Enhanced Kenya SHA compliance analysis endpoint with advanced OCR"""
    if request.method == 'OPTIONS':
        return jsonify({'status': 'ok'}), 200
    
    try:
        print("🎯 DOCUMENT ANALYSIS REQUEST RECEIVED!")
        
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file uploaded',
                'timestamp': datetime.now().isoformat()
            }), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected',
                'timestamp': datetime.now().isoformat()
            }), 400
        
        # Accept PDF files
        if not file.filename.lower().endswith('.pdf'):
            return jsonify({
                'success': False,
                'error': 'Only PDF files are supported',
                'timestamp': datetime.now().isoformat()
            }), 400
        
        print(f"📄 Processing: {file.filename}")
        
        # Create a secure filename and save the file
        original_filename = file.filename
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        filename = f"{timestamp}_{filename}"
        
        # Create directory if it doesn't exist
        upload_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
        os.makedirs(upload_dir, exist_ok=True)
        
        file_path = os.path.join(upload_dir, filename)
        file.save(file_path)
        
        # Process document with enhanced validation and advanced OCR
        analysis_result = enhanced_processor.process_document(file_path, original_filename)
        
        # Save to document history
        document_id = save_document_to_history(
            filename, 
            original_filename, 
            file_path, 
            analysis_result
        )
        
        # Prepare response with proper JSON serialization
        response_data = {
            'success': analysis_result['success'],
            'document_id': document_id,
            'document_type': analysis_result.get('document_type', ''),
            'validation': analysis_result.get('validation', {}),
            'confidence_score': analysis_result.get('confidence_score', 0),
            'is_compliant': analysis_result.get('is_compliant', False),
            'requirements_met': analysis_result.get('requirements_met', False),
            'requirements_status': analysis_result.get('requirements_status', {}),
            'field_status': analysis_result.get('field_status', {}),
            'extracted_data': analysis_result.get('extracted_data', {}),
            'recommendations': analysis_result.get('recommendations', []),
            'processing_time': analysis_result.get('processing_time', 0),
            'errors': analysis_result.get('errors', []),
            'ocr_info': analysis_result.get('ocr_info', {}),
            'debug_info': analysis_result.get('debug_info', {}),
            'pages_processed': analysis_result.get('pages_processed', 0),
            'total_pages': analysis_result.get('total_pages', 0),
            'page_requirements': analysis_result.get('page_requirements', {}),
            'missing_requirements_per_page': analysis_result.get('missing_requirements_per_page', {}),
            'timestamp': datetime.now().isoformat()
        }
            
        status_msg = "COMPLIANT" if analysis_result.get('is_compliant', False) else "NON-COMPLIANT"
        requirements_msg = "✅ ALL REQUIREMENTS MET" if analysis_result.get('requirements_met', False) else "❌ REQUIREMENTS NOT MET"
        pages_msg = f"📄 PROCESSED {analysis_result.get('pages_processed', 0)}/{analysis_result.get('total_pages', 0)} PAGES"
        print(f"✅ ANALYSIS COMPLETE - Confidence Score: {analysis_result.get('confidence_score', 0)}/100 - Status: {status_msg} - {requirements_msg} - {pages_msg}")
        
        # Print debug information
        debug_info = analysis_result.get('debug_info', {})
        if debug_info:
            print(f"🔍 DEBUG INFO:")
            for key, value in debug_info.items():
                print(f"   • {key}: {value}")
        
        # Print OCR information
        ocr_info = analysis_result.get('ocr_info', {})
        if ocr_info:
            print(f"🔍 OCR INFO:")
            for key, value in ocr_info.items():
                print(f"   • {key}: {value}")
        
        # Print field status
        field_status = analysis_result.get('field_status', {})
        if field_status:
            print(f"🔍 FIELD STATUS:")
            for field, status in field_status.items():
                present = "✅" if status.get('present', False) else "❌"
                critical = "🔴 CRITICAL" if status.get('critical', False) else "🟢 OPTIONAL"
                score = status.get('score', 0)
                value = status.get('value', 'N/A')
                print(f"   • {field}: {present} - {critical} (Score: {score}) - Value: {value}")
        
        # Print requirements status
        requirements_status = analysis_result.get('requirements_status', {})
        if requirements_status:
            print(f"🔍 REQUIREMENTS STATUS:")
            for field, status in requirements_status.items():
                found = "✅" if status.get('found', False) else "❌"
                value = status.get('value', 'N/A')
                print(f"   • {field}: {found} - Value: {value}")
        
        # Print missing requirements per page
        missing_requirements_per_page = analysis_result.get('missing_requirements_per_page', {})
        if missing_requirements_per_page:
            print(f"🔍 MISSING REQUIREMENTS PER PAGE:")
            for page_num, missing_fields in missing_requirements_per_page.items():
                print(f"   • Page {page_num}: Missing {', '.join(missing_fields)}")
        
        print(f"💾 Document saved to history with ID: {document_id}")
        
        # Return JSON response
        return jsonify(response_data)
            
    except Exception as e:
        print(f"💥 ANALYSIS ERROR: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': f'Analysis failed: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 500

# Scanner API Endpoints
@app.route('/api/scanner/status', methods=['GET'])
def get_scanner_status():
    """Get status of the Brother ADS-4900W scanner."""
    global scanner_info
    if scanner_info:
        return jsonify({
            'success': True,
            'status': 'initialized',
            'scanner_model': SCANNER_MODEL,
            'scanner_name': scanner_info.get('name', 'Unknown'),
            'interface': scanner_info.get('interface', 'Unknown'),
            'settings': SCANNER_SETTINGS,
            'timestamp': datetime.now().isoformat()
        })
    else:
        return jsonify({
            'success': False,
            'status': 'not_initialized',
            'message': 'Scanner has not been initialized. Please call /api/scanner/init first.',
            'timestamp': datetime.now().isoformat()
        }), 503 # Service Unavailable

@app.route('/api/scanner/init', methods=['POST'])
def init_scanner():
    """Initialize the Brother ADS-4900W scanner."""
    global scanner_info
    try:
        print(f"🔧 Initializing scanner: {SCANNER_MODEL}...")
        scanner_info = initialize_scanner()
        if scanner_info:
            print(f"✅ Scanner initialized successfully: {scanner_info['name']}")
            return jsonify({
                'success': True,
                'message': 'Scanner initialized successfully.',
                'scanner_model': SCANNER_MODEL,
                'scanner_name': scanner_info.get('name', 'Unknown'),
                'interface': scanner_info.get('interface', 'Unknown'),
                'settings': SCANNER_SETTINGS,
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Failed to initialize scanner. Is it connected and powered on?',
                'timestamp': datetime.now().isoformat()
            }), 500
    except Exception as e:
        print(f"💥 Scanner initialization error: {e}")
        return jsonify({
            'success': False,
            'error': f'Scanner initialization failed: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/scanner/scan', methods=['POST'])
def scan_and_process_document():
    """Scan a document using the Brother ADS-4900W and process it for compliance."""
    global scanner_info
    
    if not scanner_info:
        return jsonify({
            'success': False,
            'error': 'Scanner not initialized. Please call /api/scanner/init first.',
            'timestamp': datetime.now().isoformat()
        }), 503

    try:
        print("📄 Starting document scan...")
        
        # Get custom settings from request, if any
        custom_settings = request.get_json()
        if not custom_settings:
            custom_settings = {}
        
        # Merge with default settings
        scan_settings = {**SCANNER_SETTINGS, **custom_settings}
        
        # Scan the document
        scanned_file_path = scan_document(scanner_info, scan_settings)
        
        if not scanned_file_path or not os.path.exists(scanned_file_path):
            return jsonify({
                'success': False,
                'error': 'Scanning failed. No file was created.',
                'timestamp': datetime.now().isoformat()
            }), 500

        print(f"✅ Scan complete. File saved to: {scanned_file_path}")
        
        # Process scanned document with enhanced validation and advanced OCR
        original_filename = f"Scanned_{SCANNER_MODEL}_{datetime.now().strftime('%Y%m%d%H%M%S')}.pdf"
        analysis_result = enhanced_processor.process_document(scanned_file_path, original_filename)
        
        # Save to document history
        document_id = save_document_to_history(
            os.path.basename(scanned_file_path), 
            original_filename, 
            scanned_file_path, 
            analysis_result
        )
        
        # Prepare response with proper JSON serialization
        response_data = {
            'success': analysis_result['success'],
            'document_id': document_id,
            'document_type': analysis_result.get('document_type', ''),
            'scan_info': {
                'scanner_model': SCANNER_MODEL,
                'scanner_name': scanner_info.get('name', 'Unknown'),
                'settings_used': scan_settings,
                'scanned_file_path': scanned_file_path
            },
            'validation': analysis_result.get('validation', {}),
            'confidence_score': analysis_result.get('confidence_score', 0),
            'is_compliant': analysis_result.get('is_compliant', False),
            'requirements_met': analysis_result.get('requirements_met', False),
            'requirements_status': analysis_result.get('requirements_status', {}),
            'field_status': analysis_result.get('field_status', {}),
            'extracted_data': analysis_result.get('extracted_data', {}),
            'recommendations': analysis_result.get('recommendations', []),
            'processing_time': analysis_result.get('processing_time', 0),
            'errors': analysis_result.get('errors', []),
            'ocr_info': analysis_result.get('ocr_info', {}),
            'debug_info': analysis_result.get('debug_info', {}),
            'pages_processed': analysis_result.get('pages_processed', 0),
            'total_pages': analysis_result.get('total_pages', 0),
            'page_requirements': analysis_result.get('page_requirements', {}),
            'missing_requirements_per_page': analysis_result.get('missing_requirements_per_page', {}),
            'timestamp': datetime.now().isoformat()
        }
            
        status_msg = "COMPLIANT" if analysis_result.get('is_compliant', False) else "NON-COMPLIANT"
        requirements_msg = "✅ ALL REQUIREMENTS MET" if analysis_result.get('requirements_met', False) else "❌ REQUIREMENTS NOT MET"
        pages_msg = f"📄 PROCESSED {analysis_result.get('pages_processed', 0)}/{analysis_result.get('total_pages', 0)} PAGES"
        print(f"✅ ANALYSIS COMPLETE - Confidence Score: {analysis_result.get('confidence_score', 0)}/100 - Status: {status_msg} - {requirements_msg} - {pages_msg}")
        
        # Print debug information
        debug_info = analysis_result.get('debug_info', {})
        if debug_info:
            print(f"🔍 DEBUG INFO:")
            for key, value in debug_info.items():
                print(f"   • {key}: {value}")
        
        # Print OCR information
        ocr_info = analysis_result.get('ocr_info', {})
        if ocr_info:
            print(f"🔍 OCR INFO:")
            for key, value in ocr_info.items():
                print(f"   • {key}: {value}")
        
        # Print field status
        field_status = analysis_result.get('field_status', {})
        if field_status:
            print(f"🔍 FIELD STATUS:")
            for field, status in field_status.items():
                present = "✅" if status.get('present', False) else "❌"
                critical = "🔴 CRITICAL" if status.get('critical', False) else "🟢 OPTIONAL"
                score = status.get('score', 0)
                value = status.get('value', 'N/A')
                print(f"   • {field}: {present} - {critical} (Score: {score}) - Value: {value}")
        
        # Print requirements status
        requirements_status = analysis_result.get('requirements_status', {})
        if requirements_status:
            print(f"🔍 REQUIREMENTS STATUS:")
            for field, status in requirements_status.items():
                found = "✅" if status.get('found', False) else "❌"
                value = status.get('value', 'N/A')
                print(f"   • {field}: {found} - Value: {value}")
        
        # Print missing requirements per page
        missing_requirements_per_page = analysis_result.get('missing_requirements_per_page', {})
        if missing_requirements_per_page:
            print(f"🔍 MISSING REQUIREMENTS PER PAGE:")
            for page_num, missing_fields in missing_requirements_per_page.items():
                print(f"   • Page {page_num}: Missing {', '.join(missing_fields)}")
        
        print(f"💾 Document saved to history with ID: {document_id}")

        return jsonify(response_data)

    except Exception as e:
        print(f"💥 Scanning process error: {e}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': f'Scanning process failed: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/history', methods=['GET'])
def get_history():
    """Get document history"""
    try:
        limit = request.args.get('limit', 50, type=int)
        documents = get_document_history(limit)
        
        return jsonify({
            'success': True,
            'documents': documents,
            'count': len(documents),
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        print(f"Error retrieving document history: {e}")
        return jsonify({
            'success': False,
            'error': f'Failed to retrieve document history: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/document/<int:document_id>', methods=['GET'])
def get_document(document_id):
    """Get a specific document by ID"""
    try:
        document = get_document_by_id(document_id)
        
        if not document:
            return jsonify({
                'success': False,
                'error': 'Document not found',
                'timestamp': datetime.now().isoformat()
            }), 404
        
        return jsonify({
            'success': True,
            'document': document,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        print(f"Error retrieving document: {e}")
        return jsonify({
            'success': False,
            'error': f'Failed to retrieve document: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/document/<int:document_id>/file', methods=['GET'])
def get_document_file(document_id):
    """Get actual file for a document"""
    try:
        document = get_document_by_id(document_id)
        
        if not document:
            return jsonify({
                'success': False,
                'error': 'Document not found',
                'timestamp': datetime.now().isoformat()
            }), 404
        
        file_path = document.get('file_path')
        if not file_path or not os.path.exists(file_path):
            return jsonify({
                'success': False,
                'error': 'File not found on server',
                'timestamp': datetime.now().isoformat()
            }), 404
        
        return send_file(
            file_path,
            as_attachment=True,
            download_name=document.get('original_filename', 'document.pdf'),
            mimetype='application/pdf'
        )
    except Exception as e:
        print(f"Error retrieving document file: {e}")
        return jsonify({
            'success': False,
            'error': f'Failed to retrieve document file: {str(e)}',
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    global scanner_info
    return jsonify({
        'status': 'healthy',
        'service': 'Document Compliance Analyzer',
        'version': '19.0.0',
        'scanner_integration': {
            'model': SCANNER_MODEL,
            'status': 'initialized' if scanner_info else 'not_initialized',
            'interface': scanner_info.get('interface') if scanner_info else None
        },
        'ai_capabilities': True,
        'sha_guidelines_implemented': True,
        'enhanced_ocr_capabilities': True,
        'scanned_pdf_support': True,
        'full_page_processing': True,
        'parallel_processing': True,
        'fast_mode': CONFIG["fast_mode"],
        'ocr_engines': {
            'tesseract': 'Available',
            'easyocr': 'Available',
            'openai_vision': 'Available',
            'paddleocr': 'Available' if paddleocr_reader else 'Not Available',
            'trocr': 'Available' if trocr_processor else 'Not Available'
        },
        'pdf_validation': True,
        'api_optimization': True,
        'enhanced_validation': True,
        'advanced_image_processing': True,
        'region_based_ocr': True,
        'pattern_based_extraction': True,
        'large_document_support': True,
        'memory_optimization': True,
        'document_type_detection': True,
        'improved_scoring': True,
        'requirements_tracking': True,
        'per_page_requirement_tracking': True,
        'minimum_score': 50,
        'critical_fields': enhanced_processor.critical_fields,
        'scoring_thresholds': {
            'patient_name': 60,
            'patient_id': 75,
            'diagnosis': 80,
            'icd_codes': 5,  # Add 5% if present
            'physician_name': 5,  # Add 5% if present
            'service_date': 5,  # Add 5% if present
            'other_qualifications': 90,
            'complete_compliance': 100,
            'minimum_score': 50
        },
        'configuration': {
            'process_all_pages': CONFIG["process_all_pages"],
            'max_workers': CONFIG["max_workers"],
            'ocr_engines_to_use': CONFIG["ocr_engines_to_use"],
            'fast_mode': CONFIG["fast_mode"],
            'page_batch_size': CONFIG["page_batch_size"],
            'progress_tracking': CONFIG["progress_tracking"]
        },
        'timestamp': datetime.now().isoformat()
    })

@app.route('/api/requirements', methods=['GET'])
def requirements():
    global scanner_info
    return jsonify({
        'requirements': SHA_REQUIREMENTS,
        'compliance_threshold': 75,
        'minimum_score': 50,
        'critical_fields': enhanced_processor.critical_fields,
        'scoring_thresholds': {
            'patient_name': 60,
            'patient_id': 75,
            'diagnosis': 80,
            'icd_codes': 5,  # Add 5% if present
            'physician_name': 5,  # Add 5% if present
            'service_date': 5,  # Add 5% if present
            'other_qualifications': 90,
            'complete_compliance': 100,
            'minimum_score': 50
        },
        'ocr_engines': {
            'tesseract': {
                'description': 'Traditional OCR engine',
                'strengths': ['Fast processing', 'Good for printed text'],
                'weaknesses': ['Struggles with handwriting', 'Requires good image quality']
            },
            'easyocr': {
                'description': 'Deep learning-based OCR engine',
                'strengths': ['Better with handwriting', 'Multilingual support'],
                'weaknesses': ['Slower processing', 'Higher resource usage']
            },
            'openai_vision': {
                'description': 'AI-powered vision model',
                'strengths': ['Excellent with complex layouts', 'Understands context'],
                'weaknesses': ['API rate limits', 'Cost per request']
            },
            'paddleocr': {
                'description': 'Open-source OCR toolkit with deep learning',
                'strengths': ['Excellent with Chinese and English', 'Good with complex layouts'],
                'weaknesses': ['Requires more resources', 'Slower processing']
            },
            'trocr': {
                'description': 'Transformer-based OCR model',
                'strengths': ['Excellent with handwriting', 'State-of-the-art accuracy'],
                'weaknesses': ['Requires GPU for optimal performance', 'Slower processing']
            }
        },
        'pdf_validation': {
            'min_dpi': 200,
            'max_file_size_mb': 100,  # Increased for large documents
            'supported_formats': ['PDF'],
            'scanned_detection': True
        },
        'api_optimization': {
            'reduced_api_calls': True,
            'single_call_analysis': True,
            'cost_efficient': True,
            'processing_optimization': True
        },
        'enhanced_validation': {
            'scoring_formula': 'Threshold-based scoring (50%, 60%, 75%, 80%, 90%, 100%)',
            'minimum_text_threshold': 20,
            'debug_information': True,
            'validation_improvements': True,
            'requirements_tracking': True,
            'field_status_tracking': True,
            'per_page_requirement_tracking': True
        },
        'advanced_image_processing': {
            'preprocessing_steps': [
                'grayscale_conversion',
                'denoising',
                'contrast_enhancement',
                'deskewing',
                'adaptive_thresholding',
                'morphological_operations'
            ],
            'region_detection': True,
            'skew_correction': True,
            'memory_optimization': True,
            'large_document_support': True
        },
        'pattern_based_extraction': {
            'description': 'Uses regex patterns to extract critical fields',
            'critical_fields': ['patient_name', 'patient_id', 'diagnosis', 'icd_codes', 'physician_name', 'service_date'],
            'validation_rules': 'Filters out placeholder values like "N/A" or "Not specified"',
            'priority_handling': 'Pattern-extracted values take priority over LLM-extracted values for critical fields'
        },
        'document_type_detection': {
            'description': 'Automatically detects document type for appropriate analysis',
            'supported_types': ['medical_document', 'birth_notification', 'insurance_document', 'general_document'],
            'adaptive_scoring': 'Different scoring criteria based on document type'
        },
        'improved_scoring': {
            'description': 'Enhanced scoring mechanism with specific thresholds',
            'thresholds': {
                'minimum_score': 50,  # New minimum score
                'patient_name': 60,
                'patient_id': 75,
                'diagnosis': 80,
                'icd_codes': 5,  # Add 5% if present
                'physician_name': 5,  # Add 5% if present
                'service_date': 5,  # Add 5% if present
                'other_qualifications': 90,
                'complete_compliance': 100
            },
            'document_type_adjustments': True,
            'requirements_met_bonus': True,
            'critical_fields_weighting': True,
            'quality_validation': True,
            'placeholder_detection': True
        },
        'requirements_tracking': {
            'description': 'Tracks whether all required fields for a document type are present',
            'birth_notification_fields': ['patient_name', 'date_of_birth', 'gender', 'patient_id'],
            'medical_document_fields': ['patient_name', 'patient_id', 'diagnosis', 'service_date', 'physician_name', 'icd_codes'],
            'requirements_met_flag': True,
            'field_status_flag': True,
            'per_page_tracking': True
        },
        'per_page_requirement_tracking': {
            'description': 'Tracks which requirements are found on which pages',
            'missing_requirements_per_page': True,
            'active_responsive_frontend': True,
            'page_specific_requirements': True
        },
        'full_page_processing': {
            'description': 'Processes all pages in the document for comprehensive validation',
            'process_all_pages': CONFIG["process_all_pages"],
            'parallel_processing': True,
            'batch_size': CONFIG["page_batch_size"],
            'max_workers': CONFIG["max_workers"]
        },
        'performance_optimization': {
            'description': 'Optimizations for faster processing of multi-page documents',
            'fast_mode': CONFIG["fast_mode"],
            'fast_preprocessing': True,
            'limited_ocr_engines': True,
            'parallel_page_processing': True,
            'memory_efficient': True
        },
        'scanner_info': {
            'model': SCANNER_MODEL,
            'status': 'initialized' if scanner_info else 'not_initialized',
            'capabilities': [
                'High-speed scanning (up to 40 ppm)',
                'Duplex scanning',
                'High resolution (up to 1200 dpi)',
                'Multiple paper sizes',
                'Image enhancement features'
            ]
        }
    })

@app.route('/')
def home():
    global scanner_info
    return jsonify({
        'message': 'Document Compliance Analysis API - Full Page Processing v19.0.0',
        'version': '19.0.0',
        'scanner_model': SCANNER_MODEL,
        'scanner_status': 'initialized' if scanner_info else 'not_initialized',
        'enhanced_ocr_capabilities': True,
        'scanned_pdf_support': True,
        'full_page_processing': True,
        'parallel_processing': True,
        'fast_mode': CONFIG["fast_mode"],
        'ocr_engines': {
            'tesseract': 'Available',
            'easyocr': 'Available',
            'openai_vision': 'Available',
            'paddleocr': 'Available' if paddleocr_reader else 'Not Available',
            'trocr': 'Available' if trocr_processor else 'Not Available'
        },
        'pdf_validation': True,
        'api_optimization': True,
        'enhanced_validation': True,
        'advanced_image_processing': True,
        'region_based_ocr': True,
        'pattern_based_extraction': True,
        'large_document_support': True,
        'memory_optimization': True,
        'document_type_detection': True,
        'improved_scoring': True,
        'requirements_tracking': True,
        'per_page_requirement_tracking': True,
        'minimum_score': 50,
        'critical_fields': enhanced_processor.critical_fields,
        'scoring_thresholds': {
            'minimum_score': 50,  # New minimum score
            'patient_name': 60,
            'patient_id': 75,
            'diagnosis': 80,
            'icd_codes': 5,  # Add 5% if present
            'physician_name': 5,  # Add 5% if present
            'service_date': 5,  # Add 5% if present
            'other_qualifications': 90,
            'complete_compliance': 100
        },
        'configuration': {
            'process_all_pages': CONFIG["process_all_pages"],
            'max_workers': CONFIG["max_workers"],
            'ocr_engines_to_use': CONFIG["ocr_engines_to_use"],
            'fast_mode': CONFIG["fast_mode"],
            'page_batch_size': CONFIG["page_batch_size"],
            'progress_tracking': CONFIG["progress_tracking"]
        },
        'endpoints': {
            '/api/upload': 'POST - Compliance analysis for uploaded PDF documents',
            '/api/scanner/init': 'POST - Initialize Brother ADS-4900W scanner',
            '/api/scanner/scan': 'POST - Scan a document and analyze it',
            '/api/scanner/status': 'GET - Get current status of scanner',
            '/api/health': 'GET - Service status',
            '/api/requirements': 'GET - Requirements info',
            '/api/history': 'GET - Document history (24-hour retention)',
            '/api/document/<id>': 'GET - Document details',
            '/api/document/<id>/file': 'GET - Download document file'
        }
    })

if __name__ == '__main__':
    print("=" * 70)
    print("🏥 DOCUMENT COMPLIANCE ANALYZER - FULL PAGE PROCESSING v19.0.0")
    print("=" * 70)
    print("🔧 ENHANCED PROCESSING FEATURES:")
    print("   ✅ Full page processing - processes ALL pages in document")
    print("   ✅ Parallel processing for faster multi-page document analysis")
    print("   ✅ Fast mode for optimized processing speed")
    print("   ✅ Progress tracking for multi-page documents")
    print("   ✅ Batch processing with configurable batch size")
    print("   ✅ Memory optimization for large documents")
    print("")
    print("🔍 ENHANCED FIELD EXTRACTION:")
    print("   ✅ Pattern-based extraction for critical fields")
    print("   ✅ Priority handling for patient name, ID, diagnosis, ICD codes, physician name, and service date")
    print("   ✅ Filtering of placeholder values")
    print("   ✅ Combined pattern and LLM extraction")
    print("")
    print("🔍 ENHANCED DOCUMENT PROCESSING:")
    print("   ✅ Extract text from digital/text-based PDFs")
    print("   ✅ Advanced detection of scanned PDFs") 
    print("   ✅ Multi-engine OCR with intelligent selection")
    print("   ✅ ML-based structured data extraction")
    print("   ✅ Comprehensive compliance analysis")
    print("   ✅ Document history tracking with 24-hour retention")
    print("   ✅ Support for large documents (up to 100MB)")
    print("")
    print("🆕 NEW FEATURES:")
    print("   ✅ Document type detection for appropriate analysis")
    print("   ✅ Improved scoring mechanism with specific thresholds")
    print("   ✅ Better handling of non-medical documents")
    print("   ✅ Enhanced pattern extraction for birth notifications")
    print("   ✅ Requirements tracking and notification")
    print("   ✅ Clear notification when all requirements are met")
    print("   ✅ Threshold-based scoring system with minimum score of 50%")
    print("   ✅ Detailed field status reporting")
    print("   ✅ Confidence score based on specific thresholds:")
    print("      • Minimum score: 50%")
    print("      • 60% when patient name is present")
    print("      • 75% when patient ID is present")
    print("      • 80% when diagnosis is present")
    print("      • +5% for ICD codes (if present)")
    print("      • +5% for physician name (if present)")
    print("      • +5% for service date (if present)")
    print("      • 90% for other qualifications")
    print("      • 100% for complete compliance")
    print("   ✅ Quality validation for extracted values")
    print("   ✅ Placeholder detection and penalty")
    print("   ✅ Fixed requirements_met bug")
    print("   ✅ Per-page requirement tracking")
    print("   ✅ Active and responsive missing requirements section")
    print("   ✅ Page-specific requirement tracking for frontend display")
    print("")
    print("🖨️  SCANNER FEATURES:")
    print(f"   • Model: {SCANNER_MODEL}")
    print("   • High-speed duplex scanning")
    print("   • Auto-crop and image enhancement")
    print("   • Multiple paper size support")
    print("=" * 70)
    
    app.run(debug=True, port=5000, host='0.0.0.0', threaded=True)