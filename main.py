import os
import io
import cv2
import numpy as np
import pandas as pd
import requests
import easyocr
import torch
from pyzbar.pyzbar import decode
from PIL import Image, ImageEnhance, ImageOps
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from ultralytics import YOLO

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_FOLDER = os.path.join(BASE_DIR, 'data')
INPUT_FILE_NAME = 'input.csv'
OUTPUT_FILE_NAME = 'result.csv'
COL_URL = 'Link'
MODEL_PATH = os.path.join(BASE_DIR, 'best.pt')

if not os.path.exists(INPUT_FOLDER):
    os.makedirs(INPUT_FOLDER)
    print(f"📁 Created missing folder: {INPUT_FOLDER}")

input_path = os.path.join(INPUT_FOLDER, INPUT_FILE_NAME)

print(f"📍 Base Path: {BASE_DIR}")
print(f"🔍 Searching for Input at: {input_path}")

# --- 1. SETUP SYSTEM & GPU ---
def get_device():
    use_cuda = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"
    print(f"⚙️ System Initializing... Processor: {device_name}")
    return use_cuda

USE_GPU = get_device()
reader = easyocr.Reader(['en'], gpu=USE_GPU)

if os.path.exists(MODEL_PATH):
    print(f"🚀 Loading YOLO model from {MODEL_PATH}...")
    try:
        yolo_model = YOLO(MODEL_PATH)
        print("✅ YOLO Model Loaded Successfully!")
    except Exception as e:
        print(f"❌ Error loading YOLO model: {e}")
        yolo_model = None
else:
    print(f"❌ Model file not found at: {MODEL_PATH}")
    yolo_model = None

session = requests.Session()
retries = Retry(total=3, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])
session.mount('http://', HTTPAdapter(max_retries=retries))
session.mount('https://', HTTPAdapter(max_retries=retries))

# --- 2. CORE LOGIC ---
def preprocess_image(img_cv2):
    try:
        img_pil = Image.fromarray(cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB))
        img_gray = ImageOps.grayscale(img_pil)
        enhancer = ImageEnhance.Contrast(img_gray)
        img_enhanced = enhancer.enhance(2.0)
        return np.array(img_enhanced)
    except Exception:
        return img_cv2

def read_text_from_crop(img_crop):
    """
    อ่านค่าจากภาพ (เงื่อนไข: ไม่เกิน 12 หลัก)
    """
    enhanced_crop = preprocess_image(img_crop)

    # 1. Barcode Scan (Pyzbar)
    barcodes = decode(enhanced_crop)
    if barcodes:
        valid_barcodes = []
        for b in barcodes:
            txt = b.data.decode('utf-8')
            # 🛑 UPDATE: รับค่าที่ไม่เกิน 12 หลัก (และควรยาวกว่า 5 เพื่อความชัวร์)
            if 5 < len(txt) <= 12:
                valid_barcodes.append(txt)
        
        if valid_barcodes:
            return ", ".join(valid_barcodes), "scan (crop)"

    # 2. AI-OCR (EasyOCR)
    ocr_results = reader.readtext(enhanced_crop, detail=0, allowlist='0123456789')
    
    # 🛑 UPDATE: รับค่าระหว่าง 6 ถึง 12 หลัก
    valid_numbers = [num for num in ocr_results if 5 < len(num) <= 12]
    
    if valid_numbers:
        return ", ".join(valid_numbers), "ocr (crop)"

    return None, None

def analyze_image_pipeline(img_np):
    """
    Pipeline หลัก: Only YOLO Crops
    """
    if yolo_model is None:
        return "Model Error", "-"

    # 1. Run YOLO Inference
    results = yolo_model(img_np, verbose=False)
    
    found_text = []
    found_methods = []

    for result in results:
        boxes = result.boxes
        sorted_indices = torch.argsort(boxes.conf, descending=True)

        for i in sorted_indices:
            box = boxes[i]
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            
            h, w = img_np.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            crop_img = img_np[y1:y2, x1:x2]
            if crop_img.size == 0: continue

            txt, method = read_text_from_crop(crop_img)
            
            if txt:
                # ถ้าเจอ Barcode ที่ถูกต้อง จบงานทันที
                if "scan" in method:
                    return txt, method
                
                found_text.append(txt)
                found_methods.append(method)

    if found_text:
        return found_text[0], found_methods[0]

    # No Fallback
    return "Not Found", "-"

def download_image(url):
    try:
        if not isinstance(url, str) or not url.lower().startswith(('http://', 'https://')):
            return None
        response = session.get(url, timeout=10)
        response.raise_for_status()
        image_bytes = io.BytesIO(response.content)
        file_bytes = np.asarray(bytearray(image_bytes.read()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        return img
    except Exception:
        return None

# --- 3. MAIN PROCESS ---
def load_data(file_path):
    if not os.path.exists(file_path):
        print(f"❌ File not found: {file_path}")
        return None

    try:
        if file_path.endswith('.csv'):
            try:
                df = pd.read_csv(file_path)
            except pd.errors.ParserError:
                df = pd.read_csv(file_path, header=None)
                cols = [COL_URL] + [f"Col_{i}" for i in range(1, len(df.columns))]
                df.columns = cols[:len(df.columns)]
        else:
            df = pd.read_excel(file_path)
            
        if COL_URL not in df.columns:
            print(f"⚠️ Column '{COL_URL}' not found. Using first column.")
            df.rename(columns={df.columns[0]: COL_URL}, inplace=True)
            
        return df
    except Exception as e:
        print(f"❌ Error loading file: {e}")
        return None

def main():
    input_path = os.path.join(INPUT_FOLDER, INPUT_FILE_NAME)
    output_path = os.path.join(INPUT_FOLDER, OUTPUT_FILE_NAME)

    print(f"📂 Reading from: {input_path}")
    df = load_data(input_path)
    
    if df is None or df.empty:
        print("⚠️ Please check if 'input.csv' exists inside the 'data' folder.")
        return

    print(f"✅ Loaded {len(df)} rows. Starting process...")

    results_data = []
    types_data = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        url = str(row[COL_URL]).strip()
        img = download_image(url)
        
        if img is not None:
            text, method = analyze_image_pipeline(img)
            results_data.append(text)
            types_data.append(method)
        else:
            results_data.append("Error")
            types_data.append("-")

    df['Detected_Serial'] = results_data
    df['Method'] = types_data

    try:
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"🎉 Success! Results saved to: {output_path}")
    except PermissionError:
        print(f"❌ Error: Could not save file. Please close {OUTPUT_FILE_NAME}.")

if __name__ == "__main__":
    main()