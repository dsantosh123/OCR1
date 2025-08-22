# backend/main.py

import os
import io
import re
from fastapi import FastAPI, UploadFile, File, HTTPException
from PIL import Image
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
from google.cloud import vision

# --- Step 6: Set up Google Cloud Credentials ---
# Replace with your actual service account JSON file name
os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = 'your-gcp-credentials.json'

app = FastAPI()

# --- Step 8: OCR Function ---
def extract_text_from_image(image_content: bytes) -> str:
    """Extracts text from an image using Google Vision OCR or Tesseract as a fallback."""
    try:
        client = vision.ImageAnnotatorClient()
        image = vision.Image(content=image_content)
        response = client.text_detection(image=image)
        texts = response.text_annotations
        if texts:
            return texts[0].description
        if response.error.message:
            raise Exception(f"Google Vision API error: {response.error.message}")
    except Exception as e:
        print(f"Google Vision failed: {e}. Falling back to Tesseract.")
        try:
            image = Image.open(io.BytesIO(image_content))
            return pytesseract.image_to_string(image)
        except Exception as tesseract_error:
            raise HTTPException(
                status_code=500,
                detail=f"Both OCR methods failed. Tesseract error: {tesseract_error}"
            )
    return ""


# --- Step 9: Medical Dictionary ---
MEDICAL_ABBREVIATIONS = {
    "TDS": "Take three times a day",
    "QDS": "Take four times a day",
    "OD": "Once daily",
    "BD": "Twice a day",
    "HS": "At bedtime",
    "SOS": "Take only when needed",
    "PC": "After meals",
    "AC": "Before meals",
    "PO": "By mouth",
    "IV": "Intravenous (into a vein)",
    "IM": "Intramuscular (into a muscle)",
    "SC": "Subcutaneous (under the skin)",
    "TAB": "Tablet",
    "CAP": "Capsule",
    "SYP": "Syrup",
    "GTT": "Drops",
    "MG": "milligrams",
    "ML": "milliliters",
    "G": "grams",
    "UG": "micrograms",
    "STAT": "Immediately",
    "PRN": "As needed",
    "AD LIB": "As much as desired",
    "Q4H": "Every 4 hours",
    "Q6H": "Every 6 hours",
    "Q8H": "Every 8 hours",
}


def expand_abbreviations(text: str) -> str:
    """Replaces medical abbreviations in the text with their full forms."""
    pattern = re.compile(
        r'\b(' + '|'.join(re.escape(key) for key in MEDICAL_ABBREVIATIONS.keys()) + r')\b',
        re.IGNORECASE
    )

    def replacer(match):
        return MEDICAL_ABBREVIATIONS.get(match.group(0).upper(), match.group(0))

    return pattern.sub(replacer, text)


# --- Step 10: NER (Named Entity Recognition) with Regex ---
def extract_entities_regex(text: str) -> dict:
    """Extracts entities using regular expressions."""
    entities = {"drug": [], "dose": [], "freq": [], "route": []}

    # Regex for drug names (e.g., Tab Amoxicillin, Cap Omeprazole)
    drug_pattern = r'(?:Tab|Cap|Syp)\.?\s+([A-Za-z\s]+)'
    entities["drug"] = [name.strip() for name in re.findall(drug_pattern, text, re.IGNORECASE)]

    # Regex for dosage (e.g., 500mg, 10ml)
    dose_pattern = r'(\d+\s*(?:mg|ml|g|ug))'
    entities["dose"] = re.findall(dose_pattern, text, re.IGNORECASE)

    # Regex for frequency (using dictionary keys)
    freq_keys = '|'.join(MEDICAL_ABBREVIATIONS.keys())
    freq_pattern = r'\b(' + freq_keys + r')\b'
    entities["freq"] = re.findall(freq_pattern, text, re.IGNORECASE)

    # Regex for route (e.g., PO, IV, IM, SC)
    route_keys = ['PO', 'IV', 'IM', 'SC']
    route_pattern = r'\b(' + '|'.join(re.escape(key) for key in route_keys) + r')\b'
    entities["route"] = re.findall(route_pattern, text, re.IGNORECASE)

    return entities


# --- Helper: Create structured output ---
def create_structured_output(text: str, entities: dict) -> dict:
    """Creates the final structured JSON output."""
    plain_text = expand_abbreviations(text)

    steps = []
    if entities["drug"]:
        steps.append({"title": "Medicine", "body": f"Take {', '.join(entities['drug'])}"})
    if entities["dose"]:
        steps.append({"title": "Dosage", "body": f"Dosage is {', '.join(entities['dose'])}"})
    if entities["freq"]:
        freq_expanded = [MEDICAL_ABBREVIATIONS.get(f.upper(), f) for f in entities["freq"]]
        steps.append({"title": "Frequency", "body": f"Frequency: {', '.join(freq_expanded)}"})
    if entities["route"]:
        route_expanded = [MEDICAL_ABBREVIATIONS.get(r.upper(), r) for r in entities["route"]]
        steps.append({"title": "Route", "body": f"Route: {', '.join(route_expanded)}"})

    return {
        "plainText": plain_text.replace('\n', ' ').strip(),
        "steps": steps,
        "entities": entities,
        "rawText": text,  # keep raw text for debugging
    }


# --- Root endpoint for health check ---
@app.get("/")
def read_root():
    return {"status": "Prescription Parser API is running."}


# --- Main API endpoint ---
@app.post("/process_prescription/")
async def process_prescription(file: UploadFile = File(...)):
    """
    Main endpoint to process an uploaded prescription image.
    1. Reads the image file.
    2. Performs OCR to get raw text.
    3. Extracts entities using Regex.
    4. Generates a structured, simplified JSON output.
    """
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an image.")

    # Read image content
    image_content = await file.read()

    # 1. Perform OCR
    raw_text = extract_text_from_image(image_content)
    if not raw_text.strip():
        raise HTTPException(status_code=400, detail="OCR could not detect any text in the image.")

    # 2. Extract entities
    entities = extract_entities_regex(raw_text)

    # 3. Create structured output
    structured_data = create_structured_output(raw_text, entities)

    return structured_data
