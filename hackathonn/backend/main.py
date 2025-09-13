from transformers import pipeline, TrOCRProcessor, VisionEncoderDecoderModel
import base64
from fastapi.responses import JSONResponse

from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from pydantic import BaseModel
from typing import List, Optional

import os
from dotenv import load_dotenv
import json
import requests
import time





# Load environment variables from .env
load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")
if not HF_API_KEY:
    print("[ERROR] Please set your Hugging Face API key in the environment or .env file as HF_API_KEY.")

MEDLINEPLUS_API_KEY = os.getenv("MEDLINEPLUS_API_KEY")
OPENFDA_API_KEY = os.getenv("OPENFDA_API_KEY")
DRUGBANK_API_KEY = os.getenv("DRUGBANK_API_KEY")
DRUGBANK_URL = os.getenv("DRUGBANK_URL")


# Startup checks
startup_status = {
    "api_key_status": "loaded" if HF_API_KEY else "missing",
    "ocr_model_status": "error",
    "nlp_model_status": "error",
    "image_model_status": "error",
    "external_api_status": {},
    "error_details": {}
}
ocr_pipe = None
nlp_pipe = None
image_pipe = None
errors = {}

if not HF_API_KEY:
    startup_status["error_details"]["api_key"] = "Hugging Face API key (HF_API_KEY) is missing. Please set HF_API_KEY in your environment or .env file."
else:
    try:
        trocr_processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
        trocr_model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")
        startup_status["ocr_model_status"] = "loaded"
    except Exception as e:
        startup_status["ocr_model_status"] = "error"
        startup_status["error_details"]["ocr_model"] = str(e)
    try:
        nlp_pipe = pipeline("text-classification", model="distilbert-base-uncased", use_auth_token=HF_API_KEY)
        startup_status["nlp_model_status"] = "loaded"
    except Exception as e:
        startup_status["nlp_model_status"] = "error"
        startup_status["error_details"]["nlp_model"] = str(e)

# External API checks
if not MEDLINEPLUS_API_KEY:
    startup_status["external_api_status"]["medlineplus"] = "missing"
    errors["medlineplus"] = "MedlinePlus API key missing. Please set MEDLINEPLUS_API_KEY."
else:
    startup_status["external_api_status"]["medlineplus"] = "loaded"
if not OPENFDA_API_KEY:
    startup_status["external_api_status"]["openfda"] = "missing"
    errors["openfda"] = "OpenFDA API key missing. Please set OPENFDA_API_KEY."
else:
    startup_status["external_api_status"]["openfda"] = "loaded"
if not DRUGBANK_URL:
    startup_status["external_api_status"]["drugbank"] = "missing"
    errors["drugbank"] = "DrugBank/RxNorm URL missing. Please set DRUGBANK_URL."
else:
    startup_status["external_api_status"]["drugbank"] = "loaded"

import asyncio

async def extract_text_hf(text, api_key, retries=3):
    primary_model = "distilbert-base-uncased"
    fallback_model = "distilbert-base-uncased-finetuned-sst-2-english"
    headers = {"Authorization": f"Bearer {api_key}"}
    payload = {"inputs": text}
    for model in [primary_model, fallback_model]:
        url = f"https://api-inference.huggingface.co/models/{model}"
        for attempt in range(retries):
            try:
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(None, lambda: requests.post(url, headers=headers, json=payload, timeout=30))
                if response.status_code == 200:
                    return {"model": model, "result": response.json()}
                elif response.status_code == 401:
                    return {"error": "Invalid Hugging Face API key"}
                elif response.status_code == 404:
                    continue  # Try fallback model
                elif response.status_code == 429:
                    await asyncio.sleep(2 ** attempt)
                    continue
                else:
                    return {"error": f"Model error: {response.text}"}
            except requests.RequestException:
                await asyncio.sleep(2 ** attempt)
    return {"error": "Network or API/model not found after retries"}

async def analyze_image_hf(image_bytes, filename, api_key, retries=3):
    primary_model = "google/vit-base-patch16-224"
    fallback_model = "microsoft/resnet-50"
    headers = {"Authorization": f"Bearer {api_key}"}
    files = {"file": (filename, image_bytes, "image/png")}
    for model in [primary_model, fallback_model]:
        url = f"https://api-inference.huggingface.co/models/{model}"
        for attempt in range(retries):
            try:
                loop = asyncio.get_event_loop()
                response = await loop.run_in_executor(None, lambda: requests.post(url, headers=headers, files=files, timeout=30))
                if response.status_code == 200:
                    return {"model": model, "result": response.json()}
                elif response.status_code == 401:
                    return {"error": "Invalid Hugging Face API key"}
                elif response.status_code == 404:
                    continue  # Try fallback model
                elif response.status_code == 429:
                    await asyncio.sleep(2 ** attempt)
                    continue
                else:
                    return {"error": f"Model error: {response.text}"}
            except requests.RequestException:
                await asyncio.sleep(2 ** attempt)
    return {"error": "Network or API/model not found after retries"}

def analyze_image_hf(image_bytes, filename, api_key, retries=3):
    url = "https://api-inference.huggingface.co/models/google/vit-base-patch16-224-in21k"
    headers = {"Authorization": f"Bearer {api_key}"}
    files = {"file": (filename, image_bytes, "image/png")}
    for attempt in range(retries):
        try:
            response = requests.post(url, headers=headers, files=files, timeout=30)
            if response.status_code == 200:
                return response.json()
            elif response.status_code == 401:
                return {"error": "Invalid Hugging Face API key"}
            elif response.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            else:
                return {"error": f"Model error: {response.text}"}
        except requests.RequestException as e:
            time.sleep(2 ** attempt)
    return {"error": "Network or API error after retries"}

app = FastAPI()



# Remove DrugInput for multipart/form-data




@app.post("/analyze-image")

async def analyze_image(file: UploadFile = File(...)):
    # Startup validation
    if startup_status["api_key_status"] == "missing":
        return JSONResponse(status_code=400, content={"error": "Hugging Face API key missing. Please set HF_API_KEY."})
    if startup_status["ocr_model_status"] == "error":
        return JSONResponse(status_code=500, content={"error": startup_status["error_details"].get("ocr_model", "OCR model unavailable.")})

    if not file:
        return JSONResponse(status_code=400, content={"error": "No image uploaded"})

    try:
        image_bytes = await file.read()
        from PIL import Image
        import io
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"Invalid image file: {str(e)}"})

    try:
        pixel_values = trocr_processor(images=image, return_tensors="pt").pixel_values
        generated_ids = trocr_model.generate(pixel_values)
        extracted_text = trocr_processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"OCR extraction failed: {str(e)}"})

    # AI-powered NLP analysis using Hugging Face Inference API
    drugs = []
    dosages = {}
    instructions = ""
    nlp_error = None
    try:
        if extracted_text:
            # Use Hugging Face NER model for medical entity extraction
            hf_url = "https://api-inference.huggingface.co/models/dslim/bert-base-NER"
            headers = {"Authorization": f"Bearer {HF_API_KEY}"}
            payload = {"inputs": extracted_text}
            response = requests.post(hf_url, headers=headers, json=payload, timeout=30)
            if response.status_code == 200:
                hf_result = response.json()
                for item in hf_result:
                    entity = item.get('entity_group','').lower()
                    word = item.get('word','')
                    if entity in ['drug', 'medication', 'chemical']:
                        drugs.append(word)
                    if entity in ['dosage', 'strength']:
                        dosages[word] = entity
                    if entity in ['instruction', 'direction']:
                        instructions += word + ' '
            else:
                nlp_error = f"HF API error: {response.text}"
    except Exception as e:
        nlp_error = str(e)

    # Drug interaction analysis using RxNorm API
    drug_interactions = []
    drug_info = {}
    try:
        if drugs:
            # Get RxCUIs for each drug
            rxcui_map = {}
            for drug in drugs:
                rx_url = f"https://rxnav.nlm.nih.gov/REST/rxcui.json?name={drug}"
                rx_resp = requests.get(rx_url, timeout=10)
                if rx_resp.status_code == 200:
                    rx_data = rx_resp.json()
                    rxcui = rx_data.get('idGroup',{}).get('rxnormId',[None])[0]
                    if rxcui:
                        rxcui_map[drug] = rxcui
                        # Get drug info
                        info_url = f"https://rxnav.nlm.nih.gov/REST/rxcui/{rxcui}/properties.json"
                        info_resp = requests.get(info_url, timeout=10)
                        if info_resp.status_code == 200:
                            info_data = info_resp.json()
                            drug_info[drug] = info_data.get('properties',{})
            # Check interactions (pairwise)
            rxcuis = list(rxcui_map.values())
            if len(rxcuis) > 1:
                int_url = f"https://rxnav.nlm.nih.gov/REST/interaction/list.json?rxcuis={'+'.join(rxcuis)}"
                int_resp = requests.get(int_url, timeout=10)
                if int_resp.status_code == 200:
                    int_data = int_resp.json()
                    # Parse interactions
                    for group in int_data.get('fullInteractionTypeGroup',[]):
                        for int_type in group.get('fullInteractionType',[]):
                            for interaction in int_type.get('interactionPair',[]):
                                drug_interactions.append({
                                    'description': interaction.get('description',''),
                                    'severity': interaction.get('severity',''),
                                    'interactionConcept': interaction.get('interactionConcept',[])
                                })
    except Exception as e:
        drug_info['error'] = str(e)

    return {
        "extracted_text": extracted_text,
        "drugs": drugs,
        "dosages": dosages,
        "instructions": instructions.strip(),
        "drug_info": drug_info,
        "drug_interactions": drug_interactions,
        "nlp_error": nlp_error
    }
