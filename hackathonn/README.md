# AI Medical Prescription Verification

## Project Overview
This project analyzes drug interactions, identifies correct drug dosages, and provides safe alternative medication options based on age and drug details. It leverages IBM Granite models, Hugging Face API, and integrates multiple datasets for advanced NLP-based drug information extraction and interaction understanding. The backend is built with FastAPI and the frontend uses Streamlit for user interaction.

## Features
1. **Drug Interaction Detection System**: Detects and flags harmful interactions between multiple drugs using integrated drug databases.
2. **Age-Specific Dosage Recommendation**: Recommends accurate dosages based on patient age and drug safety profiles.
3. **Alternative Medication Suggestions**: Suggests safer or equivalent drugs when interactions or contraindications are identified.
4. **NLP-Based Drug Information Extraction**: Uses advanced NLP models to extract structured drug details from unstructured medical text.
5. **User-Friendly Interface (Streamlit)**: Interactive frontend for users and responsive backend for real-time analysis and recommendations.

## Tech Stack
- FastAPI (Backend)
- Streamlit (Frontend)
- IBM Granite Models
- Hugging Face API
- Python

## Usage: Analyze Prescription Image

### Python requests example
```python
import requests
files = {"file": open("test.png", "rb")}
response = requests.post("http://127.0.0.1:8000/analyze-image", files=files)
print(response.json())
```

### curl example
```bash
curl -X POST -F "file=@test.png" http://127.0.0.1:8000/analyze-image
```

1. Create a Python virtual environment.
2. Install required dependencies (FastAPI, Streamlit, requests, etc.).
3. Add your Hugging Face API key and IBM credentials.
   
	 ### Hugging Face API Key Setup
	 - **Windows:**
		 ```powershell
		 setx HF_API_KEY "your_key_here"
		 ```
	 - **Linux/Mac:**
		 ```bash
		 export HF_API_KEY="your_key_here"
		 ```
	 - **.env file:**
		 ```env
		 HF_API_KEY=your_key_here
		 ```
	 - **config.json file:**
		 ```json
		 { "HF_API_KEY": "your_key_here" }
		 ```
   
	 The backend will automatically load the key from any of these sources. If the key is missing, you will see a clear error message and the backend will fail gracefully.

4. Run the FastAPI backend and Streamlit frontend.

## Folder Structure
- `backend/` - FastAPI app
- `frontend/` - Streamlit app
- `data/` - Drug databases and datasets
- `.github/` - Project instructions

## Next Steps
- Scaffold backend and frontend directories
- Implement core features
- Integrate APIs and models
- Add documentation and usage examples
