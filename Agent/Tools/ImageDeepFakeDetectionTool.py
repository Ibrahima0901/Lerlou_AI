import json
import torch
from PIL import Image
import requests
from io import BytesIO
import asyncio
import aiohttp
from datetime import datetime, timedelta
from typing import Dict, List, Any
import sqlite3
import hashlib
from smolagents.tools import BaseTool, Tool
from smolagents import CodeAgent, InferenceClientModel , DuckDuckGoSearchTool , ToolCallingAgent
from  smolagents import ToolCallingAgent
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification ,AutoImageProcessor, AutoModelForImageClassification
from sentence_transformers import SentenceTransformer
from bs4 import BeautifulSoup
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import pytesseract
from PIL import Image
import io
import base64

class DeepfakeDetectionTool(Tool):
    name = "deepfake_detector"
    description = """
    Détecte si une image sans texte est  un deepfake ou une image réelle.
    Args:
        image_path (str): Chemin vers l'image ou URL de l'image à analyser
    Returns:
        string: Résultat avec 'prediction' (REAL/FAKE) et 'confidence' (score de confiance)
    """
    inputs = {
        "image_data": {
            "type": "string",
            "description": "Image encodée en base64 ou chemin vers le fichier image"
        }
    }

    output_type = "string"

    def __init__(self):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained("dima806/deepfake_vs_real_image_detection", use_fast=False)
        self.model = AutoModelForImageClassification.from_pretrained("dima806/deepfake_vs_real_image_detection")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.model.eval()
    
    def forward(self, image_data: str) -> Dict[str, Any]:
        try:
            # Charger l'image
            if image_data.startswith(('http://', 'https://')):
                response = requests.get(image_data)
                image = Image.open(BytesIO(response.content))
            else:
                image = Image.open(image_data)

            # Convertir en RGB si nécessaire
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Préprocesser l'image
            inputs = self.processor(image, return_tensors="pt").to(self.device)
            
            # Prédiction
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
            # Extraire les résultats
            fake_prob = probabilities[0][0].item()  # Probabilité FAKE
            real_prob = probabilities[0][1].item()  # Probabilité REAL
            
            prediction = "FAKE" if fake_prob > real_prob else "REAL"
            confidence = max(fake_prob, real_prob)
            
            return {
                "prediction": prediction,
                "confidence": round(confidence, 3),
                "fake_probability": round(fake_prob, 3),
                "real_probability": round(real_prob, 3)
            }

        except Exception as e:
            return {"error": f"Erreur lors de l'analyse: {str(e)}"}
        