# improved_ocr_tools.py - OCR amélioré pour fake news
import base64
import io
import re
import json
import cv2
import numpy as np
from datetime import datetime
from typing import Optional, Dict, Any, Tuple
import logging

from PIL import Image, ImageEnhance, ImageFilter
import pytesseract
import torch
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from smolagents.tools import Tool
import sqlite3
import hashlib

# Configuration logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLAnalysisTool(Tool):
    """Outil ML avec OCR avancé pour analyse d'images contenant du texte"""

    name = "ml_analyzer"
    description = """
    Analyse avancée d'informations avec OCR optimisé:
    - Texte direct: analyse ML directe
    - Image base64: OCR multi-étapes puis analyse ML
    - Preprocessing intelligent selon le type d'image
    - Support multi-langues (français, anglais, arabe)
    """
    
    inputs = {
        "text": {
            "type": "string",
            "description": "Texte à analyser directement",
            "nullable": True
        },
        "image_base64": {
            "type": "string", 
            "description": "Image encodée en base64 contenant du texte",
            "nullable": True
        },
        "language": {
            "type": "string",
            "description": "Langue principale du texte (fr, en, ar)",
            "default": "fr",
            "nullable": True
        }
    }

    output_type = "string"

    def __init__(self):
        super().__init__()
        self.classifier = None
        self.model_loaded = False
        self.ocr_cache = {}
        
        # Configuration OCR optimisée
        self.tesseract_configs = {
            'screenshot': '--oem 3 --psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789àéèêëîïôöùûüÿçÀÉÈÊËÎÏÔÖÙÛÜŸÇ.,!?;:()[]"\' ',
            'social_media': '--oem 3 --psm 6',
            'document': '--oem 3 --psm 1',
            'default': '--oem 3 --psm 6'
        }
        
        self.language_codes = {
            'fr': 'fra',
            'en': 'eng', 
            'ar': 'ara',
            'es': 'spa'
        }

    def _load_ml_model(self):
        import os
        import gdown
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        # ID Google Drive du dossier compressé de ton modèle
        file_id = "1KTjZwMaNVLd8zabu_axjgCxnVNjLVL7F"  # Remplace par l'ID de ton zip ou dossier partagé
        output_zip = "fake-news-bert.zip"

        # Télécharger le modèle si pas déjà présent
        if not os.path.exists("fake-news-bert"):
            url = f"https://drive.google.com/uc?id={file_id}"
            gdown.download(url, output_zip, quiet=False)
            
            # Décompresser le zip
            import zipfile
            with zipfile.ZipFile(output_zip, 'r') as zip_ref:
                zip_ref.extractall("fake-news-bert")

# Chemin vers le checkpoint
        """Charge le modèle ML avec fallback"""
        #Telecharger le modele en locale
        #MODEL_PATH = "C:\\Users\\iboug\\OneDrive\\Documentos\\GitHub\\test\\content\\fake-news-bert-model\\checkpoint-5245"

        if self.model_loaded:
            return
            
        try:
            # Tentative avec modèle custom
            #MODEL_PATH = "C:\\Users\\iboug\\OneDrive\\Documentos\\GitHub\\test\\content\\fake-news-bert-model\\checkpoint-5245"
            MODEL_PATH="fake-news-bert/checkpoint-5245"
            tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
            model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
            
            self.classifier = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
            logger.info(" Modèle custom chargé")
            
        except Exception as e:
            logger.warning(f" Modèle custom indisponible: {e}")
            # Fallback vers modèle générique
            self.classifier = pipeline(
                "text-classification",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                device=-1
            )
            logger.info(" Modèle fallback chargé")
        
        self.model_loaded = True

    def _validate_base64_image(self, image_base64: str) -> bool:
        """Valide le format base64 de l'image"""
        try:
            # Supprimer le préfixe data:image si présent
            if image_base64.startswith('data:image'):
                image_base64 = image_base64.split(',')[1]
            
            # Tenter de décoder
            image_data = base64.b64decode(image_base64, validate=True)
            
            # Vérifier que c'est bien une image
            try:
                Image.open(io.BytesIO(image_data))
                return True
            except:
                return False
                
        except Exception as e:
            logger.error(f" Base64 invalide: {e}")
            return False

    def _preprocess_image_for_ocr(self, image: Image.Image) -> list:
        """Preprocessing avancé pour optimiser l'OCR"""
        # Convertir en array numpy
        img_array = np.array(image)
        
        # Convertir en BGR pour OpenCV
        if len(img_array.shape) == 3:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_array
        
        processed_versions = []
        
        # Version 1: Image originale redimensionnée
        height, width = img_bgr.shape[:2]
        if height < 300 or width < 300:
            scale_factor = max(300/height, 300/width, 1.5)
            new_height = int(height * scale_factor)
            new_width = int(width * scale_factor)
            resized = cv2.resize(img_bgr, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        else:
            resized = img_bgr.copy()
        
        processed_versions.append(('original_resized', resized))
        
        # Version 2: Niveaux de gris avec amélioration du contraste
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        enhanced = clahe.apply(gray)
        processed_versions.append(('enhanced_contrast', enhanced))
        
        # Version 3: Seuillage adaptatif
        adaptive_thresh = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        processed_versions.append(('adaptive_threshold', adaptive_thresh))
        
        # Version 4: Seuillage Otsu
        _, otsu_thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        processed_versions.append(('otsu_threshold', otsu_thresh))
        
        # Version 5: Débruitage + seuillage
        try:
            denoised = cv2.fastNlMeansDenoising(gray, h=10)
            _, clean_thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            processed_versions.append(('denoised_threshold', clean_thresh))
        except:
            pass
        
        return processed_versions

    def _extract_text_with_advanced_ocr(self, image_base64: str, language: str = 'fr') -> Dict[str, Any]:
        """OCR avancé avec multiple tentatives"""
        # Vérifier le cache
        cache_key = hashlib.md5(image_base64.encode()).hexdigest()
        if cache_key in self.ocr_cache:
            return self.ocr_cache[cache_key]
        
        try:
            # Validation base64
            if not self._validate_base64_image(image_base64):
                return {
                    'text': '',
                    'confidence': 0,
                    'error': 'Format base64 invalide'
                }
            
            # Décodage image
            if image_base64.startswith('data:image'):
                image_base64 = image_base64.split(',')[1]
            
            image_data = base64.b64decode(image_base64)
            image = Image.open(io.BytesIO(image_data))
            
            # Preprocessing multiple
            processed_versions = self._preprocess_image_for_ocr(image)
            
            best_result = {
                'text': '',
                'confidence': 0,
                'method': 'none'
            }
            
            # Configuration langue
            lang_code = self.language_codes.get(language, 'fra')
            
            # Tester chaque version preprocessée
            for version_name, processed_img in processed_versions:
                try:
                    # Tesseract avec configuration optimisée
                    config = f'--oem 3 --psm 6 -l {lang_code}'
                    
                    # Extraction avec données de confiance
                    data = pytesseract.image_to_data(
                        processed_img,
                        config=config,
                        output_type=pytesseract.Output.DICT
                    )
                    
                    # Filtrer et assembler le texte
                    words = []
                    confidences = []
                    
                    for i in range(len(data['text'])):
                        word = data['text'][i].strip()
                        conf = int(data['conf'][i]) if data['conf'][i] != '-1' else 0
                        
                        if word and len(word) > 1 and conf > 30:
                            words.append(word)
                            confidences.append(conf)
                    
                    if words:
                        text = ' '.join(words)
                        avg_confidence = np.mean(confidences)
                        
                        # Garder le meilleur résultat
                        if avg_confidence > best_result['confidence'] and len(text) > len(best_result['text']):
                            best_result = {
                                'text': text,
                                'confidence': avg_confidence,
                                'method': version_name,
                                'word_count': len(words)
                            }
                
                except Exception as e:
                    logger.warning(f"Erreur OCR version {version_name}: {e}")
                    continue
            
            # Post-processing du texte
            if best_result['text']:
                best_result['text'] = self._post_process_text(best_result['text'], language)
            
            # Mettre en cache
            self.ocr_cache[cache_key] = best_result
            
            return best_result
            
        except Exception as e:
            logger.error(f" Erreur OCR critique: {e}")
            return {
                'text': '',
                'confidence': 0,
                'error': str(e)
            }

    def _post_process_text(self, text: str, language: str) -> str:
        """Nettoyage et correction du texte OCR"""
        if not text:
            return ""
        
        # Supprimer caractères de contrôle
        text = re.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', text)
        
        # Corrections OCR communes
        corrections = {
            r'\s+': ' ',  # Espaces multiples
            r'([a-z])([A-Z])': r'\1 \2',  # Mots collés
            r'\b0\b': 'O',  # Confusion 0/O
            r'\bl\b': 'I',  # Confusion l/I
        }
        
        for pattern, replacement in corrections.items():
            text = re.sub(pattern, replacement, text)
        
        # Corrections spécifiques par langue
        if language == 'fr':
            # Accents français
            text = text.replace('a`', 'à').replace('e`', 'è').replace('u`', 'ù')
        
        return text.strip()

    def _analyze_with_ml(self, text: str) -> Dict[str, Any]:
        """Analyse ML du texte extrait"""
        self._load_ml_model()
        
        try:
            # Prédiction
            result = self.classifier(text[:512])
            prediction = result[0] if isinstance(result, list) else result
            
            # Normaliser le score selon le label
            if prediction.get('label') in ['REAL', 'POSITIVE', 'VRAI']:
                credibility_score = prediction['score']
            elif prediction.get('label') in ['FAKE', 'NEGATIVE', 'FAUX']:
                credibility_score = 1 - prediction['score']
            else:
                credibility_score = 0.5
            
            # Features linguistiques
            text_features = self._analyze_linguistic_features(text)
            
            # Score final pondéré
            final_score = (credibility_score * 0.7) + (text_features['credibility_indicators'] * 0.3)
            
            return {
                'credibility_score': round(min(max(final_score, 0), 1), 3),
                'ml_confidence': round(prediction.get('score', 0.5), 3),
                'predicted_label': prediction.get('label', 'UNKNOWN'),
                'linguistic_features': text_features,
                'model_version': 'improved_v2'
            }
            
        except Exception as e:
            logger.error(f" Erreur analyse ML: {e}")
            return {
                'credibility_score': 0.5,
                'error': str(e),
                'fallback': True
            }

    def _analyze_linguistic_features(self, text: str) -> Dict[str, Any]:
        """Analyse des caractéristiques linguistiques"""
        if not text:
            return {'credibility_indicators': 0.5}
        
        features = {
            'length': len(text),
            'word_count': len(text.split()),
            'sentence_count': len(re.split(r'[.!?]+', text)),
            'has_sources': bool(re.search(r'(selon|d\'après|source|rapporte|cite)', text.lower())),
            'has_quotes': bool(re.search(r'[\"«»""]', text)),
            'has_dates': bool(re.search(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}', text)),
            'has_locations': bool(re.search(r'(dakar|sénégal|afrique|mali|niger)', text.lower())),
            'exclamation_ratio': text.count('!') / len(text) if text else 0,
            'caps_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
            'question_ratio': text.count('?') / len(text) if text else 0
        }
        
        # Indicateurs de crédibilité
        credibility_indicators = []
        credibility_indicators.append(1 if features['has_sources'] else 0)
        credibility_indicators.append(1 if features['has_quotes'] else 0) 
        credibility_indicators.append(1 if features['has_dates'] else 0)
        credibility_indicators.append(1 if features['word_count'] > 20 else 0)
        credibility_indicators.append(1 if features['caps_ratio'] < 0.3 else 0)
        credibility_indicators.append(1 if features['exclamation_ratio'] < 0.05 else 0)
        
        features['credibility_indicators'] = sum(credibility_indicators) / len(credibility_indicators)
        
        return features

    def forward(self, text: str = None, image_base64: str = None, language: str = 'fr') -> str:
        """Méthode principale d'analyse"""
        start_time = datetime.now()
        
        # Déterminer la source d'entrée
        if image_base64 and not text:
            # Extraction OCR
            logger.info(" Extraction OCR en cours...")
            ocr_result = self._extract_text_with_advanced_ocr(image_base64, language)
            
            if ocr_result.get('error'):
                return json.dumps({
                    'status': 'error',
                    'message': f" Erreur OCR: {ocr_result['error']}",
                    'timestamp': start_time.isoformat()
                }, ensure_ascii=False, indent=2)
            
            text = ocr_result['text']
            ocr_info = {
                'confidence': ocr_result.get('confidence', 0),
                'method': ocr_result.get('method', 'unknown'),
                'word_count': ocr_result.get('word_count', 0)
            }
        else:
            ocr_info = None
        
        # Vérifier si on a du texte exploitable
        if not text or len(text.strip()) < 10:
            return json.dumps({
                'status': 'insufficient_text',
                'message': ' Texte insuffisant pour l\'analyse (minimum 10 caractères)',
                'extracted_text': text[:100] if text else '',
                'ocr_info': ocr_info,
                'timestamp': start_time.isoformat()
            }, ensure_ascii=False, indent=2)
        
        # Analyse ML
        logger.info("Analyse ML en cours...")
        ml_analysis = self._analyze_with_ml(text)
        
        # Calcul du temps d'exécution
        execution_time = (datetime.now() - start_time).total_seconds()
        
        # Formatage du résultat final
        result = {
            'status': 'success',
            'analysis_result': {
                'credibility_score': ml_analysis['credibility_score'],
                'credibility_level': self._get_credibility_level(ml_analysis['credibility_score']),
                'confidence': ml_analysis.get('ml_confidence', 0.5),
                'predicted_label': ml_analysis.get('predicted_label', 'UNKNOWN')
            },
            'text_analysis': {
                'extracted_text': text[:300] + ('...' if len(text) > 300 else ''),
                'full_length': len(text),
                'linguistic_features': ml_analysis.get('linguistic_features', {})
            },
            'processing_info': {
                'source_type': 'image' if image_base64 else 'text',
                'language': language,
                'execution_time': round(execution_time, 2),
                'ocr_info': ocr_info,
                'model_version': ml_analysis.get('model_version', 'unknown')
            },
            'timestamp': start_time.isoformat()
        }
        
        return json.dumps(result, ensure_ascii=False, indent=2)

    def _get_credibility_level(self, score: float) -> str:
        """Convertit le score en niveau de crédibilité"""
        if score >= 0.8:
            return " TRÈS CRÉDIBLE"
        elif score >= 0.6:
            return " CRÉDIBLE"  
        elif score >= 0.4:
            return "DOUTEUX"
        else:
            return " PEU CRÉDIBLE"


