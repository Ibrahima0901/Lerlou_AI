# complete_ocr_system.py - Version complète de l'extracteur de texte d'images
import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw, ImageFont
import pytesseract
import easyocr
import base64
import io
import logging
import os
import json
from typing import Union, List, Dict, Optional, Tuple
import re
from pathlib import Path
from datetime import datetime
import time

# Configuration pour SmolagAgent
from smolagents import Tool

class OCRImageTool(Tool):
    """
    Système OCR complet pour extraire du texte depuis des images.
    Optimisé pour la détection de désinformation avec preprocessing avancé.
    """
    
    name = "complete_ocr_extractor"
    description = "Système OCR avancé pour extraire du texte depuis des images avec preprocessing intelligent, support multi-langues, et analyse de qualité détaillée."
    
    inputs = {
        "image_path": {
            "type": "string",
            "description": "Chemin complet vers l'image à analyser ou données base64",
            
        },
        "languages": {
            "type": "string", 
            "description": "Langues séparées par virgules (fr,en,ar,es,de,it,ru,zh,ja,ko)",
            "default": "fr,en",
            "nullable": True
        },
        "quality_mode": {
            "type": "string",
            "description": "Mode de qualité: 'fast' (rapide), 'balanced' (équilibré), 'high' (haute qualité), 'extreme' (qualité maximale)",
            "default": "balanced",
            "nullable": True
        },
        "image_type": {
            "type": "string",
            "description": "Type d'image: 'screenshot' (capture d'écran), 'photo' (photo), 'document' (document), 'meme' (mème), 'auto' (détection automatique)",
            "default": "auto",
            "nullable": True
        }
    }
    
    output_type = "string"
    
    def __init__(self):
        super().__init__()
        self.setup_logging()
        self.easyocr_readers = {}  # Cache des readers EasyOCR
        self.performance_stats = {}
        
        # Langues supportées avec leurs codes
        self.language_codes = {
            'fr': 'fra', 'en': 'eng', 'ar': 'ara', 'es': 'spa', 'de': 'deu',
            'it': 'ita', 'ru': 'rus', 'zh': 'chi_sim', 'ja': 'jpn', 'ko': 'kor',
            'pt': 'por', 'nl': 'nld', 'tr': 'tur', 'hi': 'hin', 'th': 'tha'
        }
        
        # Configuration Tesseract optimisée par type d'image
        self.tesseract_configs = {
            'screenshot': '--oem 3 --psm 6',
            'photo': '--oem 3 --psm 3',
            'document': '--oem 3 --psm 1',
            'meme': '--oem 3 --psm 6',
            'default': '--oem 3 --psm 6'
        }
    
    def setup_logging(self):
        """Configure le système de logging."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger('CompleteOCR')
        
        # Créer dossier de logs si nécessaire
        os.makedirs('logs', exist_ok=True)
        
        # Handler pour fichier
        file_handler = logging.FileHandler('logs/ocr_extraction.log')
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(file_formatter)
        self.logger.addHandler(file_handler)
    
    def detect_image_type(self, image: np.ndarray) -> str:
        """
        Détecte automatiquement le type d'image pour optimiser l'OCR.
        
        Args:
            image: Image en format numpy array
            
        Returns:
            Type détecté: 'screenshot', 'photo', 'document', 'meme'
        """
        height, width = image.shape[:2]
        
        # Analyser les caractéristiques de l'image
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Calculer des métriques
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (height * width)
        
        # Analyser la distribution des couleurs
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_peaks = len([i for i in range(1, 255) if hist[i] > hist[i-1] and hist[i] > hist[i+1]])
        
        # Ratio d'aspect
        aspect_ratio = width / height
        
        # Logique de détection
        if aspect_ratio > 1.5 and edge_density < 0.1 and hist_peaks < 10:
            return 'screenshot'  # Capture d'écran typique
        elif edge_density > 0.3:
            return 'photo'  # Photo avec beaucoup de détails
        elif hist_peaks < 5 and edge_density < 0.05:
            return 'document'  # Document scanné
        elif aspect_ratio < 1.5 and hist_peaks > 15:
            return 'meme'  # Mème coloré
        else:
            return 'screenshot'  # Par défaut
    
    def advanced_preprocessing(self, image: np.ndarray, quality_mode: str, image_type: str) -> List[np.ndarray]:
        """
        Preprocessing avancé adaptatif selon le mode de qualité et le type d'image.
        
        Args:
            image: Image source
            quality_mode: Mode de qualité ('fast', 'balanced', 'high', 'extreme')
            image_type: Type d'image détecté
            
        Returns:
            Liste d'images préprocessées
        """
        processed_images = []
        
        # Conversion en niveaux de gris
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        height, width = gray.shape
        
        # Preprocessing de base (tous les modes)
        if height < 400 or width < 400:
            scale_factor = max(400/height, 400/width, 1.5)
            new_height = int(height * scale_factor)
            new_width = int(width * scale_factor)
            resized = cv2.resize(gray, (new_width, new_width), interpolation=cv2.INTER_CUBIC)
        else:
            resized = gray.copy()
        
        processed_images.append(resized)
        
        if quality_mode == 'fast':
            # Mode rapide - preprocessing minimal
            enhanced = cv2.convertScaleAbs(resized, alpha=1.1, beta=5)
            processed_images.append(enhanced)
        
        elif quality_mode == 'balanced':
            # Mode équilibré - bon compromis vitesse/qualité
            
            # Amélioration du contraste adaptatif
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            enhanced = clahe.apply(resized)
            processed_images.append(enhanced)
            
            # Seuillage adaptatif pour texte
            if image_type in ['screenshot', 'document']:
                adaptive_thresh = cv2.adaptiveThreshold(
                    resized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
                )
                processed_images.append(adaptive_thresh)
        
        elif quality_mode == 'high':
            # Mode haute qualité - preprocessing avancé
            
            # Débruitage
            try:
                denoised = cv2.fastNlMeansDenoising(resized, h=10)
            except:
                denoised = resized
            
            # Amélioration du contraste
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
            enhanced = clahe.apply(denoised)
            processed_images.append(enhanced)
            
            # Seuillage Otsu
            _, otsu_thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            processed_images.append(otsu_thresh)
            
            # Seuillage adaptatif
            adaptive_thresh = cv2.adaptiveThreshold(
                enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 8
            )
            processed_images.append(adaptive_thresh)
            
            # Morphologie pour nettoyer
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
            morph_cleaned = cv2.morphologyEx(otsu_thresh, cv2.MORPH_CLOSE, kernel)
            processed_images.append(morph_cleaned)
        
        elif quality_mode == 'extreme':
            # Mode qualité maximale - tous les traitements
            
            # Super-resolution simulation
            upscaled = cv2.resize(resized, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
            
            # Débruitage avancé
            try:
                denoised = cv2.fastNlMeansDenoising(upscaled, h=8, templateWindowSize=7, searchWindowSize=21)
            except:
                denoised = upscaled
            
            # Amélioration du contraste multi-échelle
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            enhanced = clahe.apply(denoised)
            processed_images.append(enhanced)
            
            # Multiples seuillages
            _, otsu_thresh = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            processed_images.append(otsu_thresh)
            
            adaptive_mean = cv2.adaptiveThreshold(
                enhanced, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 15, 8
            )
            processed_images.append(adaptive_mean)
            
            adaptive_gaussian = cv2.adaptiveThreshold(
                enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 8
            )
            processed_images.append(adaptive_gaussian)
            
            # Sharpening
            kernel_sharpen = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2.filter2D(enhanced, -1, kernel_sharpen)
            processed_images.append(sharpened)
            
            # Morphologie avancée
            for kernel_size in [(2,2), (3,3)]:
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
                opened = cv2.morphologyEx(otsu_thresh, cv2.MORPH_OPEN, kernel)
                processed_images.append(opened)
        
        self.logger.info(f"Preprocessing {quality_mode}: {len(processed_images)} images générées pour type {image_type}")
        return processed_images
    
    def initialize_easyocr(self, languages: List[str]) -> bool:
        """Initialise EasyOCR pour les langues spécifiées."""
        lang_key = ','.join(sorted(languages))
        
        if lang_key not in self.easyocr_readers:
            try:
                self.easyocr_readers[lang_key] = easyocr.Reader(languages, gpu=False)
                self.logger.info(f"EasyOCR initialisé pour: {languages}")
                return True
            except Exception as e:
                self.logger.error(f"Erreur initialisation EasyOCR: {e}")
                return False
        
        return True
    
    def extract_with_tesseract(self, image: np.ndarray, languages: List[str], image_type: str) -> Dict:
        """
        Extraction avec Tesseract OCR optimisée.
        
        Returns:
            Dict avec résultats d'extraction
        """
        try:
            # Configuration adaptée au type d'image
            config = self.tesseract_configs.get(image_type, self.tesseract_configs['default'])
            
            # Langues Tesseract
            tesseract_langs = [self.language_codes.get(lang, lang) for lang in languages]
            lang_code = '+'.join(tesseract_langs)
            config += f' -l {lang_code}'
            
            # Extraction avec données détaillées
            start_time = time.time()
            
            data = pytesseract.image_to_data(
                image, 
                config=config, 
                output_type=pytesseract.Output.DICT
            )
            
            extraction_time = time.time() - start_time
            
            # Analyse des résultats
            words = []
            confidences = []
            bounding_boxes = []
            
            for i in range(len(data['text'])):
                word = data['text'][i].strip()
                conf = int(data['conf'][i]) if data['conf'][i] != '-1' else 0
                
                # Filtrer selon la confiance et longueur
                if word and conf > 25 and len(word) > 1:
                    words.append(word)
                    confidences.append(conf)
                    
                    # Bounding box
                    x, y, w, h = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
                    bounding_boxes.append((x, y, x+w, y+h))
            
            text = ' '.join(words)
            avg_confidence = np.mean(confidences) if confidences else 0
            
            return {
                'text': text,
                'confidence': avg_confidence,
                'method': 'tesseract',
                'word_count': len(words),
                'extraction_time': extraction_time,
                'bounding_boxes': bounding_boxes,
                'raw_confidences': confidences
            }
            
        except Exception as e:
            self.logger.error(f"Erreur Tesseract: {e}")
            return {
                'text': '', 
                'confidence': 0, 
                'method': 'tesseract', 
                'error': str(e),
                'extraction_time': 0,
                'word_count': 0
            }
    
    def extract_with_easyocr(self, image: np.ndarray, languages: List[str]) -> Dict:
        """
        Extraction avec EasyOCR.
        
        Returns:
            Dict avec résultats d'extraction
        """
        lang_key = ','.join(sorted(languages))
        
        if lang_key not in self.easyocr_readers:
            if not self.initialize_easyocr(languages):
                return {
                    'text': '', 
                    'confidence': 0, 
                    'method': 'easyocr', 
                    'error': 'EasyOCR non disponible',
                    'extraction_time': 0,
                    'word_count': 0
                }
        
        try:
            start_time = time.time()
            
            results = self.easyocr_readers[lang_key].readtext(image, detail=1)
            
            extraction_time = time.time() - start_time
            
            texts = []
            confidences = []
            bounding_boxes = []
            
            for (bbox, text, confidence) in results:
                if confidence > 0.25 and len(text.strip()) > 1:  # Seuil de confiance
                    texts.append(text.strip())
                    confidences.append(confidence * 100)
                    
                    # Convertir bbox en format (x1, y1, x2, y2)
                    x_coords = [point[0] for point in bbox]
                    y_coords = [point[1] for point in bbox]
                    bounding_boxes.append((min(x_coords), min(y_coords), max(x_coords), max(y_coords)))
            
            full_text = ' '.join(texts)
            avg_confidence = np.mean(confidences) if confidences else 0
            
            return {
                'text': full_text,
                'confidence': avg_confidence,
                'method': 'easyocr',
                'word_count': len(texts),
                'extraction_time': extraction_time,
                'bounding_boxes': bounding_boxes,
                'raw_confidences': confidences
            }
            
        except Exception as e:
            self.logger.error(f"Erreur EasyOCR: {e}")
            return {
                'text': '', 
                'confidence': 0, 
                'method': 'easyocr', 
                'error': str(e),
                'extraction_time': 0,
                'word_count': 0
            }
    
    def load_image(self, image_input: str) -> Optional[np.ndarray]:
        """
        Charge une image depuis différents formats.
        
        Args:
            image_input: Chemin fichier, URL, ou base64
            
        Returns:
            Image en format numpy array
        """
        try:
            if os.path.exists(image_input):
                # Fichier local
                image = cv2.imread(image_input)
                if image is None:
                    # Essayer avec PIL pour formats spéciaux
                    pil_image = Image.open(image_input)
                    image = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            
            elif image_input.startswith(('http://', 'https://')):
                # URL (nécessiterait requests)
                raise ValueError("Support URL pas encore implémenté")
            
            else:
                # Base64
                try:
                    image_data = base64.b64decode(image_input)
                    image = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
                except:
                    raise ValueError("Format base64 invalide")
            
            if image is None:
                raise ValueError("Impossible de décoder l'image")
            
            # Vérifier la taille (limite de sécurité)
            height, width = image.shape[:2]
            if height > 5000 or width > 5000:
                self.logger.warning(f"Image très grande ({width}x{height}), redimensionnement")
                scale = min(5000/width, 5000/height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
            
            return image
            
        except Exception as e:
            self.logger.error(f"Erreur chargement image: {e}")
            return None
    
    def post_process_text(self, text: str, languages: List[str]) -> str:
        """
        Post-processing avancé du texte extrait.
        
        Args:
            text: Texte brut
            languages: Langues détectées
            
        Returns:
            Texte nettoyé et normalisé
        """
        if not text:
            return ""
        
        # Supprimer les caractères de contrôle
        text = re.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', text)
        
        # Correction des erreurs OCR communes
        corrections = {
            r'\b0\b': 'O',  # 0 -> O
            r'\b1\b': 'I',  # 1 -> I dans certains contextes
            r'\s+': ' ',    # Espaces multiples
            r'([a-z])([A-Z])': r'\1 \2',  # Mots collés
        }
        
        for pattern, replacement in corrections.items():
            text = re.sub(pattern, replacement, text)
        
        # Normalisation selon les langues
        if 'ar' in languages:
            # Normalisation arabe
            text = re.sub(r'[\u064B-\u065F\u0670\u0640]', '', text)  # Supprimer diacritiques
        
        if 'fr' in languages:
            # Correction accents français
            text = text.replace('a`', 'à').replace('e`', 'è')
        
        # Supprimer les espaces en début/fin
        text = text.strip()
        
        return text
    
    def analyze_extraction_quality(self, results: List[Dict]) -> Dict:
        """
        Analyse la qualité des extractions pour choisir la meilleure.
        
        Args:
            results: Liste des résultats d'extraction
            
        Returns:
            Analyse de qualité et recommandations
        """
        if not results:
            return {'best_result': None, 'quality_score': 0}
        
        # Scorer chaque résultat
        scored_results = []
        
        for result in results:
            score = 0
            text = result.get('text', '')
            confidence = result.get('confidence', 0)
            word_count = result.get('word_count', 0)
            
            # Critères de qualité
            score += min(confidence, 100) * 0.4  # Confiance OCR (40%)
            score += min(word_count * 2, 50) * 0.3  # Nombre de mots (30%)
            score += min(len(text), 500) * 0.1  # Longueur texte (10%)
            
            # Bonus pour cohérence du texte
            if text:
                # Ratio lettres/total
                letter_ratio = len(re.findall(r'[a-zA-ZÀ-ÿ]', text)) / len(text)
                score += letter_ratio * 20  # 20% max
                
                # Penalty pour caractères isolés
                isolated_chars = len(re.findall(r'\b[a-zA-Z]\b', text))
                score -= isolated_chars * 2
            
            result['quality_score'] = max(0, score)
            scored_results.append(result)
        
        # Trier par score
        scored_results.sort(key=lambda x: x['quality_score'], reverse=True)
        best_result = scored_results[0]
        
        return {
            'best_result': best_result,
            'all_results': scored_results,
            'quality_score': best_result['quality_score'],
            'recommendation': self._get_quality_recommendation(best_result['quality_score'])
        }
    
    def _get_quality_recommendation(self, score: float) -> str:
        """Donne une recommandation basée sur le score de qualité."""
        if score >= 80:
            return "Excellente qualité - Texte très fiable"
        elif score >= 60:
            return "Bonne qualité - Texte fiable avec vérification recommandée"
        elif score >= 40:
            return "Qualité moyenne - Vérification manuelle nécessaire"
        elif score >= 20:
            return "Qualité faible - Texte partiellement détecté"
        else:
            return "Qualité très faible - Extraction peu fiable"
    
    def save_extraction_results(self, results: Dict, image_path: str) -> str:
        """
        Sauvegarde les résultats d'extraction pour analyse.
        
        Returns:
            Chemin du fichier de sauvegarde
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"extraction_{timestamp}_{os.path.basename(image_path)}.json"
        filepath = os.path.join('logs', filename)
        
        # Préparer les données pour JSON
        json_data = {
            'timestamp': timestamp,
            'image_path': image_path,
            'results': results,
            'extraction_metadata': {
                'total_time': results.get('total_extraction_time', 0),
                'image_type': results.get('detected_image_type', 'unknown'),
                'quality_mode': results.get('quality_mode', 'unknown')
            }
        }
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)
            return filepath
        except Exception as e:
            self.logger.error(f"Erreur sauvegarde: {e}")
            return ""
    
    def forward(self, image_path: str, languages: str = "fr,en", quality_mode: str = "balanced", image_type: str = "auto") -> str:
        """
        Méthode principale d'extraction complète.
        
        Args:
            image_path: Chemin vers l'image
            languages: Langues à détecter
            quality_mode: Mode de qualité
            image_type: Type d'image
            
        Returns:
            Résultats formatés pour l'agent
        """
        start_time = time.time()
        
        try:
            self.logger.info(f"Début extraction complète: {image_path}")
            
            # Parser les paramètres
            lang_list = [lang.strip() for lang in languages.split(',')]
            
            # Charger l'image
            image = self.load_image(image_path)
            if image is None:
                return f"❌ Erreur: Impossible de charger l'image {image_path}"
            
            # Détection automatique du type d'image
            if image_type == "auto":
                detected_type = self.detect_image_type(image)
            else:
                detected_type = image_type
            
            self.logger.info(f"Type d'image détecté: {detected_type}")
            
            # Preprocessing adaptatif
            processed_images = self.advanced_preprocessing(image, quality_mode, detected_type)
            
            # Extraction avec multiple moteurs
            all_results = []
            
            for i, proc_img in enumerate(processed_images):
                # Tesseract
                tesseract_result = self.extract_with_tesseract(proc_img, lang_list, detected_type)
                tesseract_result['preprocessing_variant'] = i
                all_results.append(tesseract_result)
                
                # EasyOCR (si disponible)
                if i < 2:  # Limiter pour éviter la surcharge
                    easyocr_result = self.extract_with_easyocr(proc_img, lang_list)
                    easyocr_result['preprocessing_variant'] = i
                    all_results.append(easyocr_result)
            
            # Analyse de qualité et sélection du meilleur résultat
            quality_analysis = self.analyze_extraction_quality(all_results)
            best_result = quality_analysis['best_result']
            
            if not best_result or not best_result.get('text'):
                return f"❌ Aucun texte détecté dans l'image {os.path.basename(image_path)}"
            
            # Post-processing du texte
            cleaned_text = self.post_process_text(best_result['text'], lang_list)
            
            total_time = time.time() - start_time
            
            # Préparer les résultats complets
            complete_results = {
                'extracted_text': cleaned_text,
                'best_result': best_result,
                'quality_analysis': quality_analysis,
                'detected_image_type': detected_type,
                'quality_mode': quality_mode,
                'total_extraction_time': total_time,
                'all_results': all_results
            }
            
            # Sauvegarder pour analyse
            log_file = self.save_extraction_results(complete_results, image_path)
            
            # Formatage pour l'agent
            result_text = f"""✅ EXTRACTION COMPLÈTE RÉUSSIE

📄 TEXTE EXTRAIT:
{cleaned_text}

📊 ANALYSE DE QUALITÉ:
• Score de qualité: {quality_analysis['quality_score']:.1f}/100
• Recommandation: {quality_analysis['recommendation']}
• Méthode optimale: {best_result['method'].upper()}
• Confiance OCR: {best_result['confidence']:.1f}%

🔍 MÉTADONNÉES:
• Mots détectés: {best_result['word_count']}
• Type d'image: {detected_type}
• Mode qualité: {quality_mode}
• Langues: {languages}
• Temps d'extraction: {total_time:.2f}s
• Variantes testées: {len(processed_images)}

📁 LOG: {os.path.basename(log_file) if log_file else 'Non sauvegardé'}

🎯 Ce texte est maintenant prêt pour l'analyse de désinformation."""
            
            return result_text
            
        except Exception as e:
            self.logger.error(f"Erreur critique dans forward(): {e}")
            return f"❌ Erreur critique lors de l'extraction: {str(e)}"

