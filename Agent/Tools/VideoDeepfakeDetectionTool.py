import requests
import tempfile
import os
import cv2
from PIL import Image
import base64
from smolagents.tools import Tool
from  smolagents import ToolCallingAgent
from smolagents.tools import BaseTool
import json
class VideoDeepfakeDetectionTool(Tool):
    name = "video_deepfake_detector"
    description = """
    Détecte si une vidéo contient des deepfakes en analysant les frames via l'API Hugging Face.
    Args:
        video_data (str): Chemin vers la vidéo, URL ou vidéo encodée en base64.
    Returns:
        string: Résultat avec 'prediction' globale, 'confidence', et détails par frame
    """
    
    # Définition des inputs (doivent correspondre aux arguments de forward)
    inputs = {
        "video_data": {
            "type": "string",
            "description": "Chemin vers la vidéo, URL ou vidéo encodée en base64"
        }
    }
    
    output_type = "string"

    def __init__(self, hf_token: str):
        super().__init__()
        self.api_url = "https://api-inference.huggingface.co/models/tayyabimam/Deepfake"
        self.headers = {"Authorization": f"Bearer {hf_token}"}

    def _download_video(self, url: str) -> str:
        """Télécharge la vidéo depuis une URL"""
        response = requests.get(url, stream=True)
        response.raise_for_status()
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        for chunk in response.iter_content(chunk_size=8192):
            temp_file.write(chunk)
        temp_file.close()
        return temp_file.name

    def _extract_frames(self, video_path: str, frame_interval: int = 30, max_frames: int = 50):
        """Extrait des frames d'une vidéo"""
        frames = []
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise Exception("Impossible d'ouvrir la vidéo")
        
        frame_count, extracted_count = 0, 0
        while cap.isOpened() and extracted_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(frame_rgb)
                frames.append(pil_image)
                extracted_count += 1
            frame_count += 1
        cap.release()
        return frames

    def _analyze_frame_api(self, image: Image.Image) -> dict:
        """Envoie une image à l'API Hugging Face pour détection deepfake"""
        # Convertir image en bytes
        buffered = tempfile.NamedTemporaryFile(delete=False, suffix='.jpg')
        image.save(buffered.name, format="JPEG")
        with open(buffered.name, "rb") as f:
            img_bytes = f.read()
        os.unlink(buffered.name)

        response = requests.post(self.api_url, headers=self.headers, data=img_bytes)
        
        if response.status_code != 200:
            return {"error": f"API error {response.status_code}: {response.text}"}

        try:
            result = response.json()
            return json.dumps(result, ensure_ascii=False)
        except Exception as e:
            return {"error": f"Erreur parsing API: {str(e)}"}

    def forward(self, video_data: str) -> str:
        """Méthode appelée par smolagents"""
        temp_video_path = None
        try:
            # Récupération de la vidéo
            if video_data.startswith(('http://', 'https://')):
                temp_video_path = self._download_video(video_data)
                video_path_to_use = temp_video_path
            elif os.path.exists(video_data):
                video_path_to_use = video_data
            else:
                # Si base64
                video_bytes = base64.b64decode(video_data)
                temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
                temp_file.write(video_bytes)
                temp_file.close()
                video_path_to_use = temp_file.name
                temp_video_path = video_path_to_use

            # Extraction des frames
            frames = self._extract_frames(video_path_to_use)
            if not frames:
                return {"error": "Aucune frame extraite."}

            # Analyse via API
            results = []
            for frame in frames:
                result = self._analyze_frame_api(frame)
                results.append(result)

            return (results)

        except Exception as e:
            return {"error": f"Erreur: {str(e)}"}
        finally:
            if temp_video_path and os.path.exists(temp_video_path):
                os.unlink(temp_video_path)

