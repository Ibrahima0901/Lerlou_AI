import asyncio
import base64
import hashlib
import io
import json
from datetime import datetime
from typing import Dict, List
import sqlite3
import numpy as np
import pytesseract
from PIL import Image
from smolagents.tools import Tool

SIMILARITY_THRESHOLD = 0.7
DATABASE_PATH = "fakenews_cache.db"

# Sites de référence
REFERENCE_SITES: Dict = {
    'igfm': {
        'url': 'https://igfm.sn',
        'name': "IGFM - Infos Générales sur l'Afrique et le Monde",
        'credibility': 0.9
    },
    'africa_check': {
        'url': 'https://africacheck.org',
        'name': 'Africa Check - Fact-checking',
        'credibility': 0.95
    }
}

class SourceVerificationTool(Tool):
    """Outil de vérification avec les sources de référence et OCR intégré"""

    name = "source_cross_checker"
    description = """
    Vérifie une information (texte direct ou image base64) en la croisant avec des sources fiables.
    - Texte : vérification classique.
    - Image : extraction OCR puis vérification.
    Retourne un score de concordance avec les sources officielles.
    """
    inputs = {
        "text": {
            "type": "string",
            "description": "Texte à vérifier (optionnel)",
            "nullable": True
        },
        "image_base64": {
            "type": "string",
            "description": "Image encodée en base64 contenant du texte (optionnel)",
            "nullable": True
        }
    }

    output_type = "string"

    def _init_(self):
        super()._init_()
        self._init_database()

    def _init_database(self):
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS articles_cache (
                id INTEGER PRIMARY KEY,
                site TEXT,
                title TEXT,
                content TEXT,
                url TEXT,
                date_scraped TIMESTAMP,
                credibility_weight REAL,
                content_hash TEXT UNIQUE
            )
        ''')
        conn.commit()
        conn.close()

    def _extract_text_from_image(self, image_base64: str) -> str:
        """OCR sur image base64"""
        try:
            image_data = base64.b64decode(image_base64)
            image = Image.open(io.BytesIO(image_data))
            text = pytesseract.image_to_string(image, lang="fra+eng")
            return text.strip()
        except Exception as e:
            return f"[Erreur OCR: {e}]"

    async def forward(self, text: str = None, image_base64: str = None) -> dict:
        """Vérification croisée avec les sources"""
        # Priorité à l'image si fournie
        if image_base64 and not text:
            text = self._extract_text_from_image(image_base64)

        if not text or len(text.strip()) < 10:
            return {
                "error": "Texte trop court pour vérification",
                "source_score": 0.5
            }

        try:
            # Actualiser le cache si nécessaire
            if self._should_refresh_cache():
                await self._refresh_sources_cache()

            recent_articles = self._get_cached_articles()
            if not recent_articles:
                return {
                    "source_score": 0.3,
                    "warning": "Aucun article récent dans le cache",
                    "recommendation": "Vérification manuelle recommandée"
                }

            similarities = []
            matching_articles = []

            for article in recent_articles:
                similarity = self._calculate_basic_similarity(text, article['content'])
                if similarity > SIMILARITY_THRESHOLD:
                    similarities.append(similarity * article['credibility_weight'])
                    matching_articles.append({
                        'title': article['title'][:100] + '...',
                        'site': article['site'],
                        'similarity': round(similarity, 3),
                        'url': article['url']
                    })

            if similarities:
                source_score = min(np.mean(similarities) * 1.2, 1.0)
                confidence = "Élevée" if len(matching_articles) >= 2 else "Moyenne"
            else:
                source_score = 0.2
                confidence = "Faible"

            return {
                "source_score": round(source_score, 3),
                "matching_articles_count": len(matching_articles),
                "matching_articles": matching_articles[:3],
                "confidence_level": confidence,
                "sources_checked": list(REFERENCE_SITES.keys()),
                "verification_timestamp": datetime.now().isoformat(),
                "text_used": text[:300] + ("..." if len(text) > 300 else ""),
                "source_type": "image" if image_base64 else "text"
            }

        except Exception as e:
            return {
                "error": str(e),
                "source_score": 0.5,
                "fallback": True
            }

    def _calculate_basic_similarity(self, text1: str, text2: str) -> float:
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        if not words1 or not words2:
            return 0.0
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        return len(intersection) / len(union) if union else 0.0

    def _should_refresh_cache(self) -> bool:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT COUNT(*) FROM articles_cache
            WHERE date_scraped > datetime('now', '-2 hours')
        ''')
        recent_count = cursor.fetchone()[0]
        conn.close()
        return recent_count < 5

    async def _refresh_sources_cache(self):
        """Simule récupération des articles récents"""
        print("Actualisation du cache des sources...")
        mock_articles = [
            {
                'site': 'igfm',
                'title': 'Actualités du jour - IGFM',
                'content': 'Informations générales sur l\'actualité sénégalaise et africaine.',
                'url': 'https://igfm.sn/actualites',
                'credibility': 0.9
            },
            {
                'site': 'africa_check',
                'title': 'Fact-checking Africa Check',
                'content': 'Vérification des faits et lutte contre la désinformation en Afrique.',
                'url': 'https://africacheck.org/fact-checks',
                'credibility': 0.95
            }
        ]
        for article in mock_articles:
            self._save_article(
                article['site'],
                article['title'],
                article['content'],
                article['url'],
                article['credibility']
            )

    def _save_article(self, site: str, title: str, content: str, url: str, credibility: float):
        content_hash = hashlib.md5(content.encode()).hexdigest()
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO articles_cache
                (site, title, content, url, date_scraped, credibility_weight, content_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (site, title, content, url, datetime.now(), credibility, content_hash))
            conn.commit()
        except sqlite3.IntegrityError:
            pass
        finally:
            conn.close()

    def _get_cached_articles(self) -> List[Dict]:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT site, title, content, url, credibility_weight
            FROM articles_cache
            WHERE date_scraped > datetime('now', '-24 hours')
            ORDER BY date_scraped DESC
            LIMIT 50
        ''')
        articles = []
        for row in cursor.fetchall():
            articles.append({
                'site': row[0],
                'title': row[1],
                'content': row[2],
                'url': row[3],
                'credibility_weight': row[4]
            })
        conn.close()
        return articles