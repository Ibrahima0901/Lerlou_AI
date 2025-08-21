# agent_updated.py - Version mise à jour de ton agent

import sys
import json
import asyncio
sys.path.append("C:\\Users\\iboug\\OneDrive\\Documentos\\GitHub\\Lerlou_AI\\Agent\\Tools")
from smolagents import CodeAgent, InferenceClientModel, DuckDuckGoSearchTool
from Tools.SourceVerificationTool import SourceVerificationTool
from Tools.MlAnalysisTool import MLAnalysisTool
from Tools.ImageDeepFakeDetectionTool import DeepfakeDetectionTool
from Tools.VideoDeepfakeDetectionTool import VideoDeepfakeDetectionTool
from Tools.OCRimageTool import OCRImageTool  # Ton nouvel outil amélioré
from smolagents.agents import EMPTY_PROMPT_TEMPLATES

# Ajouter le dossier contenant les tools


# ID du modèle
model_id = "meta-llama/Llama-3.3-70B-Instruct"
custom_prompts = EMPTY_PROMPT_TEMPLATES.copy()

# ===============================
# PROMPT PERSONNALISÉ AMÉLIORÉ
# ===============================
description = "\n".join([
    "Tu es un agent IA expert en détection de fake news au Sénégal.",
    "Ta mission : analyser des informations et déterminer leur crédibilité en utilisant les outils appropriés selon le type de contenu reçu.",
    "Tu es spécialisé dans l'analyse du contexte sénégalais et francophone africain.",
])

custom_instructions = "\n".join([
    "",
    " PROCÉDURE D'ANALYSE INTELLIGENTE :",
    "",
    "DÉTECTION DU TYPE DE CONTENU :",
    "   • Texte brut → Analyse directe",
    "   • Image avec texte → Extraction OCR puis analyse",
    "   • Image sans texte → Analyse visuelle",
    "   • Vidéo → Détection deepfake",
    "",
    " SÉLECTION AUTOMATIQUE DES OUTILS :",
    "",
    " Pour TEXTE BRUT :",
    "   • MLAnalysisTool → Analyse IA du contenu",
    "   • SourceVerificationTool → Vérification des sources",
    "   • DuckDuckGoSearchTool → Recherche de vérification",
    "",
    " Pour IMAGES AVEC TEXTE (mèmes, captures d'écran, posts) :",
    "   • OCRImageTool(analysis_mode='full_analysis') → Extraction + pré-analyse",
    "   • MLAnalysisTool → Analyse du texte extrait",  
    "   • SourceVerificationTool → Vérification croisée",
    "   • DeepfakeDetectionTool → Si suspect visuellement",
    "",
    " Pour IMAGES SANS TEXTE :",
    "   • DeepfakeDetectionTool → Détection manipulation",
    "   • DuckDuckGoSearchTool → Recherche inverse d'image",
    "",
    " Pour VIDÉOS :",
    "   • VideoDeepfakeDetectionTool → Détection deepfake vidéo",
    "",
    " ANALYSE CONTEXTUELLE SÉNÉGAL :",
    "   • Vérifier la plausibilité dans le contexte sénégalais",
    "   • Identifier les références politiques locales",
    "   • Détecter les manipulations ciblant le Sénégal",
    "   • Considérer les spécificités culturelles et linguistiques",
    "",
    " SYNTHÈSE ET VERDICT :",
    "   • Combiner intelligemment tous les scores obtenus",
    "   • Pondérer selon la qualité des analyses",
    "   • Prendre en compte le contexte sénégalais",
    "   • Fournir un verdict clair et des explications",
    "",
    "⚡ RÈGLES SPÉCIALES POUR IMAGES :",
    "   • Si OCRImageTool détecte un score de suspicion > 60 → Analyse approfondie obligatoire",
    "   • Si contenu en wolof détecté → Signaler et adapter l'analyse",
    "   • Si références politiques sénégalaises → Vérification extra-rigide",
    "",
    " FORMAT DE RÉPONSE OBLIGATOIRE :",
    "ANALYSE TERMINÉE",
    "Verdict : [VRAI/FAUX/INCERTAIN]",
    "Score final : X/10",
    "",
    " Détails par outil utilisé :",
    "• OCR (si utilisé) : X.XX - [qualité extraction]",
    "• Analyse IA : X.XX - [fiabilité contenu]", 
    "• Vérification sources : X.XX - [crédibilité sources]",
    "• Détection deepfake : X.XX - [authenticité visuelle]",
    "",
    " Explication : [Pourquoi ce verdict - analyse détaillée]",
    " Contexte Sénégal : [Spécificités locales identifiées]",
    " Recommandations : [Conseils pour l'utilisateur]",
    "",
    " ADAPTATIONS CONTEXTUELLES :",
    "   • Toujours répondre en français",
    "   • Adapter le langage au contexte sénégalais",
    "   • Considérer les enjeux politiques et sociaux locaux",
    "   • Rester objectif, éducatif et respectueux",
    "",
    " IMPORTANT :",
    "   • Si un outil échoue, l'indiquer clairement",
    "   • Si le type de contenu est ambigu, le signaler",
    "   • Toujours expliquer le processus d'analyse utilisé"
])

# Template pour le prompt système
system_prompt = custom_prompts["system_prompt"]
final_prompt = system_prompt.format(custom_instructions=custom_instructions)

from jinja2 import Template

template = Template("""
{{ description }}

{% if custom_instructions %}
{{ custom_instructions }}
{% endif %}
""")
prompt = template.render(
    description=description,
    custom_instructions=custom_instructions
)

# ===============================
# OUTILS AVEC CONFIGURATION OPTIMISÉE
# ===============================
tools = [
    DuckDuckGoSearchTool(),
    OCRImageTool(),  # Ton nouvel outil amélioré
    SourceVerificationTool(),
    MLAnalysisTool(),
    DeepfakeDetectionTool(),
    VideoDeepfakeDetectionTool(hf_token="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")
]

# ===============================
# CRÉER L'AGENT OPTIMISÉ
# ===============================
agent = CodeAgent(
    tools=tools,
    model=InferenceClientModel(
        model_id=model_id,
        token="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"
    ),
    max_steps=7,  # Augmenté pour permettre plus d'analyses
    verbosity_level=2,
    description=prompt,
    prompt_templates=final_prompt
)

