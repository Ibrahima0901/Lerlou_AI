import gradio as gr
import sys
import json
import asyncio
import os
from datetime import datetime
from typing import Optional, Tuple, Dict, Any
import pandas as pd
from PIL import Image
import tempfile
import time
import smolagents
sys.path.append("C:\\Users\\iboug\\OneDrive\\Documentos\\GitHub\\Lerlou_AI")
# Imports pour votre agent
from smolagents import CodeAgent, InferenceClientModel, DuckDuckGoSearchTool
from Agent.Tools.DuckDuckGoSearchTool import DuckDuckGoSearchTool
from Agent.Tools.SourceVerificationTool import SourceVerificationTool
from Agent.Tools.MlAnalysisTool import MLAnalysisTool
from Agent.Tools.ImageDeepFakeDetectionTool import DeepfakeDetectionTool
from Agent.Tools.VideoDeepfakeDetectionTool import VideoDeepfakeDetectionTool
from Agent.Tools.OCRimageTool import OCRImageTool
from smolagents.agents import EMPTY_PROMPT_TEMPLATES
from jinja2 import Template

# Configuration de votre agent
sys.path.append("C:\\Users\\iboug\\OneDrive\\Documentos\\GitHub\\test\\Agent")

class FakeNewsDetectorInterface:
    def __init__(self):
        self.agent = None
        self.analysis_history = []
        self.setup_agent()
        
    def setup_agent(self):
        """Configuration de l'agent IA"""
        model_id = "meta-llama/Llama-3.3-70B-Instruct"
        hf_token = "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" # A remplacer par ton token
        
        custom_prompts = EMPTY_PROMPT_TEMPLATES.copy()
        
        description = "\n".join([
            "Tu es un agent IA expert en détection de fake news au Sénégal.",
            "Ta mission : analyser des informations et déterminer leur crédibilité en utilisant les outils appropriés selon le type de contenu reçu.",
        ])
        
        custom_instructions = "\n".join([
            "",
            "Utilises les instructions suivantes pour choisir l'outil approprié :",
            "Règles pour choisir l'outil :",
            "1️⃣ Si le contenu est du texte brut :",
            "   -- Utilise MLAnalysisTool pour l'analyse IA",
            "   -- Utilise SourceVerificationTool pour vérifier les sources",
            "2️⃣ Si le contenu est une image :",
            "   -- Utilise DeepfakeDetectionTool pour détecter les images manipulées",
            "3️⃣ Si le contenu est une image contenant du texte (mème, capture d'écran) :",
            "   -- Utilise OCRImageTool pour extraire le texte",
            "   -- Analyse ensuite le texte avec MLAnalysisTool et SourceVerificationTool",
            "4️⃣ Si le contenu est une vidéo :",
            "   -- Utilise VideoDeepfakeDetectionTool pour détecter les deepfakes",
            "",
            "Procédure pour chaque analyse :",
            "-- Détecte d'abord le type de contenu",
            "-- Sélectionne l'outil adéquat automatiquement",
            "-- Effectue l'analyse IA et la vérification croisée",
            "-- Combine intelligemment les scores pour produire un verdict final",
            "-- Fournis un verdict clair et des explications pédagogiques",
            "",
            "Toujours repondre sous le format suivant :",
            "ANALYSE TERMINÉE",
            "Verdict : [VRAI/FAUX/INCERTAIN]",
            "Score final : X/10",
            "Analyse IA : X.XX",
            "Vérification sources : X.XX",
            "Explication : [Pourquoi ce verdict]",
            "Recommandations : [Conseils pour l'utilisateur]",
            "",
            "Toujours répondre en français quel que soit le contenu.",
            "Reste objectif, éducatif et adapte ton langage au contexte sénégalais.",
            "Ne pas hésiter à signaler si le type de contenu est ambigu ou non traité."
        ])
        
        system_prompt = custom_prompts["system_prompt"]
        final_prompt = system_prompt.format(custom_instructions=custom_instructions)
        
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
        
        tools = [
            DuckDuckGoSearchTool(),
            OCRImageTool(),
            SourceVerificationTool(),
            MLAnalysisTool(),
            DeepfakeDetectionTool(),
            VideoDeepfakeDetectionTool(hf_token=hf_token)
        ]
        
        self.agent = CodeAgent(
            tools=tools,
            model=InferenceClientModel(
                model_id=model_id,
                token=hf_token
            ),
            max_steps=5,
            verbosity_level=2,
            description=prompt,
            prompt_templates=final_prompt
        )
    
    def analyze_content(self, 
                       text_input: str, 
                       image_input: Optional[Image.Image], 
                       video_input: Optional[str]) -> Tuple[str, str, str, str]:
        """Analyse le contenu soumis par l'utilisateur"""
        
        print("🔄 Initialisation de l'analyse...")
        
        try:
            # Déterminer le type de contenu
            content_type = self.determine_content_type(text_input, image_input, video_input)
            print(f"📋 Type de contenu détecté: {content_type}")
            
            # Préparer le message pour l'agent
            message = self.prepare_agent_message(text_input, image_input, video_input, content_type)
            print("📝 Préparation du message pour l'agent...")
            
            # Exécuter l'analyse
            print("🔍 Analyse en cours... Cela peut prendre quelques minutes.")
            
            # Exécuter l'agent de manière synchrone
            result = self.run_agent_analysis(message)
            
            print("⚙️ Formatage des résultats...")
            
            # Parser et formater les résultats
            formatted_result = self.format_results(result, content_type)
            
            # Sauvegarder dans l'historique
            self.save_to_history(content_type, message, formatted_result)
            
            print("✅ Analyse terminée!")
            
            return formatted_result
            
        except Exception as e:
            error_msg = f" **Erreur lors de l'analyse:** {str(e)}"
            return error_msg, "Erreur", "N/A", self.get_error_recommendations()
    
    def determine_content_type(self, text: str, image: Optional[Image.Image], video: Optional[str]) -> str:
        """Détermine le type de contenu à analyser"""
        if video:
            return "Vidéo"
        elif image:
            return "Image"
        elif text and text.strip():
            return "Texte"
        else:
            return "Aucun contenu"
    
    def prepare_agent_message(self, text: str, image: Optional[Image.Image], video: Optional[str], content_type: str) -> str:
        """Prépare le message pour l'agent"""
        if content_type == "Vidéo":
            return f"Analyser cette vidéo pour détecter les deepfakes: {video}"
        elif content_type == "Image":
            # Sauvegarder l'image temporairement
            temp_path = self.save_temp_image(image)
            return f"Analyser cette image pour détecter les manipulations: {temp_path}"
        elif content_type == "Texte":
            return f"Analyser ce texte pour détecter les fake news: {text}"
        else:
            return "Aucun contenu à analyser."
    
    def save_temp_image(self, image: Image.Image) -> str:
        """Sauvegarde une image temporairement"""
        temp_dir = tempfile.mkdtemp()
        temp_path = os.path.join(temp_dir, f"temp_image_{int(time.time())}.jpg")
        image.save(temp_path)
        return temp_path
    
    def test_agent(self) -> str:
        """Teste le fonctionnement de l'agent"""
        try:
            test_message = "Test de fonctionnement de l'agent"
            result = self.agent.run(test_message)
            return f"Agent testé avec succès: {str(result)[:200]}..."
        except Exception as e:
            return f"Erreur lors du test de l'agent: {str(e)}"
    
    def run_agent_analysis(self, message: str) -> str:
        """Exécute l'analyse avec l'agent"""
        try:
            print(f"📤 Envoi du message à l'agent: {message[:100]}...")
            
            # Vérifier que l'agent est initialisé
            if self.agent is None:
                return "Erreur: Agent non initialisé"
            
            # Exécuter l'agent
            response = self.agent.run(message)
            
            print("✅ Réponse reçue de l'agent")
            return str(response)
            
        except AttributeError as e:
            error_msg = f" Erreur d'attribut de l'agent: {str(e)}"
            print(error_msg)
            return error_msg
        except Exception as e:
            error_msg = f"Erreur lors de l'exécution de l'agent: {str(e)}"
            print(error_msg)
            return error_msg
    
    def format_results(self, result: str, content_type: str) -> Tuple[str, str, str, str]:
        """Formate les résultats de l'analyse"""
        try:
            # Parser les résultats selon le format attendu
            lines = result.split('\n')
            
            verdict = "INCERTAIN"
            score = "N/A"
            explanation = result
            recommendations = self.get_default_recommendations()
            
            for line in lines:
                if "Verdict :" in line:
                    verdict = line.split("Verdict :")[1].strip()
                elif "Score final :" in line:
                    score = line.split("Score final :")[1].strip()
                elif "Explication :" in line:
                    explanation = line.split("Explication :")[1].strip()
                elif "Recommandations :" in line:
                    recommendations = line.split("Recommandations :")[1].strip()
            
            # Formater le résultat principal
            main_result = f"""
## **RÉSULTAT DE L'ANALYSE**

### **Verdict:** {self.format_verdict(verdict)}
### **Score de fiabilité:** {score}
### **Type de contenu:** {content_type}
###  **Analysé le:** {datetime.now().strftime("%d/%m/%Y à %H:%M")}

---

## **ANALYSE DÉTAILLÉE**
{explanation}

---

## 🔍 **RÉSULTAT COMPLET**
{result}
            """
            
            return main_result, verdict, score, recommendations
            
        except Exception as e:
            return f"Erreur lors du formatage: {str(e)}", "Erreur", "N/A", self.get_error_recommendations()
    
    def format_verdict(self, verdict: str) -> str:
        """Formate le verdict avec des emojis et couleurs"""
        verdict_upper = verdict.upper().strip()
        if "VRAI" in verdict_upper or "FIABLE" in verdict_upper:
            return "**INFORMATION FIABLE**"
        elif "FAUX" in verdict_upper or "FAKE" in verdict_upper:
            return "**FAKE NEWS DÉTECTÉE**"
        else:
            return "**INFORMATION INCERTAINE**"
    
    def get_default_recommendations(self) -> str:
        """Retourne les recommandations par défaut"""
        return """
### **CONSEILS POUR ÉVITER LES FAKE NEWS:**

1. **Vérifiez la source:** Consultez des médias reconnus au Sénégal
2. **Croisez les informations:** Comparez avec plusieurs sources
3. **Méfiez-vous des titres sensationnels**
4. **Vérifiez les dates:** Une vieille info peut être ressortie
5. **Consultez les fact-checkers sénégalais**
        """
    
    def get_error_recommendations(self) -> str:
        """Retourne les recommandations en cas d'erreur"""
        return """
### **ERREUR LORS DE L'ANALYSE**

**Que faire:**
1. Vérifiez que votre contenu est dans un format supporté
2. Réessayez dans quelques minutes
3. Pour du texte, assurez-vous qu'il soit lisible
4. Pour des images, utilisez des formats JPG ou PNG
5. Contactez le support si le problème persiste
        """
    
    def save_to_history(self, content_type: str, message: str, result: str):
        """Sauvegarde l'analyse dans l'historique"""
        self.analysis_history.append({
            "timestamp": datetime.now(),
            "content_type": content_type,
            "message": message[:100] + "..." if len(message) > 100 else message,
            "result": result[1] if isinstance(result, tuple) else "Erreur"  # verdict
        })
    
    def get_history_dataframe(self) -> pd.DataFrame:
        """Retourne l'historique sous forme de DataFrame"""
        if not self.analysis_history:
            return pd.DataFrame(columns=["Date/Heure", "Type", "Contenu", "Verdict"])
        
        df_data = []
        for entry in self.analysis_history[-20:]:  # Dernières 20 analyses
            df_data.append({
                "Date/Heure": entry["timestamp"].strftime("%d/%m/%Y %H:%M"),
                "Type": entry["content_type"],
                "Contenu": entry["message"],
                "Verdict": entry["result"]
            })
        
        return pd.DataFrame(df_data)
    
    def clear_history(self) -> str:
        """Efface l'historique"""
        self.analysis_history = []
        return " Historique effacé avec succès!"

# Initialiser l'interface
detector = FakeNewsDetectorInterface()

# Créer l'interface Gradio
def create_interface():
    # CSS personnalisé pour le thème sénégalais
    custom_css = """
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
    }
    
    .main-header {
        background: linear-gradient(135deg, #00A651 0%, #FFD100 100%);
        padding: 20px;
        border-radius: 10px;
        margin-bottom: 20px;
        color: white;
        text-align: center;
    }
    
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        color: #856404;
    }
    
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        color: #155724;
    }
    
    .error-box {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
        border-radius: 8px;
        padding: 15px;
        margin: 10px 0;
        color: #721c24;
    }
    """
    
    with gr.Blocks(
        theme=gr.themes.Soft(
            primary_hue="green",
            secondary_hue="yellow",
            neutral_hue="slate"
        ),
        css=custom_css,
        title="🇸🇳 Détecteur Fake News Sénégal"
    ) as demo:
        
        # En-tête principal
        gr.HTML("""
        <div class="main-header">
            <h1>🇸🇳 DÉTECTEUR DE FAKE NEWS - SÉNÉGAL</h1>
            <p><strong>Agent IA Intelligent pour la Vérification d'Informations</strong></p>
            <p>Analysez textes, images et vidéos |  Vérification multi-sources | Contexte sénégalais</p>
        </div>
        """)
        
        with gr.Tabs() as tabs:
            
            # onglet principal d'analyse
            with gr.TabItem("🔍 Analyse de Contenu", elem_id="main-tab"):
                gr.HTML("""
                <div class="warning-box">
                    <h3>Comment utiliser cet outil:</h3>
                    <ul>
                        <li><strong> Texte:</strong> Collez l'information à vérifier dans la zone de texte</li>
                        <li><strong> Image:</strong> Uploadez une image suspecte ou contenant du texte</li>
                        <li><strong> Vidéo:</strong> Uploadez une vidéo pour détecter les deepfakes</li>
                        <li><strong> Temps d'analyse:</strong> Comptez 1-3 minutes selon la complexité</li>
                    </ul>
                </div>
                """)
                
                with gr.Row():
                    with gr.Column(scale=2):
                        # Zone de saisie du contenu
                        text_input = gr.Textbox(
                            label="Texte à analyser",
                            placeholder="Collez ici l'information que vous voulez vérifier (article, post Facebook, WhatsApp, etc.)",
                            lines=5,
                            max_lines=10
                        )
                        
                        with gr.Row():
                            image_input = gr.Image(
                                label=" Image à analyser (optionnel)",
                                type="pil"
                            )
                            video_input = gr.Video(
                                label=" Vidéo à analyser (optionnel)"
                            )
                        
                        with gr.Row():
                            analyze_btn = gr.Button(
                                "ANALYSER MAINTENANT",
                                variant="primary",
                                size="lg"
                            )
                            clear_btn = gr.Button(
                                " Effacer",
                                variant="secondary"
                            )
                    
                    with gr.Column(scale=1):
                        # Résumé rapide
                        verdict_display = gr.HTML(
                            label="Verdict",
                            value="<div class='warning-box'>En attente d'analyse...</div>"
                        )
                        
                        score_display = gr.HTML(
                            label=" Score",
                            value="<div class='warning-box'>Score: N/A</div>"
                        )
                
                # Zone des résultats
                with gr.Row():
                    with gr.Column():
                        result_output = gr.Markdown(
                            label=" Résultats de l'analyse",
                            value=" Prêt pour l'analyse. Soumettez votre contenu ci-dessus."
                        )
                
                with gr.Row():
                    recommendations_output = gr.Markdown(
                        label="Recommandations",
                        value=""
                    )
            
            # Onglet historique
            with gr.TabItem(" Historique", elem_id="history-tab"):
                gr.HTML("""
                <div class="success-box">
                    <h3>Historique de vos analyses</h3>
                    <p>Consultez les 20 dernières vérifications effectuées</p>
                </div>
                """)
                
                with gr.Row():
                    refresh_history_btn = gr.Button("Actualiser l'historique")
                    clear_history_btn = gr.Button(" Effacer l'historique", variant="secondary")
                
                history_df = gr.Dataframe(
                    headers=["Date/Heure", "Type", "Contenu", "Verdict"],
                    label="Historique des analyses",
                    interactive=False
                )
                
                history_status = gr.HTML()
            
            # Onglet aide
            with gr.TabItem(" Aide & Informations", elem_id="help-tab"):
                gr.HTML("""
                <div class="success-box">
                    <h2>🇸🇳 À propos du Détecteur Fake News Sénégal</h2>
                    
                    <h3> Notre Mission</h3>
                    <p>Lutter contre la désinformation au Sénégal en fournissant un outil intelligent et accessible à tous les citoyens pour vérifier l'authenticité des informations.</p>
                    
                    <h3> Technologies Utilisées</h3>
                    <ul>
                        <li><strong>Intelligence Artificielle:</strong> Modèle Llama-3.3-70B-Instruct</li>
                        <li><strong>Détection Deepfake:</strong> Algorithmes avancés de détection de manipulation</li>
                        <li><strong>OCR:</strong> Extraction de texte des images</li>
                        <li><strong>Vérification Sources:</strong> Cross-checking avec sources fiables</li>
                        <li><strong>Analyse ML:</strong> Machine Learning pour la classification</li>
                    </ul>
                    
                    <h3> Types de Contenu Analysés</h3>
                    <ul>
                        <li><strong>Textes:</strong> Articles, posts réseaux sociaux, messages WhatsApp</li>
                        <li><strong>Images:</strong> Photos suspectes, mèmes, captures d'écran</li>
                        <li><strong>Vidéos:</strong> Détection de deepfakes et manipulations</li>
                    </ul>
                    
                    <h3>⚡ Comment Interpréter les Résultats</h3>
                    <ul>
                        <li><strong>FIABLE (7-10/10):</strong> Information probablement vraie</li>
                        <li><strong> INCERTAIN (4-6/10):</strong> Nécessite plus de vérifications</li>
                        <li><strong> FAUX (0-3/10):</strong> Probable fake news</li>
                    </ul>
                    
                    <h3>Limitations Importantes</h3>
                    <ul>
                        <li>Cet outil est une aide à la décision, pas une vérité absolue</li>
                        <li>Toujours croiser avec d'autres sources fiables</li>
                        <li>Les résultats peuvent varier selon le contexte</li>
                        <li>Ne remplace pas l'esprit critique humain</li>
                    </ul>
                    
                    <h3>🇸🇳 Sources Fiables au Sénégal</h3>
                    <ul>
                        <li><strong>Médias:</strong> APS, RTS, Walf TV, TFM, Sud FM</li>
                        <li><strong>Institutions:</strong> Sites officiels du gouvernement</li>
                        <li><strong>Fact-checkers:</strong> Portails de vérification reconnus</li>
                    </ul>
                    
                    <h3>Support & Contact</h3>
                    <p>Pour toute question ou signalement d'erreur, contactez l'équipe de développement.</p>
                </div>
                """)
        
        # Événements et interactions
        def clear_inputs():
            return "", None, None
        
        def update_displays(result_tuple):
            if isinstance(result_tuple, tuple) and len(result_tuple) == 4:
                main_result, verdict, score, recommendations = result_tuple
                
                # Formater l'affichage du verdict
                if "FIABLE" in verdict.upper():
                    verdict_html = "<div class='success-box'><strong>INFORMATION FIABLE</strong></div>"
                elif "FAUX" in verdict.upper():
                    verdict_html = "<div class='error-box'><strong>FAKE NEWS DÉTECTÉE</strong></div>"
                else:
                    verdict_html = "<div class='warning-box'><strong>INFORMATION INCERTAINE</strong></div>"
                
                score_html = f"<div class='warning-box'><strong>Score: {score}</strong></div>"
                
                return main_result, recommendations, verdict_html, score_html
            else:
                return result_tuple, "", "<div class='error-box'>Erreur</div>", "<div class='error-box'>N/A</div>"
        
        # Gestion des événements
        clear_btn.click(
            fn=clear_inputs,
            outputs=[text_input, image_input, video_input]
        )
        
        analyze_btn.click(
            fn=detector.analyze_content,
            inputs=[text_input, image_input, video_input],
            outputs=[result_output, recommendations_output, verdict_display, score_display]
        ).then(
            fn=update_displays,
            inputs=[result_output],
            outputs=[result_output, recommendations_output, verdict_display, score_display]
        )
        
        refresh_history_btn.click(
            fn=detector.get_history_dataframe,
            outputs=[history_df]
        )
        
        clear_history_btn.click(
            fn=detector.clear_history,
            outputs=[history_status]
        ).then(
            fn=detector.get_history_dataframe,
            outputs=[history_df]
        )
        
        # Charger l'historique au démarrage
        demo.load(
            fn=detector.get_history_dataframe,
            outputs=[history_df]
        )
    
    return demo

# Lancer l'application
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(
        share=True,             # Créer un lien public temporaire
        debug=True,             # Mode debug
        inbrowser=True          # Ouvrir automatiquement le navigateur
    )