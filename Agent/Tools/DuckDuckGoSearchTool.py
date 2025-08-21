from smolagents.tools import Tool , BaseTool
from smolagents import CodeAgent, InferenceClientModel , DuckDuckGoSearchTool , ToolCallingAgent
from  smolagents import ToolCallingAgent
import json
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
import json
class DuckDuckGoSearchTool(Tool):
    """Recherche sur le web via DuckDuckGo"""
    name = "duckduckgo_search"
    description = "Effectue une recherche sur le web avec DuckDuckGo et retourne un résumé des résultats."
    inputs = {
        "query": {"type": "string", "description": "Requête de recherche"}
    }
    output_type = "string"

    async def forward(self, query: str) -> str:
        # Implémentation de la recherche DuckDuckGo
        return f"Résultats de la recherche DuckDuckGo pour : {str(query)}"
