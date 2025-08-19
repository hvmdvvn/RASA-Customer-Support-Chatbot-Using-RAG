from rasa_sdk import Action
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk import Tracker
from rasa_sdk.types import DomainDict
import requests
import os

class ActionRAG(Action):
    def name(self) -> str:
        return "action_rag_lookup"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: DomainDict) -> list:

        user_query = tracker.latest_message.get('text')

        # Call your FastAPI RAG endpoint
        api_url = os.getenv("RAG_API_URL", "http://127.0.0.1:8000/rag_query")

        try:
            response = requests.post(api_url, json={"query": user_query})
            response.raise_for_status()
            answer = response.json().get("answer", "Sorry, I couldn't get an answer right now.")
        except Exception as e:
            answer = f"Sorry, there was an error: {str(e)}"

        dispatcher.utter_message(text=answer)
        return []
