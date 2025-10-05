# from deep_seek_connector import DeepSeekConnector
from mistral_ai_connector import MistralConnector
from dotenv import load_dotenv

load_dotenv()

user_prompt = "eae parça tem api mano"
# connector = DeepSeekConnector()
connector_mistral = MistralConnector()
# response = connector.send_message([{"role": "user", "content": user_prompt}])
response_mistral = connector_mistral.send_with_intent([{"role": "user", "content": user_prompt}])
# response_mistral_normal = connector_mistral.send_message_in_portuguese([{"role": "user", "content": user_prompt}])
# print(response)
print(response_mistral)
# print(response_mistral_normal)