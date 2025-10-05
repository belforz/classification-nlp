import json
import os
import httpx
import requests
from typing import AsyncGenerator, Generator, List, Dict, Union
import logging
from requests.exceptions import RequestException, Timeout


logger = logging.getLogger(__name__)

class DeepSeekConnector:
    base_url = 'https://api.deepseek.com/v1' 
    
    def __init__(self):
        self.api_key = os.getenv("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise ValueError("Variável de ambiente DEEPSEEK_API_KEY não encontrada")
        
        self.session = requests.Session() 
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        })

    def send_message(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = None,
        temperature: float = 0.7,
        timeout: int = 30
    ) -> Union[Dict, None]:
        """
        Envia mensagem para API da DeepSeek.
        
        Args:
            messages: Lista de dicionários no formato {"role": "user", "content": "..."}
            max_tokens: Tamanho máximo da resposta
            temperature: Criatividade (0-2)
            timeout: Tempo máximo de espera em segundos

        Returns:
            Resposta da API ou None em caso de falha

        Raises:
            ValueError: Entrada inválida
            APIError: Erro específico da API
        """
        # Validação de entrada
        if not isinstance(messages, list) or len(messages) == 0:
            raise ValueError("Messages deve ser uma lista não vazia")
        
        if not (0 <= temperature <= 2):
            raise ValueError("Temperature deve estar entre 0 e 2")

        payload = {
            "model": "deepseek-chat",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        try:
            response = self.session.post(
                f"{self.base_url}/chat/completions", 
                json=payload,
                timeout=timeout
            )
            response.raise_for_status()
            
            logger.info("Requisição bem-sucedida para DeepSeek")
            return response.json()

        except Timeout as e:
            logger.error("Timeout na requisição: %s", str(e))
            raise APIError("Tempo limite excedido") from e
            
        except RequestException as e:
            error_msg = f"Erro HTTP {e.response.status_code}" if e.response else str(e)
            logger.error("Falha na requisição: %s", error_msg)
            raise APIError(error_msg) from e
        
        
    async def stream_message(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = 300,
        temperature: float = 0.7,
        timeout: int = 30
    ) -> AsyncGenerator[str, None]:
        if not messages:
            raise ValueError("Messages não pode estar vazia")

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": "deepseek-chat",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{self.base_url}chat/completions", json=payload, headers=headers) as response:
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        content_data = line.removeprefix("data:").strip()

                        if content_data == "[DONE]":
                            break
                        try:
                            parsed = json.loads(content_data)
                            content = parsed.get("choices", [{}])[0].get("delta", {}).get("content", "")
                            if content:
                                yield content
                        except json.JSONDecodeError as e:
                            logger.warning(f"Erro ao decodificar linha: {e} | Conteúdo: {content_data}")
                            continue

        except httpx.HTTPError as e:
            logger.error(f"Erro HTTP no streaming: {str(e)}")
            yield "Erro na comunicação com a API."

class APIError(Exception):
    """Exceção personalizada para erros da API"""
    pass