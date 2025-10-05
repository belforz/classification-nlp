import os
import json
import logging
from typing import List, Dict, Optional, Union
from mistralai import Mistral
from helper_mistral import DynamicIntentStore, DynamicIntentClassifier

logger = logging.getLogger(__name__)

VALID_MODELS = {"mistral-small-2506", "magistral-small-2507"}


class APIError(Exception):
    pass


class MistralConnector:
    def __init__(
        self,
        model: str = "magistral-small-2507",
        api_key: Optional[str] = None,
        intents_path: str = "intents.json",
        default_threshold: float = 0.63,
        ambiguity_margin: float = 0.03,
    ):
        self.api_key = api_key or os.getenv("MISTRAL_API_KEY")
        if not self.api_key:
            raise ValueError("Variável de ambiente MISTRAL_API_KEY não encontrada")
        if model not in VALID_MODELS:
            raise ValueError(
                f"Modelo inválido: '{model}'. Válidos: {sorted(VALID_MODELS)}"
            )
        self.model = model

        self.client = Mistral(api_key=self.api_key)

        self.intents_path = intents_path
        self.intent_store = DynamicIntentStore.from_json_file(self.intents_path)
        self.intent_classifier = DynamicIntentClassifier(
            store=self.intent_store,
            default_threshold=default_threshold,
            ambiguity_margin=ambiguity_margin,
        )

        self._last_mtime = self._get_mtime_safe(self.intents_path)

    def _get_mtime_safe(self, path: str) -> Optional[float]:
        try:
            return os.path.getmtime(path)
        except Exception:
            return None

    def _hot_reload_if_changed(self):
        mtime = self._get_mtime_safe(self.intents_path)
        if mtime is not None and mtime != self._last_mtime:
            try:
                self.intent_store.replace_from_json(self.intents_path)
                self._last_mtime = mtime
                logger.info("Catálogo de intents recarregado (hot-reload).")
            except Exception as e:
                logger.warning(f"Falha ao recarregar intents: {e}")

    def _last_user_text(self, messages: List[Dict[str, str]]) -> Optional[str]:
        for m in reversed(messages):
            if m.get("role") == "user":
                return m.get("content", "")
        return None

    def _get_defaults(self) -> dict:
        return getattr(
            self.intent_store,
            "_raw_defaults",
            {
                "threshold": 0.63,
                "ambiguity_margin": 0.03,
                "temperature": 0.7,
                "top_p": 0.9,
                "system_rules_core": [
                    "Priorize o texto original quando houver conflito com metadados.",
                    "Vocativos informais (ex.: 'amor', 'mano', 'kkk', 'rs') são só tom; nunca nomes de produto/entidade.",
                ],
            },
        )

    def _get_intent_cfg(self, label: Optional[str]) -> dict:
        raw = getattr(self.intent_store, "_raw_dict", {})
        return raw.get(label or "", {})

    def _build_intent_meta(self, intent_result: Dict) -> Dict:
        alt = None
        if intent_result.get("ambiguous_with") and intent_result.get("alternatives"):
            alt_top = intent_result["alternatives"][0]
            alt = {
                "label": intent_result["ambiguous_with"],
                "score": round(float(alt_top["score"]), 4),
            }
        return {
            "intent": intent_result.get("top_intent"),
            "confidence": round(float(intent_result.get("score", 0.0)), 4),
            "confident": bool(intent_result.get("confident", False)),
            "alt_intent": alt,
        }

    def _build_dynamic_prompt(
        self, user_text: str, meta: dict, intent_label: Optional[str]
    ) -> tuple[list[dict], float, float]:
        defaults = self._get_defaults()
        cfg = self._get_intent_cfg(intent_label)

        core_rules = defaults.get("system_rules_core", [])
        intent_policies = cfg.get("policies", [])

        # style_name = cfg.get("style", "claro_direto")
        # STYLE_TEMPLATES = {
        #     "casual_util": (
        #         "Seja leve e útil. Mantenha o tom do usuário e ofereça próximos passos objetivos. "
        #         "Explique brevemente seu raciocínio antes de responder, mencionando como os metadados influenciam sua resposta."
        #     ),
        #     "claro_direto": (
        #         "Seja claro e direto. Adapte o tom ao do usuário. "
        #         "Explique seu raciocínio antes de responder, especialmente se houver metadados relevantes."
        #     ),
        #     "passo_a_passo": (
        #         "Explique em passos curtos e objetivos, confirmando pré-requisitos se necessário. "
        #         "Inclua uma breve explicação do raciocínio antes de cada passo."
        #     ),
        # }
        # style_prompt = STYLE_TEMPLATES.get(style_name, STYLE_TEMPLATES["claro_direto"])

        gen = cfg.get("generation", {})
        temperature = float(gen.get("temperature", defaults.get("temperature", 0.7)))
        top_p = float(gen.get("top_p", defaults.get("top_p", 0.9)))

        # few-shot opcional
        fewshot = cfg.get("fewshot", [])

        # dynamic_vocs = set(self.store.get_vocatives()) if hasattr(self.store, "get_vocatives") else set()
        # casual = any(tok in (user_text or "").lower() for tok in dynamic_vocs)
        # if casual:
        #     top_p = max(top_p, 0.95)

        # instrução para formato de saída: resposta direta seguida de um resumo do raciocínio
        thought_instr = (
            "Formato de saída: primeiro retorne uma linha 'Resposta:' com a resposta direta e curta; "
            "em seguida escreva 'Raciocínio (resumo):' com 1–3 frases explicando brevemente por que respondeu assim. "
            "Não exponha pensamentos internos completos nem chain-of-thought detalhada. Mantenha tom adequado ao usuário."
        )

        system_lines = [
            "Você recebe o texto original do usuário e metadados derivados por um classificador externo.",
            thought_instr,
            *core_rules,
            *intent_policies,
            f"Metadados: {json.dumps(meta, ensure_ascii=False)}",
        ]
        system_block = "\n- " + "\n- ".join(system_lines)

        injected = [
            {"role": "system", "content": system_block},
            *fewshot,
        ]
        return injected, temperature, top_p

    def send_with_intent(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        raw: bool = False,
    ) -> Union[str, Dict]:
        #
        self._hot_reload_if_changed()

        user_text = self._last_user_text(messages)
        if not user_text:
            raise ValueError(
                "Não encontrei mensagem do usuário para aferir a intenção."
            )

        intent_result = self.intent_classifier.predict(user_text)
        meta = self._build_intent_meta(intent_result)

        # só usa config da intent se estiver confiante; caso contrário, cai no default
        label = intent_result["top_intent"] if intent_result.get("confident") else None
        injected_sys, dyn_temp, dyn_top_p = self._build_dynamic_prompt(
            user_text, meta, label
        )

        # # fallback de baixa confiança: 1 pergunta curta
        # if not intent_result.get("confident"):
        #     injected_sys.append({
        #         "role": "assistant",
        #         "content": "Você quer saber sobre disponibilidade de API, detalhes técnicos ou outra coisa? Posso te orientar rapidinho."
        #     })

        injected = injected_sys + messages

        if temperature is not None:
            dyn_temp = min(dyn_temp, float(temperature))

        try:
            resp = self.client.chat.complete(
                model=self.model,
                messages=injected,
                max_tokens=max_tokens,
                temperature=dyn_temp,
                top_p=dyn_top_p,
            )
            logger.info("Requisição bem-sucedida para Mistral")
            return resp if raw else resp.choices[0].message.__dict__
        except Exception as e:
            logger.error(f"Erro na requisição Mistral: {e}")
            raise APIError(str(e)) from e

    def send_message(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        raw: bool = False,
    ) -> Union[str, Dict]:
        """
        Envia mensagens diretamente para o modelo, sem classificação de intenção.

        Args:
            messages: Lista de mensagens no formato [{"role": "user", "content": "..."}].
            max_tokens: Número máximo de tokens na resposta.
            temperature: Grau de aleatoriedade na resposta.
            raw: Se True, retorna a resposta completa do modelo.

        Returns:
            Resposta do modelo, como string ou dicionário completo se raw=True.
        """
        try:
            resp = self.client.chat.complete(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature or 0.7,
                top_p=0.9,
            )
            logger.info("Requisição bem-sucedida para Mistral")
            return resp if raw else resp.choices[0].message.content
        except Exception as e:
            logger.error(f"Erro na requisição Mistral: {e}")
            raise APIError(str(e)) from e

    def send_message_in_portuguese(
        self,
        messages: List[Dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        raw: bool = False,
    ) -> Union[str, Dict]:
        """
        Envia mensagens diretamente para o modelo, garantindo que a resposta seja em português.

        Args:
            messages: Lista de mensagens no formato [{"role": "user", "content": "..."}].
            max_tokens: Número máximo de tokens na resposta.
            temperature: Grau de aleatoriedade na resposta.
            raw: Se True, retorna a resposta completa do modelo.

        Returns:
            Resposta do modelo, como string ou dicionário completo se raw=True.
        """
        try:
            # Adiciona uma mensagem de sistema para garantir que o modelo responda em português
            system_message = {
                "role": "system",
                "content": "Responda todas as perguntas exclusivamente em português."
            }
            injected_messages = [system_message] + messages

            resp = self.client.chat.complete(
                model=self.model,
                messages=injected_messages,
                max_tokens=max_tokens,
                temperature=temperature or 0.7,
                top_p=0.9,
            )
            logger.info("Requisição bem-sucedida para Mistral")
            return resp if raw else resp.choices[0].message.content
        except Exception as e:
            logger.error(f"Erro na requisição Mistral: {e}")
            raise APIError(str(e)) from e
