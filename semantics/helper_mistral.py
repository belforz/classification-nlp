# dynamic_intents.py
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import time, json, os, re
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.preprocessing import normalize
from unidecode import unidecode



@dataclass
class IntentDef:
    label: str
    examples: List[str]
    boost: float = 0.0
    threshold: Optional[float] = None

@dataclass
class DynamicIntentStore:
    intents: Dict[str, IntentDef] = field(default_factory=dict)
    version: int = 0

    @staticmethod
    def from_json_file(path: str) -> "DynamicIntentStore":
        store = DynamicIntentStore()
        store.replace_from_json(path)
        return store

    def replace_from_json(self, path: str) -> None:
        data = json.load(open(path, "r", encoding="utf-8"))
        self._raw_dict = data
        self._raw_defaults = data.get("_defaults", {})
        new_intents = {}
        for label, cfg in data.items():
            if label == "_defaults":
                continue
            new_intents[label] = IntentDef(
                label=label,
                examples=cfg.get("examples", []),
                boost=float(cfg.get("boost", 0.0)),
                threshold=cfg.get("threshold")
        )
        self.intents = new_intents
        self.version = int(time.time())


    def as_catalog(self) -> Dict[str, List[str]]:
        return {k: v.examples for k, v in self.intents.items()}

    def boosts(self) -> Dict[str, float]:
        return {k: v.boost for k, v in self.intents.items()}

    def thresholds(self) -> Dict[str, Optional[float]]:
        return {k: v.threshold for k, v in self.intents.items()}

# ---------- Classificador dinâmico ----------
def _get_defaults(self) -> dict:
    # pega _defaults do store (já está carregado)
    data = self.intent_store.intents  # mapping label->IntentDef (mas precisamos do JSON bruto)
    # como guardamos como classes, vamos manter o JSON cru também:
    # -> solução simples: armazenar o dict crú ao carregar:
    return getattr(self.intent_store, "_raw_defaults", {
        "threshold": 0.63, "ambiguity_margin": 0.03,
        "temperature": 0.7, "top_p": 0.9, "system_rules_core": []
    })

def _get_intent_config(self, label: str) -> dict:
    raw = getattr(self.intent_store, "_raw_dict", {})
    return raw.get(label, {})

EMOJI_RE = re.compile(r"[\U00010000-\U0010ffff]")

class DynamicIntentClassifier:
    def __init__(self, store: DynamicIntentStore,
                 model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
                 default_threshold: float = 0.63,
                 ambiguity_margin: float = 0.03):
        self.store = store
        self.embed = SentenceTransformer(model_name)
        self.default_threshold = default_threshold
        self.ambiguity_margin = ambiguity_margin
        self._names: List[str] = []
        self._centroids: Optional[np.ndarray] = None
        self._boosts: Dict[str, float] = {}
        self._thr_by_label: Dict[str, Optional[float]] = {}
        self._built_version = -1
        self._build_index()

    # normalização leve e robusta
    def _normalize_text(self, t: str) -> str:
        t = (t or "").lower().strip()
        t = unidecode(EMOJI_RE.sub("", t))
        t = re.sub(r"\s+", " ", t)
        dynamic_vocs = set(self.store.get_vocatives()) if hasattr(self.store, "get_vocatives") else set()
        tokens = [tok for tok in t.split() if tok not in dynamic_vocs]
        t = " " + " ".join(tokens) + " "
        t = t.replace(" vc ", " voce ")  
        return t.strip()

    def _build_index(self) -> None:
        if self._built_version == self.store.version:
            return
        names, cents = [], []
        for label, examples in self.store.as_catalog().items():
            ex = [self._normalize_text(s) for s in examples if s and s.strip()]
            if not ex:
                continue
            E = self.embed.encode(ex, convert_to_numpy=True, normalize_embeddings=False)
            E = normalize(E) 
            c = E.mean(axis=0)
            c /= (np.linalg.norm(c) + 1e-12)
            names.append(label)
            cents.append(c)
        self._names = names
        self._centroids = np.vstack(cents) if cents else np.zeros((0, 384))
        self._boosts = self.store.boosts()
        self._thr_by_label = self.store.thresholds()
        self._built_version = self.store.version

    def predict(self, text: str, topk: int = 2) -> Dict:
        self._build_index()
        q = self._normalize_text(text)
        if self._centroids is None or self._centroids.size == 0 or not q:
            return {"input": text, "normalized": q, "top_intent": None, "score": 0.0,
                    "confident": False, "ambiguous_with": None, "alternatives": [], "all": []}
        qv = self.embed.encode([q], convert_to_numpy=True, normalize_embeddings=False)
        qv = normalize(qv)[0]
        sims = self._centroids @ qv  # cosseno
        boosted = sims.copy()
        for i, label in enumerate(self._names):
            boosted[i] += float(self._boosts.get(label, 0.0))
        order = np.argsort(-boosted)
        k = min(topk, len(order))
        top_idx = order[:k]
        top_scores = boosted[top_idx]
        top_labels = [self._names[i] for i in top_idx]
        label0 = top_labels[0]
        thr0 = self._thr_by_label.get(label0) or self.default_threshold
        confident = float(top_scores[0]) >= float(thr0)
        ambiguous_with = (top_labels[1] if k > 1 and (top_scores[0] - top_scores[1]) < self.ambiguity_margin else None)
        return {
            "input": text,
            "normalized": q,
            "top_intent": label0,
            "score": float(top_scores[0]),
            "confident": bool(confident),
            "ambiguous_with": ambiguous_with,
            "alternatives": [{"intent": top_labels[i], "score": float(top_scores[i])} for i in range(1, k)],
            "all": [{"intent": self._names[i], "score": float(boosted[i])} for i in order]
        }
