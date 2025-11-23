import re
import numpy as np
import pandas as pd
from unidecode import unidecode
from sentence_transformers import SentenceTransformer, util
from sklearn.metrics import classification_report, confusion_matrix
import sys
sys.path.append('..')
from normalization import textos_normalizados

# Usar dados normalizados
df = pd.DataFrame(textos_normalizados, columns=["comentarios", "categorizacao_original"])
COL_COMENTARIO = "comentarios"
COL_TOPO_RÓTULO = "categorizacao_original"

TOPICOS = {
  "1 - Expressão de identidade individual": """
    Respostas que vinculam gosto musical à personalidade, valores, modo de ser/pensar, autoexpressão.
    Exemplos: 'diz sobre quem eu sou', 'valores pessoais', 'identidade', 'minha visão de mundo'.
  """,
  "2 - Influência familiar e socialização": """
    Criação familiar, relações de amizade, vivências de infância/adolescência, influência de pais/mãe/irmãos.
    Exemplos: 'em casa sempre tocou...', 'meus pais/irmãos', 'amigos próximos', 'professor', 'escola'.
  """,
  "3 - Identificação de grupo e pertencimento": """
    Associação do gosto ao grupo/comunidade/tribo, lugar de origem, classe, geração.
    Exemplos: 'comunidade', 'FFLCH', 'tribo', 'classe social', 'grupo que pertenço', 'bairro'.
  """,
  "4 - Perfil eclético de gosto independente": """
    Pessoas que transitam entre grupos/bolhas e não se prendem a rótulos; multiplicidade de gostos; 'não me defino por um grupo'.
    Exemplos: 'eclético', 'transito entre grupos', 'gosto de tudo um pouco', 'não me prendo a rótulos'.
  """,
  "5 - Emoções e afinidade estética": """
    Ênfase em sentimentos, catarse, estética/qualidade musical, 'o que a música me faz sentir'.
    Exemplos: 'emoções', 'me anima/entristece', 'afinidade estética', 'melodia', 'letra me toca'.
  """,
  "6 - Distinção social e capital cultural": """
    Acesso privilegiado à cultura, distinção social, capital cultural elevado.
    Exemplos: 'privilégio', 'acesso à cultura', 'distinção social', 'capital cultural'.
  """,
  "7 - Não pertencimento ou isolamento": """
    Sentimento de não pertencer a grupos, isolamento social ou cultural.
    Exemplos: 'não pertencimento', 'isolado', 'não identificação', 'separado'.
  """,
  "8 - Reflexão crítica e ideologia": """
    Questionamento crítico, ideologia política, valores reflexivos.
    Exemplos: 'reflexiva crítica', 'ideologia política', 'questionamento', 'valores políticos'.
  """
}

ANCHORS = {
  "1 - Expressão de identidade individual": [
    r"\bidentidade\b", r"\bvalores?\b", r"\bquem eu sou\b", r"\bvis[aã]o de mundo\b", r"\bauto ?express[aã]o\b",
    r"\bmodo de ser\b", r"\bpersonalidade\b", r"\bexpressão pessoal\b", r"\bideologia\b", r"\bjeito de ser\b"
  ],
  "2 - Influência familiar e socialização": [
    r"\bpais?\b", r"\bm[eê]e?\b", r"\birm[aã]os?\b", r"\bfam[ií]lia\b", r"\bamig[oa]s?\b",
    r"\bescola\b", r"\bprofessor[ae]s?\b", r"\binf[aâ]ncia\b", r"\bsocializa(cão|ção)\b", r"\bcriação\b", r"\btrajetória\b"
  ],
  "3 - Identificação de grupo e pertencimento": [
    r"\bgrupo\b", r"\bpertencimento\b", r"\bcomunidade\b", r"\btribo\b", r"\bclasse\b", r"\bfflch\b",
    r"\borigem\b", r"\bbairro\b", r"\bger[aâ]c[aã]o\b", r"\bidentificação de grupo\b", r"\bsocial\b", r"\bpertenco\b"
  ],
  "4 - Perfil eclético de gosto independente": [
    r"\becl[eé]tico\b", r"\btransit[oa]\b", r"\bn[aã]o.*(r[oó]tulo|rotular)\b", r"\bgosto de tudo\b",
    r"\bdivers[oi]s? g[eê]neros\b", r"\btransitar entre grupos\b", r"\bindependente\b"
  ],
  "5 - Emoções e afinidade estética": [
    r"\bemo[cç][aã]o(ões)?\b", r"\bme (?:toca|emociona|anima)\b", r"\bmelodia\b", r"\bletra\b",
    r"\barranjo(s)?\b", r"\best[ée]tica\b", r"\bsentimento(s)?\b", r"\bhumor\b", r"\bapreciação\b"
  ],
  "6 - Distinção social e capital cultural": [
    r"\bdistin[cç][aã]o social\b", r"\bcapital cultural\b", r"\bprivil[eé]gio\b", r"\bacesso [aà] cultura\b",
    r"\bdistin[cç][aã]o\b", r"\bcultural\b", r"\bsocial\b"
  ],
  "7 - Não pertencimento ou isolamento": [
    r"\bn[aã]o pertencimento\b", r"\bn[aã]o identifica[cç][aã]o\b", r"\bseparado\b", r"\bisola[dm]o\b",
    r"\bisolamento\b", r"\bexclu[ií]do\b", r"\bfora do grupo\b"
  ],
  "8 - Reflexão crítica e ideologia": [
    r"\breflexiva\b", r"\bcr[ií]tica\b", r"\bquestionamento\b", r"\bideologia pol[ií]tica\b",
    r"\bvalores pol[ií]ticos\b", r"\breflex[aã]o\b", r"\bcr[ií]tico\b", r"\bideol[oó]gia\b",
    r"\bespectro pol[ií]tico\b", r"\bpostura reflexiva cr[ií]tica\b"
  ]
}

LIMIAR_TOP = 0.4
LIMIAR_BOOST = 0.15
LIMPAR_ACENTOS = True
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"

def normalize_text(s: str) -> str:
    s = s.strip()
    if LIMPAR_ACENTOS:
        s = unidecode(s)
    s = re.sub(r"\s+", " ", s).lower()
    return s

def rule_boost(text, sims, label_names, anchors=ANCHORS, boost=LIMIAR_BOOST):
    arr = sims.copy()
    for i, L in enumerate(label_names):
        for pat in anchors.get(L, []):
            if re.search(pat, text, flags=re.IGNORECASE):
                arr[i] += boost
                break
    return arr

df[COL_COMENTARIO] = df[COL_COMENTARIO].astype(str).fillna("")

model = SentenceTransformer(MODEL_NAME)
label_names = list(TOPICOS.keys())
label_texts = [TOPICOS[k] for k in label_names]
emb_labels = model.encode(label_texts, normalize_embeddings=True)

pred_topico = []
pred_conf = []

for raw in df[COL_COMENTARIO].tolist():
    text = normalize_text(raw)
    emb = model.encode([text], normalize_embeddings=True)
    sims = util.cos_sim(emb, emb_labels).cpu().numpy().ravel()
    sims = rule_boost(text, sims, label_names)

    i = int(np.argmax(sims))
    top = label_names[i]
    conf = float(sims[i])

    if conf < LIMIAR_TOP:
        top, conf = "Incerto", conf

    pred_topico.append(top)
    pred_conf.append(conf)

df["topico"] = pred_topico
df["confianca"] = pred_conf

def normalize_label_gold(s):
    s = str(s).lower()
    if any(k in s for k in ["identidade", "valores", "quem eu sou"]):
        return "1 - Expressão de identidade individual"
    elif any(k in s for k in ["pais", "mae", "familia", "amigos", "escola"]):
        return "2 - Influência familiar e socialização"
    elif any(k in s for k in ["grupo", "pertencimento", "comunidade", "origem"]):
        return "3 - Identificação de grupo e pertencimento"
    elif any(k in s for k in ["eclético", "transito", "não rotulo"]):
        return "4 - Perfil eclético de gosto independente"
    elif any(k in s for k in ["emoções", "estética", "sentimento"]):
        return "5 - Emoções e afinidade estética"
    elif any(k in s for k in ["distinção social", "capital cultural", "privilégio", "acesso à cultura", "elitista", "repertório cultural", "internet cedo", "mídias estrangeira", "fluência inglês", "alto grau capital cultural", "habitus", "campo social", "classe social", "capital simbólico"]):
        return "6 - Distinção social e capital cultural"
    elif any(k in s for k in ["não pertencimento", "não identificação", "separado", "isolado", "isolamento", "excluído", "fora do grupo", "não mainstream", "vergonha falar", "chatona", "patricinha", "estranho outros", "música ruim", "não diz nada sobre mim", "não diz nada sobre grupo"]):
        return "7 - Não pertencimento ou isolamento"
    elif any(k in s for k in ["reflexiva", "crítica", "questionamento", "ideologia política", "valores políticos", "reflexão", "crítico", "ideologia", "espectro político", "postura reflexiva critica", "alienação", "senso crítico", "questionar", "crítica social", "reflexão crítica"]):
        return "8 - Reflexão crítica e ideologia"
    else:
        return "Incerto"

gold = df[COL_TOPO_RÓTULO].apply(normalize_label_gold).tolist()
pred = df["topico"].tolist()

print("\n== Relatório de Classificação (aproximado) ==")
print(classification_report(gold, pred, digits=3))
print("\n== Matriz de Confusão ==")
print(confusion_matrix(gold, pred, labels=label_names + ["Incerto"]))

out = df.sort_values(by=["topico","confianca"], ascending=[True, False])
out.to_csv("classified_comments.csv", index=False, encoding="utf-8")
print("\nArquivo salvo: classified_comments.csv")
print(out.head())