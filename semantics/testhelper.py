# bench_intents.py
import os, json, math
from collections import defaultdict, Counter
from helper_mistral import DynamicIntentStore, DynamicIntentClassifier

INTENTS_PATH = os.getenv("INTENTS_PATH", "intents.json")

TEST_SET = [
    # api_disponibilidade
    ("vocês têm api?", "api_disponibilidade"),
    ("vc tem api amor?", "api_disponibilidade"),
    ("posso acessar via api?", "api_disponibilidade"),
    ("qual o endpoint da api?", "api_disponibilidade"),
    ("tem sdk pra usar a api?", "api_disponibilidade"),

    # informacao_especifica
    ("onde vejo a documentação?", "informacao_especifica"),
    ("me manda as especificações técnicas", "informacao_especifica"),
    ("tem exemplos de uso?", "informacao_especifica"),

    # pedir_ajuda
    ("tô perdido, pode orientar?", "pedir_ajuda"),
    ("me explica passo a passo", "pedir_ajuda"),
    ("como faço isso?", "pedir_ajuda"),

    # modelo_identidade
    ("qual o seu modelo?", "modelo_identidade"),
    ("qual seu nome na api?", "modelo_identidade"),

    # contexto_conversa
    ("pode resumir o que foi dito?", "contexto_conversa"),

    # bug_erro_api
    ("tá dando erro 401 na api", "bug_erro_api"),
    ("recebi 429 rate limit agora", "bug_erro_api"),
    ("/tokens retornou 500", "bug_erro_api"),

    # precos_planos
    ("quanto custa o uso da api?", "precos_planos"),
    ("tem plano gratuito?", "precos_planos"),

    # cancelamento_duvidas
    ("como cancelo minha conta?", "cancelamento_duvidas"),
    ("quero encerrar minha assinatura", "cancelamento_duvidas"),
]

def main():
    if not os.path.exists(INTENTS_PATH):
        raise FileNotFoundError(f"intents.json não encontrado em '{INTENTS_PATH}'")

    store = DynamicIntentStore.from_json_file(INTENTS_PATH)
    clf = DynamicIntentClassifier(store)

    rows = []
    by_intent_scores = defaultdict(list)
    conf_matrix = Counter()
    low_conf = []

    print(f"Usando intents: {', '.join(sorted(store.intents.keys()))}\n")

    for text, gold in TEST_SET:
        res = clf.predict(text)
        pred = res.get("top_intent")
        score = float(res.get("score", 0.0))
        conf = bool(res.get("confident", False))
        amb = res.get("ambiguous_with")

        rows.append((text, gold, pred, score, conf, amb))
        by_intent_scores[pred or "None"].append(score)
        conf_matrix[(gold, pred or "None")] += 1
        if not conf:
            low_conf.append((text, gold, pred, score, amb))

    # imprimir resultados
    print("Resultados por frase:")
    print("-" * 80)
    for i, (text, gold, pred, score, conf, amb) in enumerate(rows, 1):
        print(f"{i:02d}. txt='{text}'")
        print(f"    gold={gold:22s} pred={str(pred):22s} score={score:.4f}  conf={conf}  amb={amb}")
    print("-" * 80, "\n")

    # sumário: distribuição de scores por intent prevista
    print("Distribuição de scores por intent prevista:")
    for intent, scores in sorted(by_intent_scores.items()):
        if not scores: 
            continue
        n = len(scores)
        mean = sum(scores) / n
        p25 = sorted(scores)[max(0, int(0.25*n)-1)]
        p50 = sorted(scores)[max(0, int(0.50*n)-1)]
        p75 = sorted(scores)[max(0, int(0.75*n)-1)]
        print(f"- {intent:22s}: n={n:2d}  mean={mean:.4f}  p25={p25:.4f}  p50={p50:.4f}  p75={p75:.4f}")
    print()

    # matriz de confusão (texto)
    print("Matriz (gold → pred) [contagens]:")
    gold_labels = sorted(set(g for _, g in TEST_SET))
    pred_labels = sorted(set(p for (_, p) in conf_matrix.keys()))
    header = "gold/pred".ljust(22) + " | " + " | ".join(x.ljust(22) for x in pred_labels)
    print(header)
    print("-" * len(header))
    for g in gold_labels:
        row = [g.ljust(22)]
        for p in pred_labels:
            row.append(str(conf_matrix[(g, p)]).ljust(22))
        print(" | ".join(row))
    print()

    # casos de baixa confiança
    if low_conf:
        print("Casos de baixa confiança (ajuste threshold/boost pode ajudar):")
        for text, gold, pred, score, amb in low_conf:
            print(f"- '{text}'  gold={gold}  pred={pred}  score={score:.4f}  amb={amb}")
        print()

    
    suggest_thr = {}
    for intent in store.intents.keys():
        
        gold_pred_scores = [s for (t,g,p,s,_,_) in rows if g == intent and p == intent]
        if gold_pred_scores:
            gold_pred_scores.sort()
            p25_idx = max(0, int(0.25*len(gold_pred_scores))-1)
            suggest_thr[intent] = max(0.55, gold_pred_scores[p25_idx])
    if suggest_thr:
        print("Sugestão de thresholds mínimos por intent (baseline inicial):")
        for k, v in suggest_thr.items():
            print(f"- {k}: {v:.4f}")

if __name__ == "__main__":
    main()
