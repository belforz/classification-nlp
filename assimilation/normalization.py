def parse_csv(file_path):
    data = []
    with open(file_path, 'r', newline='', encoding='utf-8') as f:
        lines = f.readlines()
    for line in lines[1:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split('","', 1)
        resposta = parts[0].lstrip('"') if parts[0].startswith('"') else parts[0]
        categorizacao = parts[1].split('",')[0] if len(parts) > 1 else ""
        if not resposta.strip() and not categorizacao.strip():
            continue
        if not resposta.strip():
            continue
        data.append((resposta, categorizacao))
    return data

data = parse_csv("assimilation/text_quali.csv")
# Incluir todas as linhas, mesmo sem categorização, pois o comentário ainda é importante

def normalizar_texto(data):
    textos_normalizados_toList = []
    for resposta, categorizacao in data:
        resposta_normalizado = resposta.lower().strip()
        categorizacao_normalizado = categorizacao.lower().strip()
        textos_normalizados_toList.append((resposta_normalizado, categorizacao_normalizado))
    return textos_normalizados_toList

textos_normalizados = normalizar_texto(data)
print(textos_normalizados)