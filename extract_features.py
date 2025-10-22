import os
import json
import numpy as np
import cv2
from tqdm import tqdm
from src.graph_creation import GraphKPGraph

def list_words(processed_dir):
    words_dir = os.path.join(processed_dir, "words")
    files = [f for f in os.listdir(words_dir) if f.endswith((".png", ".bmp", ".jpg", ".jpeg"))]
    # retorna (arquivo, writer, doc_id)
    triplets = []
    for f in files:
        # esperado: <writer>_0X_lineY_wordZ.png
        base = os.path.splitext(f)[0]
        # tenta achar sufixo _01/_02/_03
        if "_01" in base:
            doc = "01"
            writer = base.split("_01")[0]
        elif "_02" in base:
            doc = "02"
            writer = base.split("_02")[0]
        elif "_03" in base:
            doc = "03"
            writer = base.split("_03")[0]
        else:
            # fallback: writer desconhecido -> coloca tudo em doc "00"
            writer = base
            doc = "00"
        triplets.append((f, writer, doc))
    return words_dir, triplets

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def save_feature(path, arr):
    ensure_dir(os.path.dirname(path))
    np.save(path, arr.astype(np.float32))

def main():
    processed_dir = "processed_data"
    out_base = "features"
    split_path = os.path.join(processed_dir, "metadata", "data_split.json")
    if not os.path.exists(split_path):
        raise FileNotFoundError("processed_data/metadata/data_split.json não encontrado. Rode main_preprocess.py antes.")

    with open(split_path, "r", encoding="utf-8") as f:
        split = json.load(f)

    # listagem
    words_dir, triplets = list_words(processed_dir)

    # Indexa por (writer, doc) para split correto
    train_docs = set([os.path.splitext(x)[0] for x in split.get("train_images", [])])
    test_docs  = set([os.path.splitext(x)[0] for x in split.get("test_images", [])])

    # Mapeia palavra -> (writer, doc) via prefixo do nome
    # Ex.: writer_01_line1_word3.png -> prefix writer_01
    def prefix_of(fname):
        b = os.path.splitext(fname)[0]
        if "_01" in b:
            return b.split("_line")[0]  # writer_01
        if "_02" in b:
            return b.split("_line")[0]
        if "_03" in b:
            return b.split("_line")[0]
        return b

    # Caminhos de saída
    out_train = os.path.join(out_base, "train")
    out_test  = os.path.join(out_base, "test")

    # Limpa/Cria diretórios
    ensure_dir(out_train)
    ensure_dir(out_test)

    # Extrai e salva
    for fname, writer, doc in tqdm(triplets, desc="Extraindo features (grafo de KPs)"):
        img = cv2.imread(os.path.join(words_dir, fname), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        feats = GraphKPGraph.extract_graph_features(img)

        pref = prefix_of(fname)  # ex.: writer_01
        # Decide split pela imagem base do documento
        # Se a base do documento estiver na lista de treino/teste
        target_dir = out_train
        if pref in test_docs:
            target_dir = out_test
        elif pref in train_docs:
            target_dir = out_train
        # Caso não esteja em nenhuma (fallback): põe em train
        # (seu split já deve cobrir tudo)

        # salva por escritor (cada escritor = uma pasta)
        save_dir = os.path.join(target_dir, writer)
        ensure_dir(save_dir)

        out_name = os.path.splitext(fname)[0] + ".npy"
        save_feature(os.path.join(save_dir, out_name), feats)

    # também salva meta simples
    meta = {
        "feature_dim": int(feats.shape[0]) if 'feats' in locals() else 0,
        "train_dir": out_train,
        "test_dir": out_test
    }
    ensure_dir(os.path.join(out_base, "metadata"))
    with open(os.path.join(out_base, "metadata", "info.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

if __name__ == "__main__":
    main()
