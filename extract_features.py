import os
import json
import numpy as np
from src.graph_creation import GraphKPGraph
from src.preprocessing import Preprocessing
import cv2

def extract_and_save_features(split_path, words_dir, output_dir):
    """
    Lê o arquivo data_split.json, extrai as features do grafo para cada palavra segmentada
    e salva em arquivos .npy separados para treino e teste.
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "test"), exist_ok=True)

    with open(split_path, 'r', encoding='utf-8') as f:
        split_info = json.load(f)

    train_images = split_info.get("train_images", [])
    test_images = split_info.get("test_images", [])

    print(f"📊 {len(train_images)} imagens de treino e {len(test_images)} de teste identificadas.")

    def process_images(image_list, subset):
        subset_dir = os.path.join(output_dir, subset)
        count = 0

        for img_name in image_list:
            base_name = os.path.splitext(img_name)[0]
            prefix = f"{base_name}_line"
            
            # Localiza todas as palavras correspondentes a esta imagem
            word_files = [f for f in os.listdir(words_dir) if f.startswith(prefix) and f.endswith(".png")]
            if not word_files:
                continue

            for wf in word_files:
                word_path = os.path.join(words_dir, wf)
                img = cv2.imread(word_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue

                # Extrai as features do grafo
                features = GraphKPGraph.extract_graph_features(img)
                writer_id = base_name.split('_')[0]  # Ex: "005_01.bmp" → "005"
                writer_dir = os.path.join(subset_dir, writer_id)
                os.makedirs(writer_dir, exist_ok=True)

                # Salva feature em .npy
                save_path = os.path.join(writer_dir, f"{os.path.splitext(wf)[0]}.npy")
                np.save(save_path, features)
                count += 1


    # Processar treino e teste
    process_images(train_images, "train")
    process_images(test_images, "test")


def main():
    processed_dir = "processed_data"
    words_dir = os.path.join(processed_dir, "words")
    split_path = os.path.join(processed_dir, "metadata", "data_split.json")
    output_dir = "features"

    if not os.path.exists(split_path):
        print("❌ ERRO: arquivo de divisão (data_split.json) não encontrado.")
        return
    if not os.path.exists(words_dir):
        print("❌ ERRO: diretório de palavras não encontrado.")
        return

    extract_and_save_features(split_path, words_dir, output_dir)

if __name__ == "__main__":
    main()
