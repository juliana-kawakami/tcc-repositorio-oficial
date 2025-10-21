from src.classifier import Classifier
from src.graph_creation import GraphKPGraph
import os
import cv2
import numpy as np
import time
import json
import pickle
from sklearn.metrics import accuracy_score

def load_processed_data():
    """Carrega dados pré-processados"""
    output_dir = "processed_data"
    
    if not os.path.exists(output_dir):
        print(f"❌ ERRO: Diretório '{output_dir}' não encontrado!")
        print("💡 Execute primeiro 'main_preprocess.py'")
        return None, None, None
    
    try:
        with open(f"{output_dir}/metadata/processing_info.json", 'r', encoding='utf-8') as f:
            image_info = json.load(f)
        
        with open(f"{output_dir}/metadata/data_split.json", 'r', encoding='utf-8') as f:
            split_info = json.load(f)
            
        print("✅ Dados de pré-processamento carregados com sucesso!")
        return image_info, split_info, split_info['train_images'], split_info['test_images']
        
    except FileNotFoundError:
        print("❌ ERRO: Arquivos de metadados não encontrados!")
        print("💡 Execute primeiro 'main_preprocess.py'")
        return None, None, None, None

def extract_features_from_processed_data(train_images, test_images, image_info):
    """Extrai features DOS DADOS JÁ PROCESSADOS"""
    features = []
    labels = []
    test_features = []
    test_labels = []
    
    print("🔍 Extraindo features das palavras PRÉ-PROCESSADAS...")
    
    # Processar imagens de TREINO
    train_features_count = 0
    for image_path in train_images:
        base_name = os.path.splitext(image_path)[0]
        
        if base_name not in image_info['images_data']:
            print(f"⚠️  Imagem {image_path} não encontrada nos dados processados")
            continue
            
        image_data = image_info['images_data'][base_name]
        writer_id = image_path.split("_")[0]  # Extrair ID do escritor
        
        print(f"🎯 Processando treino: {image_path} ({len(image_data['line_data'])} linhas, {image_data['words_count']} palavras)")
        
        line_features_count = 0
        for line_data in image_data['line_data']:
            for word_data in line_data['words']:
                try:
                    # ✅ CARREGAR IMAGEM DA PALAVRA JÁ PROCESSADA
                    word_img = cv2.imread(word_data['image_path'], cv2.IMREAD_GRAYSCALE)
                    if word_img is None:
                        # Se não encontrou a imagem salva, pule
                        continue
                    
                    # ✅ EXTRAIR CARACTERÍSTICAS (RÁPIDO - imagem já processada)
                    feature = GraphKPGraph.extract_graph_features(word_img)
                    
                    if feature is not None and len(feature) > 0:
                        features.append(feature)
                        labels.append(writer_id)  # Usar ID do escritor como label
                        line_features_count += 1
                        train_features_count += 1
                        
                except Exception as e:
                    print(f"      ❌ Erro extraindo features da palavra: {e}")
                    continue
        
        print(f"  ✅ Extraídas {line_features_count} características")
    
    # Processar imagens de TESTE
    test_features_count = 0
    for image_path in test_images:
        base_name = os.path.splitext(image_path)[0]
        
        if base_name not in image_info['images_data']:
            print(f"⚠️  Imagem {image_path} não encontrada nos dados processados")
            continue
            
        image_data = image_info['images_data'][base_name]
        writer_id = image_path.split("_")[0]  # Extrair ID do escritor
        
        print(f"🧪 Processando teste: {image_path} ({len(image_data['line_data'])} linhas, {image_data['words_count']} palavras)")
        
        line_features_count = 0
        for line_data in image_data['line_data']:
            for word_data in line_data['words']:
                try:
                    # ✅ CARREGAR IMAGEM DA PALAVRA JÁ PROCESSADA
                    word_img = cv2.imread(word_data['image_path'], cv2.IMREAD_GRAYSCALE)
                    if word_img is None:
                        continue
                    
                    # ✅ EXTRAIR CARACTERÍSTICAS (RÁPIDO)
                    feature = GraphKPGraph.extract_graph_features(word_img)
                    
                    if feature is not None and len(feature) > 0:
                        test_features.append(feature)
                        test_labels.append(writer_id)
                        line_features_count += 1
                        test_features_count += 1
                        
                except Exception as e:
                    print(f"      ❌ Erro extraindo features da palavra: {e}")
                    continue
        
        print(f"  ✅ Extraídas {line_features_count} características")
    
    return features, labels, test_features, test_labels, train_features_count, test_features_count

def save_features_for_fast_classification(features, labels, test_features, test_labels):
    """Salva as features para classificação ultrarrápida futura"""
    output_dir = "processed_data"
    
    data_to_save = {
        'train_features': np.array(features),
        'train_labels': np.array(labels),
        'test_features': np.array(test_features),
        'test_labels': np.array(test_labels)
    }
    
    os.makedirs(output_dir, exist_ok=True)
    np.savez(f"{output_dir}/features_data.npz", **data_to_save)
    print(f"💾 Features salvas para classificação rápida: {output_dir}/features_data.npz")

def main_classify():
    print("=" * 60)
    print("🤖 CLASSIFICAÇÃO (USANDO DADOS PRÉ-PROCESSADOS)")
    print("=" * 60)
    
    start_time = time.time()
    
    # ✅ CARREGAR DADOS PRÉ-PROCESSADOS
    image_info, split_info, train_images, test_images = load_processed_data()
    if image_info is None:
        return
    
    print(f"📊 Dados carregados:")
    print(f"   • Imagens de treino: {len(train_images)}")
    print(f"   • Imagens de teste: {len(test_images)}")
    print(f"   • Imagens processadas: {image_info['processed_images']}")
    
    # ✅ EXTRAIR FEATURES (RÁPIDO - imagens já processadas)
    features, labels, test_features, test_labels, train_count, test_count = extract_features_from_processed_data(
        train_images, test_images, image_info
    )
    
    print(f"\n✅ EXTRAÇÃO DE FEATURES CONCLUÍDA:")
    print(f"   • Features de treino: {len(features)}")
    print(f"   • Features de teste: {len(test_features)}")
    print(f"   • Escritores únicos: {len(set(labels))}")
    
    if len(features) == 0:
        print("❌ ERRO CRÍTICO: Nenhuma feature foi extraída!")
        return
    
    # ✅ SALVAR FEATURES PARA USO FUTURO (OPCIONAL)
    save_features_for_fast_classification(features, labels, test_features, test_labels)
    
    # ===== CLASSIFICAÇÃO =====
    print("\n" + "=" * 50)
    print("INICIANDO CLASSIFICAÇÃO")
    print("=" * 50)
    
    try:
        # Converter para arrays numpy
        train_features_array = np.array(features)
        train_labels_array = np.array(labels)
        test_features_array = np.array(test_features)
        test_labels_array = np.array(test_labels)

        print(f"📐 Formatos dos dados:")
        print(f"   X_train: {train_features_array.shape}")
        print(f"   y_train: {train_labels_array.shape}")
        print(f"   X_test:  {test_features_array.shape}")
        print(f"   y_test:  {test_labels_array.shape}")

        # Verificar e corrigir valores problemáticos
        if np.any(np.isnan(train_features_array)) or np.any(np.isinf(train_features_array)):
            print("⚠️  Corrigindo valores NaN/Inf...")
            train_features_array = np.nan_to_num(train_features_array)
            test_features_array = np.nan_to_num(test_features_array)

        # Treinar classificador
        print("🤖 Treinando classificadores...")
        classifier = Classifier()
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        train_features_array = scaler.fit_transform(train_features_array)
        test_features_array = scaler.transform(test_features_array)
        classifier.train(train_features_array, train_labels_array)

        # Fazer previsões
        print("🔮 Fazendo previsões...")
        predictions = classifier.predict(test_features_array)

        # Calcular acurácias
        accuracies = {}
        for model_name, pred in predictions.items():
            accuracy = accuracy_score(test_labels_array, pred)
            accuracies[model_name] = accuracy

        # ===== RESULTADOS =====
        print("\n" + "=" * 60)
        print("🎯 RESULTADOS FINAIS")
        print("=" * 60)

        # Modelos Individuais
        print("\n📊 MODELOS INDIVIDUAIS:")
        print(f"   Decision Tree:    {accuracies['decision_tree'] * 100:.2f}%")
        print(f"   k-NN:             {accuracies['knn'] * 100:.2f}%") 
        print(f"   SVM:              {accuracies['svm'] * 100:.2f}%")
        print(f"   Naive Bayes:      {accuracies['naive_bayes'] * 100:.2f}%")

        # Ensemble Methods
        print("\n📊 MÉTODOS ENSEMBLE:")
        # random e nem stacking estão rodando por problemas de memoria
        # print(f"   Random Forest:    {accuracies['random_forest'] * 100:.2f}%")
        print(f"   AdaBoost:         {accuracies['adaboost'] * 100:.2f}%")
        # print(f"   Stacking:         {accuracies['stacking'] * 100:.2f}%")
        print(f"   Hard Voting:      {accuracies['hard_voting'] * 100:.2f}%")

        # Melhor modelo
        best_model = max(accuracies, key=accuracies.get)
        print(f"\n🏆 MELHOR MODELO: {best_model} ({accuracies[best_model] * 100:.2f}%)")
        
        # Estatísticas finais
        total_time = time.time() - start_time
        print(f"\n⏰ Tempo total de classificação: {total_time:.2f} segundos")
        print(f"📊 Total de amostras: {len(features) + len(test_features)}")
        print(f"🎉 Classificação concluída com sucesso!")

    except Exception as e:
        print(f"❌ ERRO durante a classificação:")
        print(f"   {str(e)}")

if __name__ == "__main__":
    main_classify()