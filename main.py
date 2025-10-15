from sklearn.metrics import accuracy_score
import numpy as np
import os
from src.classifier import Classifier
from src.preprocessing import Preprocessing
from src.segmentation import Segmentation
from src.graph_creation import GraphKPGraph
import time
import traceback

def main() -> None:
    print("=" * 60)
    print("INICIANDO SISTEMA DE IDENTIFICAÇÃO DE ESCRITORES")
    print("=" * 60)
    
    start_time = time.time()
    
    # Diretório de imagens
    image_dir = "images"
    
    # Verificar se o diretório existe
    if not os.path.exists(image_dir):
        print(f"❌ ERRO: Diretório '{image_dir}' não encontrado!")
        return
    
    # Listar todas as imagens no diretório
    all_images = [f for f in os.listdir(image_dir) if f.endswith(('.bmp', '.png', '.jpg', '.jpeg'))]
    
    if not all_images:
        print(f"❌ ERRO: Nenhuma imagem encontrada no diretório '{image_dir}'")
        print("Formatos suportados: .bmp, .png, .jpg, .jpeg")
        return
    
    print(f"📁 Encontradas {len(all_images)} imagens no total")
    
    # Listar as imagens de treino e teste
    train_images = [f for f in all_images if f.endswith(('_01.bmp', '_02.bmp', '_01.png', '_02.png'))]
    test_images = [f for f in all_images if f.endswith(('_03.bmp', '_03.png'))]
    
    print(f"📚 Imagens de treino: {len(train_images)}")
    print(f"🧪 Imagens de teste: {len(test_images)}")
    
    if not train_images:
        print("❌ ERRO: Nenhuma imagem de treino encontrada!")
        return
    
    if not test_images:
        print("⚠️  AVISO: Nenhuma imagem de teste encontrada. Usando apenas treino para validação.")
        test_images = train_images  # Fallback para validação

    # Variáveis para armazenar características e rótulos
    features = []
    labels = []
    test_features = []
    test_labels = []

    # Criar diretórios necessários
    os.makedirs("segmentacao/lines", exist_ok=True)
    os.makedirs("etapas_preprocessamento", exist_ok=True)

    # ===== PROCESSAR IMAGENS DE TREINO =====
    print("\n" + "=" * 50)
    print("PROCESSANDO IMAGENS DE TREINO")
    print("=" * 50)
    
    train_features_count = 0
    
    for i, image_path in enumerate(train_images, 1):
        print(f"\n🎯 Processando treino ({i}/{len(train_images)}): {image_path}")
        
        try:
            # Caminho completo da imagem
            image_full_path = os.path.join(image_dir, image_path)

            # ===== PRÉ-PROCESSAMENTO =====
            print("  🔄 1/4 - Pré-processamento...")
            gray, binary = Preprocessing.preprocess_image(image_full_path)
            if binary is None:
                print(f"  ❌ Falha no pré-processamento de {image_path}")
                continue

            print("  🔄 2/4 - Correção de inclinação...")
            gray_corr, bin_corr = Preprocessing.correct_skew(gray, binary)

            print("  🔄 3/4 - Esqueletização...")
            skeleton = Preprocessing.skeletonize_image(bin_corr, save_step=True)

            # ===== SEGMENTAÇÃO =====
            print("  🔄 4/4 - Segmentação...")
            line_imgs, line_boxes = Segmentation.segment_lines(gray_corr, bin_corr)
            print(f"  ✅ Segmentadas {len(line_imgs)} linhas")

            if not line_imgs:
                print(f"  ⚠️  Nenhuma linha detectada em {image_path}")
                continue

            # Processar cada linha
            line_features_count = 0
            for line_idx, (line_img, (top, bot)) in enumerate(zip(line_imgs, line_boxes), 1):
                try:
                    # Salvar imagem da linha
                    line_save_path = f"segmentacao/lines/train_{os.path.splitext(image_path)[0]}_line_{line_idx}.png"
                    Segmentation.save_gray(line_img, line_save_path)

                    # Segmentar palavras na linha
                    word_imgs, word_boxes_x, word_boxes_xyxy, line_skel = Segmentation.segment_words_by_components(
                        line_img, join_ratio=0.018, min_area=25
                    )
                    
                    print(f"    📝 Linha {line_idx}: {len(word_imgs)} palavras detectadas")

                    # Processar cada palavra
                    for word_idx, (wimg, bbox) in enumerate(zip(word_imgs, word_boxes_xyxy), 1):
                        try:
                            # Extrair características do grafo
                            feature = Classifier.extract_graph_features(wimg)
                            
                            if feature is not None and len(feature) > 0:
                                features.append(feature)
                                labels.append(i)  # Usando índice da imagem como label
                                line_features_count += 1
                                train_features_count += 1
                                
                                if word_idx <= 3:  # Log apenas das primeiras palavras
                                    print(f"      📊 Palavra {word_idx}: {len(feature)} características")
                                
                        except Exception as e:
                            print(f"      ❌ Erro extraindo características da palavra {word_idx}: {e}")
                            continue

                except Exception as e:
                    print(f"    ❌ Erro processando linha {line_idx}: {e}")
                    continue

            print(f"  ✅ Extraídas {line_features_count} características da imagem")

        except Exception as e:
            print(f"❌ ERRO crítico processando {image_path}:")
            print(f"   {str(e)}")
            print(f"   Traceback: {traceback.format_exc()}")
            continue

    print(f"\n✅ TREINO FINALIZADO: {train_features_count} características extraídas de {len(train_images)} imagens")

    # ===== PROCESSAR IMAGENS DE TESTE =====
    print("\n" + "=" * 50)
    print("PROCESSANDO IMAGENS DE TESTE")
    print("=" * 50)
    
    test_features_count = 0
    
    for i, image_path in enumerate(test_images, 1):
        print(f"\n🧪 Processando teste ({i}/{len(test_images)}): {image_path}")
        
        try:
            # Caminho completo da imagem
            image_full_path = os.path.join(image_dir, image_path)

            # ===== PRÉ-PROCESSAMENTO =====
            print("  🔄 1/4 - Pré-processamento...")
            gray, binary = Preprocessing.preprocess_image(image_full_path)
            if binary is None:
                print(f"  ❌ Falha no pré-processamento de {image_path}")
                continue

            print("  🔄 2/4 - Correção de inclinação...")
            gray_corr, bin_corr = Preprocessing.correct_skew(gray, binary)

            print("  🔄 3/4 - Esqueletização...")
            skeleton = Preprocessing.skeletonize_image(bin_corr, save_step=True)

            # ===== SEGMENTAÇÃO =====
            print("  🔄 4/4 - Segmentação...")
            line_imgs, line_boxes = Segmentation.segment_lines(gray_corr, bin_corr)
            print(f"  ✅ Segmentadas {len(line_imgs)} linhas")

            if not line_imgs:
                print(f"  ⚠️  Nenhuma linha detectada em {image_path}")
                continue

            # Processar cada linha
            line_features_count = 0
            for line_idx, (line_img, (top, bot)) in enumerate(zip(line_imgs, line_boxes), 1):
                try:
                    # Salvar imagem da linha
                    line_save_path = f"segmentacao/lines/test_{os.path.splitext(image_path)[0]}_line_{line_idx}.png"
                    Segmentation.save_gray(line_img, line_save_path)

                    # Segmentar palavras na linha
                    word_imgs, word_boxes_x, word_boxes_xyxy, line_skel = Segmentation.segment_words_by_components(
                        line_img, join_ratio=0.018, min_area=25
                    )
                    
                    print(f"    📝 Linha {line_idx}: {len(word_imgs)} palavras detectadas")

                    # Processar cada palavra
                    for word_idx, (wimg, bbox) in enumerate(zip(word_imgs, word_boxes_xyxy), 1):
                        try:
                            # Extrair características do grafo
                            feature = Classifier.extract_graph_features(wimg)
                            
                            if feature is not None and len(feature) > 0:
                                test_features.append(feature)
                                test_labels.append(i)  # Usando índice da imagem como label
                                line_features_count += 1
                                test_features_count += 1
                                
                                if word_idx <= 3:  # Log apenas das primeiras palavras
                                    print(f"      📊 Palavra {word_idx}: {len(feature)} características")
                                
                        except Exception as e:
                            print(f"      ❌ Erro extraindo características da palavra {word_idx}: {e}")
                            continue

                except Exception as e:
                    print(f"    ❌ Erro processando linha {line_idx}: {e}")
                    continue

            print(f"  ✅ Extraídas {line_features_count} características da imagem")

        except Exception as e:
            print(f"❌ ERRO crítico processando {image_path}:")
            print(f"   {str(e)}")
            continue

    print(f"\n✅ TESTE FINALIZADO: {test_features_count} características extraídas de {len(test_images)} imagens")

    # ===== VERIFICAÇÃO FINAL DOS DADOS =====
    print("\n" + "=" * 50)
    print("VERIFICAÇÃO FINAL DOS DADOS")
    print("=" * 50)
    
    if len(features) == 0:
        print("❌ ERRO CRÍTICO: Nenhuma característica foi extraída do treino!")
        return
    
    if len(test_features) == 0:
        print("⚠️  AVISO: Nenhuma característica de teste extraída. Usando dados de treino para validação.")
        test_features = features
        test_labels = labels

    print(f"📊 Dimensões dos dados:")
    print(f"   Treino: {len(features)} amostras, {len(features[0])} características cada")
    print(f"   Teste:  {len(test_features)} amostras, {len(test_features[0])} características cada")
    print(f"   Labels únicos no treino: {len(set(labels))}")
    print(f"   Labels únicos no teste:  {len(set(test_labels))}")

    # ===== CLASSIFICAÇÃO =====
    print("\n" + "=" * 50)
    print("INICIANDO CLASSIFICAÇÃO")
    print("=" * 50)
    
    try:
        # Converter para arrays numpy
        print("🔧 Convertendo dados para arrays numpy...")
        train_features_array = np.array(features)
        train_labels_array = np.array(labels)
        test_features_array = np.array(test_features)
        test_labels_array = np.array(test_labels)

        print(f"📐 Formatos:")
        print(f"   X_train: {train_features_array.shape}")
        print(f"   y_train: {train_labels_array.shape}")
        print(f"   X_test:  {test_features_array.shape}")
        print(f"   y_test:  {test_labels_array.shape}")

        # Verificar se há valores NaN ou infinitos
        if np.any(np.isnan(train_features_array)) or np.any(np.isinf(train_features_array)):
            print("⚠️  AVISO: Valores NaN ou infinitos detectados. Corrigindo...")
            train_features_array = np.nan_to_num(train_features_array)
            test_features_array = np.nan_to_num(test_features_array)

        # Treinar classificador
        print("🤖 Treinando classificadores...")
        classifier = Classifier()
        classifier.train(train_features_array, train_labels_array)

        print("🔮 Fazendo previsões com todos os modelos...")
        predictions = classifier.predict(test_features_array)

        # Calcular acurácias para TODOS os modelos
        accuracies = {}
        for model_name, pred in predictions.items():
            accuracy = accuracy_score(test_labels_array, pred)
            accuracies[model_name] = accuracy

        print("\n" + "=" * 60)
        print("🎯 RESULTADOS COMPLETOS (FIEL AO ARTIGO)")
        print("=" * 60)

        # Modelos Individuais
        print("\n📊 MODELOS INDIVIDUAIS:")
        print(f"   Decision Tree:    {accuracies['decision_tree'] * 100:.2f}%")
        print(f"   k-NN:             {accuracies['knn'] * 100:.2f}%") 
        print(f"   SVM:              {accuracies['svm'] * 100:.2f}%")
        print(f"   Naive Bayes:      {accuracies['naive_bayes'] * 100:.2f}%")

        # Ensemble Methods
        print("\n📊 MÉTODOS ENSEMBLE:")
        print(f"   Random Forest:    {accuracies['random_forest'] * 100:.2f}%")
        print(f"   AdaBoost:         {accuracies['adaboost'] * 100:.2f}%")
        print(f"   Stacking:         {accuracies['stacking'] * 100:.2f}%")
        print(f"   Hard Voting:      {accuracies['hard_voting'] * 100:.2f}%")

        # Encontrar melhor modelo
        best_model = max(accuracies, key=accuracies.get)
        print(f"\n🏆 MELHOR MODELO: {best_model} ({accuracies[best_model] * 100:.2f}%)")
        
        # Estatísticas adicionais
        total_time = time.time() - start_time
        print(f"\n⏰ Tempo total de execução: {total_time:.2f} segundos")
        print(f"📊 Total de características processadas: {train_features_count + test_features_count}")
        print(f"🏁 Processamento concluído com sucesso!")

    except Exception as e:
        print(f"❌ ERRO durante a classificação:")
        print(f"   {str(e)}")
        print(f"   Traceback: {traceback.format_exc()}")

if __name__ == "__main__":
    main()