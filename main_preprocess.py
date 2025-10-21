from src.preprocessing import Preprocessing
from src.segmentation import Segmentation
import os
import cv2
import numpy as np
import time
import pickle
import json

# REMOVER O SAVE_INTERVAL - SALVAR TODAS AS IMAGENS
def save_processed_data(data, file_path):
    """Salva dados processados em arquivo"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"💾 Dados salvos em: {file_path}")

def save_image_info(info, file_path):
    """Salva informações das imagens em JSON"""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"📄 Informações salvas em: {file_path}")

def main_preprocess():
    print("=" * 60)
    print("🔧 PRÉ-PROCESSAMENTO E SEGMENTAÇÃO")
    print("=" * 60)
    
    start_time = time.time()
    
    # Diretórios
    image_dir = "images"
    output_dir = "processed_data"
    
    # Verificar se o diretório existe
    if not os.path.exists(image_dir):
        print(f"❌ ERRO: Diretório '{image_dir}' não encontrado!")
        return
    
    # Listar todas as imagens
    all_images = [f for f in os.listdir(image_dir) if f.endswith(('.bmp', '.png', '.jpg', '.jpeg'))]
    
    if not all_images:
        print(f"❌ ERRO: Nenhuma imagem encontrada no diretório '{image_dir}'")
        return
    
    print(f"📁 Encontradas {len(all_images)} imagens no total")
    
    # Criar diretórios de saída
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/images", exist_ok=True)
    os.makedirs(f"{output_dir}/lines", exist_ok=True)
    os.makedirs(f"{output_dir}/words", exist_ok=True)
    os.makedirs(f"{output_dir}/metadata", exist_ok=True)
    
    # Informações das imagens processadas
    image_info = {
        'total_images': len(all_images),
        'processed_images': 0,
        'failed_images': [],
        'processing_time': 0,
        'images_data': {}
    }
    
    processed_count = 0
    
    for i, image_path in enumerate(all_images, 1):

        try:
            # Caminho completo da imagem
            image_full_path = os.path.join(image_dir, image_path)
            base_name = os.path.splitext(image_path)[0]
            
            # ===== PRÉ-PROCESSAMENTO =====
            gray, binary = Preprocessing.preprocess_image(image_full_path)
            if binary is None:
                print(f"  ❌ Falha no pré-processamento de {image_path}")
                image_info['failed_images'].append(image_path)
                continue

            gray_corr, bin_corr = Preprocessing.correct_skew(gray, binary)

            skeleton = Preprocessing.skeletonize_image(bin_corr, save_step=True)
            
            # ✅ SALVAR IMAGENS PROCESSADAS (SEMPRE)
            cv2.imwrite(f"{output_dir}/images/{base_name}_binary.png", bin_corr)
            cv2.imwrite(f"{output_dir}/images/{base_name}_skeleton.png", skeleton)
            
            # ===== SEGMENTAÇÃO =====
            line_imgs, line_boxes = Segmentation.segment_lines(gray_corr, bin_corr)

            if not line_imgs:
                print(f"  ⚠️  Nenhuma linha detectada em {image_path}")
                image_info['failed_images'].append(image_path)
                continue

            # Informações desta imagem
            image_data = {
                'original_path': image_path,
                'processed_path': f"{output_dir}/images/{base_name}_binary.png",
                'skeleton_path': f"{output_dir}/images/{base_name}_skeleton.png",
                'lines_count': len(line_imgs),
                'words_count': 0,
                'line_data': []
            }
            
            # Processar cada linha
            total_words = 0
            for line_idx, (line_img, (top, bot)) in enumerate(zip(line_imgs, line_boxes), 1):
                try:
                    # ✅ SALVAR IMAGEM DA LINHA (SEMPRE)
                    line_save_path = f"{output_dir}/lines/{base_name}_line_{line_idx}.png"
                    Segmentation.save_gray(line_img, line_save_path)
                    
                    # Segmentar palavras na linha
                    word_imgs, word_boxes_x, word_boxes_xyxy, line_skel = Segmentation.segment_words_by_components(
                        line_img, join_ratio=0.018, min_area=25
                    )
                    
                    line_data = {
                        'line_number': line_idx,
                        'position': {'top': int(top), 'bottom': int(bot)},
                        'words_count': len(word_imgs),
                        'line_path': line_save_path,
                        'words': []
                    }
                    
                    total_words += len(word_imgs)
                    
                    # ✅ SALVAR CADA PALAVRA (SEMPRE)
                    for word_idx, (wimg, (x1, y1, x2, y2)) in enumerate(zip(word_imgs, word_boxes_xyxy), 1):
                        word_save_path = f"{output_dir}/words/{base_name}_line{line_idx}_word{word_idx}.png"
                        Segmentation.save_gray(wimg, word_save_path)
                        
                        word_data = {
                            'word_number': word_idx,
                            'position': {'x1': int(x1), 'y1': int(y1), 'x2': int(x2), 'y2': int(y2)},
                            'image_path': word_save_path,
                            'size': {'width': int(wimg.shape[1]), 'height': int(wimg.shape[0])}
                        }
                        line_data['words'].append(word_data)
                    
                    image_data['line_data'].append(line_data)
                    
                except Exception as e:
                    print(f"    ❌ Erro processando linha {line_idx}: {e}")
                    continue
            
            image_data['words_count'] = total_words
            image_info['images_data'][base_name] = image_data
            processed_count += 1
            

        except Exception as e:
            print(f"❌ ERRO crítico processando {image_path}:")
            print(f"   {str(e)}")
            image_info['failed_images'].append(image_path)
            continue
    
    # Finalizar informações
    image_info['processed_images'] = processed_count
    image_info['processing_time'] = time.time() - start_time
    
    # Salvar dados processados
    save_image_info(image_info, f"{output_dir}/metadata/processing_info.json")
    
    # Salvar lista de imagens para treino/teste
    train_images = [f for f in all_images if f.endswith(('_01.bmp', '_02.bmp', '_01.png', '_02.png'))]
    test_images = [f for f in all_images if f.endswith(('_03.bmp', '_03.png'))]
    
    split_info = {
        'train_images': train_images,
        'test_images': test_images,
        'all_images': all_images
    }
    save_image_info(split_info, f"{output_dir}/metadata/data_split.json")
    
    print(f"\n✅ PRÉ-PROCESSAMENTO CONCLUÍDO!")
    print(f"📊 Estatísticas:")
    print(f"   • Imagens totais: {len(all_images)}")
    print(f"   • Imagens processadas: {processed_count}")
    print(f"   • Imagens com falha: {len(image_info['failed_images'])}")
    print(f"   • Tempo total: {image_info['processing_time']:.2f} segundos")
    print(f"   • Dados salvos em: {output_dir}/")
    print(f"\n🎯 Próximo passo: Execute 'main_classify.py' para classificação!")

if __name__ == "__main__":
    main_preprocess()