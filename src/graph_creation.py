import numpy as np
import networkx as nx
from scipy.spatial.distance import euclidean
from scipy.stats import entropy
import cv2
from skimage.morphology import skeletonize
from collections import defaultdict

class GraphKPGraph:
    @staticmethod
    def extract_graph_features(image):
        """
        Extrai características estruturais do grafo - VERSÃO OTIMIZADA
        """
        if G.number_of_nodes() < 15 or G.number_of_edges() < 10:
            return np.zeros(15)


        if image is None or image.size == 0:
            return np.zeros(11)  # 11 features do artigo
        
        try:
            # Converter para binário se necessário
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                gray = image
            
            # Binarização
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            binary = 255 - binary  # Inverter: texto=255, fundo=0
            
            # Esqueletização
            skeleton = skeletonize(binary > 0).astype(np.uint8) * 255
            
            # Encontrar coordenadas dos pixels do esqueleto
            points = np.argwhere(skeleton > 0)
            if len(points) < 2:
                return np.zeros(11)
            
            # ===== CONSTRUÇÃO DO GRAFO OTIMIZADA =====
            G = nx.Graph()
            
            # Mapear coordenadas para índices rapidamente
            coord_to_idx = {}
            for idx, (y, x) in enumerate(points):
                G.add_node(idx, pos=(x, y))
                coord_to_idx[(y, x)] = idx
            
            # Conectar apenas pixels adjacentes (4-vizinhança) de forma eficiente
            directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]  # 4-vizinhança
            
            for idx, (y, x) in enumerate(points):
                for dy, dx in directions:
                    neighbor = (y + dy, x + dx)
                    if neighbor in coord_to_idx:
                        neighbor_idx = coord_to_idx[neighbor]
                        if neighbor_idx > idx:  # Evitar duplicatas
                            dist = euclidean((x, y), (x + dx, y + dy))
                            G.add_edge(idx, neighbor_idx, weight=dist)
            
            if G.number_of_nodes() < 2 or G.number_of_edges() == 0:
                return np.zeros(11)
            
            # ===== EXTRAIR 11 FEATURES (CONFORME ARTIGO) =====
            features = []
            
            # 1-4: CHARACTER FEATURES
            features.append(G.number_of_nodes())      # Complexidade estrutural
            features.append(G.number_of_edges())      # Conectividade
            features.append(nx.density(G))           # Densidade do grafo
            
            # Variabilidade angular
            angles = []
            for u, v in G.edges():
                x1, y1 = G.nodes[u]["pos"]
                x2, y2 = G.nodes[v]["pos"]
                angle = np.arctan2(y2 - y1, x2 - x1)
                angles.append(angle)
            features.append(np.std(angles) if angles else 0)
            
            # 5-8: WORD FEATURES  
            n_components = nx.number_connected_components(G)
            features.append(n_components)             # Número de componentes
            
            # Comprimento total do traço
            total_length = sum(data['weight'] for _, _, data in G.edges(data=True))
            features.append(total_length)
            
            # Regularidade do traço
            edge_lengths = [data['weight'] for _, _, data in G.edges(data=True)]
            features.append(np.std(edge_lengths) if edge_lengths else 0)
            
            # Compactidade
            x_coords = [G.nodes[n]["pos"][0] for n in G.nodes()]
            y_coords = [G.nodes[n]["pos"][1] for n in G.nodes()]
            width = max(x_coords) - min(x_coords) + 1
            height = max(y_coords) - min(y_coords) + 1
            area = width * height
            perimeter = total_length
            compactness = area / (perimeter ** 2 + 1e-6)
            features.append(compactness)
            
            # 9-11: LINE FEATURES
            features.append(width / (height + 1e-6))  # Proporção
            features.append(height)                   # Extensão vertical
            
            # Balanceamento horizontal
            x_center = np.mean(x_coords)
            horizontal_balance = np.mean([abs(x - x_center) for x in x_coords])
            features.append(horizontal_balance)
            
            # Novas features
            avg_clustering = nx.average_clustering(G)
            diameter = nx.diameter(max(nx.connected_components(G), key=len, default=G))
            eccentricity_mean = np.mean(list(nx.eccentricity(G).values()))
            betweenness_mean = np.mean(list(nx.betweenness_centrality(G).values()))


            return np.array([
                num_nodes, num_edges, density,
                mean_degree, std_degree,
                mean_length, std_length, entropy_length,
                mean_angle, std_angle,
                width, height, aspect_ratio, balance_x,
                n_components,
                avg_clustering, diameter, eccentricity_mean, betweenness_mean
            ])

            
        except Exception as e:
            print(f"❌ Erro na extração de features: {e}")
            return np.zeros(11)