import numpy as np
import networkx as nx
from scipy.spatial.distance import euclidean
from scipy.stats import entropy
import cv2
from skimage.morphology import skeletonize

class GraphKPGraph:
    @staticmethod
    def extract_graph_features(image):
        """
        Extrai características estruturais, geométricas e topológicas do grafo
        formado pelo esqueleto da imagem (versão otimizada).
        """
        if image is None or np.mean(image) == 0:
            return np.zeros(15)

        # Converter e binarizar
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = 255 - binary
        skeleton = skeletonize(binary > 0)

        # Coordenadas dos pixels do esqueleto
        points = np.argwhere(skeleton > 0)
        if len(points) < 2:
            return np.zeros(15)

        # Criar grafo (somente 8-vizinhança imediata)
        G = nx.Graph()
        for idx, (y, x) in enumerate(points):
            G.add_node(idx, pos=(x, y))

        offsets = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]
        point_map = {tuple(p): i for i, p in enumerate(points)}

        for (y, x), i in point_map.items():
            for dy, dx in offsets:
                nb = (y + dy, x + dx)
                if nb in point_map:
                    j = point_map[nb]
                    G.add_edge(i, j, weight=euclidean((x, y), (x+dx, y+dy)))

        if G.number_of_edges() == 0:
            return np.zeros(15)

        # ----- Features estruturais -----
        num_nodes = G.number_of_nodes()
        num_edges = G.number_of_edges()
        density = nx.density(G)

        degrees = np.array([d for _, d in G.degree()])
        mean_degree = np.mean(degrees)
        std_degree = np.std(degrees)

        # ----- Features geométricas -----
        edge_lengths = np.array([d["weight"] for _, _, d in G.edges(data=True)])
        mean_length = np.mean(edge_lengths)
        std_length = np.std(edge_lengths)
        entropy_length = entropy(np.histogram(edge_lengths, bins=10)[0] + 1e-9)

        # Ângulos entre arestas
        angles = []
        for u, v in G.edges():
            x1, y1 = G.nodes[u]["pos"]
            x2, y2 = G.nodes[v]["pos"]
            angles.append(np.arctan2(y2 - y1, x2 - x1))
        mean_angle = np.mean(angles)
        std_angle = np.std(angles)

        # ----- Forma global -----
        ys, xs = points[:, 0], points[:, 1]
        width = np.max(xs) - np.min(xs) + 1
        height = np.max(ys) - np.min(ys) + 1
        aspect_ratio = width / (height + 1e-9)
        balance_x = np.mean(np.abs(xs - np.mean(xs)))

        num_components = nx.number_connected_components(G)

        return np.array([
            num_nodes, num_edges, density,
            mean_degree, std_degree,
            mean_length, std_length, entropy_length,
            mean_angle, std_angle,
            width, height, aspect_ratio, balance_x,
            num_components
        ])
