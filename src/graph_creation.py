import numpy as np
import cv2
import networkx as nx
from skimage.morphology import skeletonize
from scipy.spatial.distance import euclidean

class GraphKPGraph:
    """
    Grafo leve de KeyPoints no CONTORNO do esqueleto (muito mais rápido/estável que grafo de pixels).
    - Nós: KPs por desvio angular local.
    - Arestas: apenas vizinhos do mesmo contorno (stroke).
    - Peso: distância euclidiana normalizada.
    """

    def __init__(self, curv_thr_deg=8.0, win=7, step=1, nms_radius=5):
        self.graph = nx.Graph()
        self.curv_thr = np.deg2rad(curv_thr_deg)
        self.win = max(3, int(win))
        self.step = max(1, int(step))
        self.nms_r = max(1, int(nms_radius))

    @staticmethod
    def _binary_255(img):
        if img.dtype != np.uint8:
            img = img.astype(np.uint8)
        _, b = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY)
        return b

    @staticmethod
    def _contours_from_skeleton(skel):
        b = GraphKPGraph._binary_255(skel)
        contours, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return contours

    @staticmethod
    def _angle(p0, p1):
        return np.arctan2(p1[1]-p0[1], p1[0]-p0[0])

    def detect_keypoints(self, skeleton_image, return_sequences=False):
        seqs = []
        contours = self._contours_from_skeleton(skeleton_image)

        for cnt in contours:
            pts = cnt[:, 0, :]  # Nx2
            if len(pts) < (self.win + 2):
                continue
            pts = pts[::self.step]
            n = len(pts)
            half = self.win // 2

            dev = []
            for i in range(half, n - half):
                a1 = self._angle(pts[i-half], pts[i])
                a2 = self._angle(pts[i], pts[i+half])
                d = a2 - a1
                d = np.arctan2(np.sin(d), np.cos(d))  # normaliza [-pi, pi]
                dev.append(abs(d))
            dev = np.array(dev) if len(dev) else np.zeros(0)

            cand_idx = (np.where(dev >= self.curv_thr)[0] + half) if len(dev) else np.array([], dtype=int)

            # NMS ao longo da sequência
            vals = dev[cand_idx - half] if len(cand_idx) else np.array([])
            order = np.argsort(-vals) if len(vals) else []
            taken = np.zeros(len(pts), dtype=bool)
            kept_idxs = []
            for oi in order:
                i = cand_idx[oi]
                a = max(0, i - self.nms_r)
                b = min(len(pts), i + self.nms_r + 1)
                if taken[a:b].any():
                    continue
                kept_idxs.append(i)
                taken[i] = True

            # garante extremos
            if len(pts) > 0:
                kept_idxs = [0] + sorted(kept_idxs) + [len(pts)-1]

            seq = [(int(pts[i][0]), int(pts[i][1])) for i in kept_idxs]
            # remove duplicatas consecutivas
            seq_dedup = [seq[0]] if seq else []
            for p in seq[1:]:
                if p != seq_dedup[-1]:
                    seq_dedup.append(p)
            if len(seq_dedup) >= 2:
                seqs.append(seq_dedup)

        if return_sequences:
            return seqs
        return [p for s in seqs for p in s]

    def create_graph_from_sequences(self, kp_sequences, norm_factor=1.0):
        self.graph.clear()
        node_idx = 0
        for seq in kp_sequences:
            if len(seq) < 2:
                continue
            idxs = []
            for (x, y) in seq:
                self.graph.add_node(node_idx, pos=(float(x), float(y)))
                idxs.append(node_idx)
                node_idx += 1
            for a, b in zip(idxs[:-1], idxs[1:]):
                (x1, y1) = self.graph.nodes[a]["pos"]
                (x2, y2) = self.graph.nodes[b]["pos"]
                w = euclidean((x1, y1), (x2, y2)) / (norm_factor + 1e-8)
                self.graph.add_edge(a, b, weight=w)

    @staticmethod
    def _angles_of_edges(G):
        angs = []
        for u, v in G.edges():
            x1, y1 = G.nodes[u]["pos"]
            x2, y2 = G.nodes[v]["pos"]
            angs.append(np.arctan2(y2 - y1, x2 - x1))
        return np.array(angs) if len(angs) else np.zeros(0)

    @staticmethod
    def _hist(x, bins):
        if x.size == 0:
            return np.zeros(len(bins)-1, dtype=np.float32)
        h, _ = np.histogram(x, bins=bins)
        h = h.astype(np.float32)
        h /= (h.sum() + 1e-8)
        return h

    @staticmethod
    def _degree_hist(G):
        degs = np.array([d for _, d in G.degree()], dtype=np.int32)
        if degs.size == 0:
            return np.zeros(4, dtype=np.float32)  # deg=0,1,2,3+
        h = np.zeros(4, dtype=np.float32)
        h[0] = np.sum(degs == 0)
        h[1] = np.sum(degs == 1)
        h[2] = np.sum(degs == 2)
        h[3] = np.sum(degs >= 3)
        h /= (h.sum() + 1e-8)
        return h

    @staticmethod
    def _bbox_norm(points_xy):
        xs = points_xy[:, 0]
        ys = points_xy[:, 1]
        w = float(xs.max() - xs.min() + 1)
        h = float(ys.max() - ys.min() + 1)
        diag = np.sqrt(w*w + h*h)
        return w, h, diag

    @staticmethod
    def extract_graph_features(image):
        """
        Retorna um vetor de ~26 features, robustas e normalizadas por escala.
        - Usa grafo de keypoints (rápido).
        - Normaliza comprimentos por diagonal do bounding box.
        - Agrega informações de ângulo (hist. 8 bins), graus (0/1/2/3+), etc.
        """
        if image is None:
            return np.zeros(26, dtype=np.float32)

        # garante binária texto=255
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = 255 - binary

        skel = (skeletonize(binary > 0).astype("uint8")) * 255
        if skel.sum() == 0:
            return np.zeros(26, dtype=np.float32)

        pts = np.argwhere(skel > 0)
        pts_xy = np.stack([pts[:,1], pts[:,0]], axis=1).astype(np.float32)
        w, h, diag = GraphKPGraph._bbox_norm(pts_xy)

        # KP graph
        gk = GraphKPGraph()
        kp_seqs = gk.detect_keypoints(skel, return_sequences=True)
        gk.create_graph_from_sequences(kp_seqs, norm_factor=diag if diag > 0 else 1.0)
        G = gk.graph

        # se falhar, retorna zero
        if G.number_of_nodes() == 0:
            return np.zeros(26, dtype=np.float32)

        # contagens básicas
        n_nodes = float(G.number_of_nodes())
        n_edges = float(G.number_of_edges())
        density = nx.density(G) if n_nodes > 1 else 0.0

        # graus
        degs = np.array([d for _, d in G.degree()], dtype=np.float32)
        deg_mean = float(degs.mean()) if degs.size else 0.0
        deg_std  = float(degs.std())  if degs.size else 0.0
        deg_hist = GraphKPGraph._degree_hist(G)  # 4 bins normalizados

        # comprimentos de aresta (já normalizados)
        el = np.array([d["weight"] for _, _, d in G.edges(data=True)], dtype=np.float32)
        el_mean = float(el.mean()) if el.size else 0.0
        el_std  = float(el.std())  if el.size else 0.0

        # ângulos (hist 8 bins)
        angs = GraphKPGraph._angles_of_edges(G)
        ang_bins = np.linspace(-np.pi, np.pi, 9)  # 8 bins
        ang_hist = GraphKPGraph._hist(angs, bins=ang_bins)  # 8 valores

        # bbox + formas
        aspect = float(w / (h + 1e-8))
        compact = float((w * h) / ((el.sum()**2) + 1e-8))  # area / per^2
        balance_x = float(np.mean(np.abs(pts_xy[:,0] - pts_xy[:,0].mean()))) / (w + 1e-8)

        # componentes (do grafo de KPs)
        n_comp = float(nx.number_connected_components(G))

                # monta vetor fixo (garante sempre o mesmo comprimento)
        feats = [
            n_nodes, n_edges, density,
            deg_mean, deg_std,
            el_mean, el_std,
            aspect, compact, balance_x,
            w, h, n_comp
        ]
        feats = np.array(feats, dtype=np.float32)

        # ajusta para garantir tamanhos consistentes
        deg_hist = np.array(deg_hist, dtype=np.float32)
        ang_hist = np.array(ang_hist, dtype=np.float32)

        # garante tamanho fixo (4 para deg_hist, 8 para ang_hist)
        if deg_hist.shape[0] < 4:
            deg_hist = np.pad(deg_hist, (0, 4 - deg_hist.shape[0]), mode='constant')
        elif deg_hist.shape[0] > 4:
            deg_hist = deg_hist[:4]

        if ang_hist.shape[0] < 8:
            ang_hist = np.pad(ang_hist, (0, 8 - ang_hist.shape[0]), mode='constant')
        elif ang_hist.shape[0] > 8:
            ang_hist = ang_hist[:8]

        feats = np.concatenate([feats, deg_hist, ang_hist], axis=0)

        # segurança extra — sempre retorna vetor 26
        if feats.shape[0] != 26:
            feats = np.resize(feats, 26)

        return feats.astype(np.float32)

