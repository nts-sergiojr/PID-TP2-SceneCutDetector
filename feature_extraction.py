import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from descriptors import extract_local_bic, extract_local_histogram

def extract_video_features(
    video_path,
    descriptor='hist',
    grid=(2,3),
    skip_frame=30,
    bins=(8,8,8),
    resize_factor=1.0,
    verbose=True,
):
    """
    Extrai características (descritores) dos frames de um vídeo.

    Parâmetros:
        video_path : str
            Caminho do vídeo.
        descriptor : str
            'hist' para histograma local, 'bic' para BIC local.
        grid : tuple
            Divisão em (linhas, colunas) da grade.
        skip_frame : int
            Número de frames a pular entre amostras (ex: fps ~30 => skip_frame=30 ≈ 1 frame/seg).
        bins : tuple ou int
            Número de bins de cor.
        resize_factor : float
            Fator de redução da imagem antes da extração de features.
            Ex: 0.5 reduz pela metade, 0.25 reduz a 25% do tamanho original.
        verbose : bool
            Exibe barra de progresso.

    Retorna:
        frame_indices : list[int]
        features_matrix : np.ndarray (num_frames x feature_dim)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Erro ao abrir vídeo: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else None

    frame_indices = []
    features = []

    iterator = tqdm(range(0, total_frames, skip_frame), desc="Extraindo frames", disable=not verbose)
    for frame_idx in iterator:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame_bgr = cap.read()
        if not ret:
            continue

        # Reduz o tamanho do frame
        if resize_factor != 1.0:
            new_w = int(frame_bgr.shape[1] * resize_factor)
            new_h = int(frame_bgr.shape[0] * resize_factor)
            frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # Extrai descritor
        if descriptor == 'hist':
            feat = extract_local_histogram(frame_rgb, grid=grid, bins=bins)
        elif descriptor == 'bic':
            feat = extract_local_bic(frame_rgb, grid=grid, bins=bins[0] if isinstance(bins, tuple) else bins)
        else:
            raise ValueError("Descritor inválido. Use 'hist' ou 'bic'.")

        features.append(feat)
        frame_indices.append(frame_idx)

    cap.release()
    features_matrix = np.vstack(features)

    if verbose:
        print(f"\nFrames processados: {len(frame_indices)} / {total_frames}")
        print(f"Dimensão dos vetores: {features_matrix.shape[1]}")
        print(f"Redução aplicada: {resize_factor*100:.0f}% do tamanho original")
        print(f"Duração aproximada: {duration:.2f} s")

    return frame_indices, features_matrix


def entropy_divergence(p, q, eps=1e-10):
    """Calcula a divergência de entropia entre dois histogramas normalizados."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)

    # Normaliza (só por segurança)
    p = p / (np.sum(p) + eps)
    q = q / (np.sum(q) + eps)
    m = 0.5 * (p + q)

    def entropy(x):
        return -np.sum(x * np.log(x + eps))

    return entropy(p) + entropy(q) - 2 * entropy(m)


def compute_entropy_divergence_series(features_matrix):
    """Calcula a divergência de entropia entre frames consecutivos."""
    return np.array([
        entropy_divergence(features_matrix[i], features_matrix[i+1])
        for i in range(len(features_matrix) - 1)
    ])


def detect_scene_cuts_by_entropy(
    features_matrix,
    frame_indices,
    threshold_factor=2.0,
    min_gap=2,
    plot=True
):
    """
    Detecta cortes de cena baseando-se na divergência de entropia entre histogramas locais.
    Agrupa picos consecutivos para evitar múltiplos cortes na mesma transição.

    Parâmetros:
        features_matrix : np.ndarray -> matriz (N_frames x D)
        frame_indices : list[int]
        threshold_factor : float -> multiplica o desvio padrão como limiar
        min_gap : int -> número mínimo de frames entre cortes distintos
        plot : bool -> exibe gráfico temporal

    Retorna:
        cuts_frames : lista de índices de frames considerados como cortes
        divergences : vetor de divergências
        threshold : valor do limiar
    """
    # === Divergência de entropia entre frames consecutivos ===
    divergences = []
    for i in range(len(features_matrix) - 1):
        d = entropy_divergence(features_matrix[i], features_matrix[i+1])
        divergences.append(d)
    divergences = np.array(divergences)

    mean_div, std_div = divergences.mean(), divergences.std()
    threshold = mean_div + threshold_factor * std_div

    # === Frames acima do limiar ===
    candidate_idxs = np.where(divergences > threshold)[0] + 1
    candidate_frames = [frame_indices[i] for i in candidate_idxs]

    if len(candidate_frames) <= 1:
        return candidate_frames, divergences, threshold

    # Filter frames consecutives
    cuts_frames = []
    for i in range(1, len(candidate_frames)):
        if candidate_frames[i] - candidate_frames[i-1] > min_gap:
            cuts_frames.append(candidate_frames[i-1])

    # === Plot ===
    if plot:
        plt.figure(figsize=(10,4))
        plt.plot(frame_indices[:-1], divergences, label='Divergência de Entropia')
        plt.axhline(threshold, color='red', linestyle='--', label=f'Limiar = μ + {threshold_factor}σ')

        plt.scatter([frame_indices[i-1] for i in candidate_idxs],
                    [divergences[i-1] for i in candidate_idxs],
                    color='orange', s=20, label='Picos brutos')

        plt.scatter(cuts_frames,
                    [np.interp(f, frame_indices[:-1], divergences) for f in cuts_frames],
                    color='red', s=60, marker='o', label='Cortes agrupados')

        plt.title("Detecção de Cenas por Divergência de Entropia (Agrupado)")
        plt.xlabel("Frame")
        plt.ylabel("Divergência")
        plt.legend()
        plt.tight_layout()
        plt.show()

    print(f"Cortes detectados (agrupados): {len(cuts_frames)}")
    return cuts_frames, divergences, threshold

