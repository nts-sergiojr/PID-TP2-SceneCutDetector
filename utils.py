import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

def read_cuts_file(cuts_path):
    """
    Lê arquivo .txt com tempos (em segundos), uma linha por tempo.
    Retorna lista de floats em segundos.
    Ignora linhas vazias e comentários começando com '#'.
    """
    cuts = []
    with open(cuts_path, 'r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            try:
                cuts.append(float(s))
            except ValueError:
                print(f"Aviso: linha ignorada (não número): {s}")
    cuts = sorted(cuts)
    print(f"Lidos {len(cuts)} cortes de {cuts_path}")
    return cuts

def get_video_properties(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir o vídeo: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else None
    cap.release()
    props = {
        'fps': fps,
        'total_frames': total_frames,
        'width': width,
        'height': height,
        'duration_s': duration
    }
    return props

def seconds_to_frame(sec, fps):
    """
    Converte tempo (segundos) para índice de frame (int, 0-index).
    Usa rounding para pegar frame mais próximo.
    """
    return int(round(sec * fps))

def read_frame_at(video_path, frame_idx):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    # converter BGR -> RGB para exibição com matplotlib
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame_rgb

def is_blank(frame, tol=5):
    """Retorna True se o frame for praticamente preto ou branco."""
    mean_val = frame.mean()
    return mean_val < tol or mean_val > (255 - tol)

def preview_cuts_frames(video_path, cuts_seconds, max_preview=12, max_skip=30, props=None):
    """
    Exibe miniaturas dos frames correspondentes aos tempos de corte.
    Caso o frame seja totalmente preto ou branco, avança até max_skip frames.
    """
    if props is None:
        props = get_video_properties(video_path)
    fps = props['fps']
    dur = props['duration_s']
    ref_cuts = []
    previews = cuts_seconds[:max_preview]
    n = len(previews)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(4*cols, 3*rows))


    for i, s in enumerate(previews):
        frame_idx = seconds_to_frame(s, fps)
        frame = read_frame_at(video_path, frame_idx)

        # Se frame for inválido ou branco/preto, tenta próximos até max_skip
        skip_count = 0
        while (frame is None or is_blank(frame)) and skip_count < max_skip:
            skip_count += 1
            frame_idx += 1
            frame = read_frame_at(video_path, frame_idx)

        plt.subplot(rows, cols, i+1)
        if frame is None:
            plt.title(f"{s:.2f}s (sem frame válido)")
            plt.axis('off')
            continue

        plt.imshow(frame)
        plt.title(f"{s:.2f}s (frame {frame_idx})")
        plt.axis('off')
        ref_cuts.append(frame_idx)

    plt.tight_layout()
    plt.show()
    return ref_cuts

def suggested_frame_skip(fps, target_seconds=1.0):
    """
    Retorna um salto de frames aproximadamente equivalente a target_seconds.
    """
    return max(1, int(round(fps * target_seconds)))