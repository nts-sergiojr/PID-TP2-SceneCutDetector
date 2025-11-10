import cv2
import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# 1. HISTOGRAMA LOCAL
# ==========================================================
def extract_local_histogram(frame, grid=(2, 2), color_space='HSV', bins=(8, 8, 8)):
    """
    Extrai histograma local de um frame usando um particionamento em grade.

    Parâmetros:
      frame : np.ndarray (BGR ou RGB)
      grid  : tuple(int, int) -> (linhas, colunas)
      color_space : 'RGB' ou 'HSV'
      bins : tuple -> número de bins por canal

    Retorna:
      feature_vector : np.ndarray (1D)
    """
    if frame is None:
        raise ValueError("Frame inválido para extração de histograma.")

    # Converter para o espaço de cor desejado
    if color_space.upper() == 'HSV':
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        ranges = [0, 180, 0, 256, 0, 256]
    else:
        img = frame
        ranges = [0, 256, 0, 256, 0, 256]

    h, w, _ = img.shape
    gx, gy = grid
    dx, dy = w // gy, h // gx

    hist_list = []

    for i in range(gx):
        for j in range(gy):
            # Recorta região
            x0, y0 = j * dx, i * dy
            x1, y1 = (j + 1) * dx, (i + 1) * dy
            cell = img[y0:y1, x0:x1]

            # Calcula histograma 3D (colorido)
            hist = cv2.calcHist([cell], [0, 1, 2], None, bins, ranges)
            hist = cv2.normalize(hist, hist).flatten()
            hist_list.append(hist)

    # Concatena todos os histogramas locais
    feature_vector = np.concatenate(hist_list)
    return feature_vector


# ==========================================================
# 2. BIC LOCAL (Border/Interior Classification)
# ==========================================================
def extract_local_bic(frame, grid=(2, 2), bins=16, color_space='HSV', gradient_thresh=15):
    """
    Extrai o descritor BIC (Border/Interior Classification) localmente.

    Parâmetros:
      frame : np.ndarray (BGR ou RGB)
      grid  : tuple(int, int) -> (linhas, colunas)
      bins  : int -> número de bins de cor
      color_space : 'RGB' ou 'HSV'
      gradient_thresh : float -> limiar de gradiente para detectar bordas

    Retorna:
      feature_vector : np.ndarray (1D)
    """
    if frame is None:
        raise ValueError("Frame inválido para extração de BIC.")

    # Converter para o espaço de cor
    if color_space.upper() == 'HSV':
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        ranges = [0, 180, 0, 256, 0, 256]
    else:
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ranges = [0, 256, 0, 256, 0, 256]

    h, w, _ = img.shape
    gx, gy = grid
    dx, dy = w // gy, h // gx

    feature_list = []

    for i in range(gx):
        for j in range(gy):
            x0, y0 = j * dx, i * dy
            x1, y1 = (j + 1) * dx, (i + 1) * dy
            cell = img[y0:y1, x0:x1]

            # Converte para cinza para detectar bordas
            gray = cv2.cvtColor(cell, cv2.COLOR_HSV2BGR)
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

            # Calcula gradiente para detectar bordas
            grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(grad_x, grad_y)
            border_mask = (mag > gradient_thresh).astype(np.uint8)
            interior_mask = 1 - border_mask

            # Histograma de cores para região de borda
            hist_border = cv2.calcHist([cell], [0, 1, 2], border_mask, [bins]*3, ranges)
            hist_interior = cv2.calcHist([cell], [0, 1, 2], interior_mask, [bins]*3, ranges)

            hist_border = cv2.normalize(hist_border, hist_border).flatten()
            hist_interior = cv2.normalize(hist_interior, hist_interior).flatten()

            feature_list.append(hist_border)
            feature_list.append(hist_interior)

    feature_vector = np.concatenate(feature_list)
    return feature_vector


def preview_bic_masks(frame, grid=(2, 2), color_space='HSV', gradient_thresh=15, hspace=-0.85, wspace=0.1):
    """
    Mostra o mapa de bordas (BIC) e o mapa de interior para cada partição da imagem,
    com controle fino de espaçamento vertical/horizontal.
    """
    if frame is None:
        raise ValueError("Frame inválido.")

    # Converter para o espaço de cor desejado
    if color_space.upper() == 'HSV':
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    else:
        img = frame.copy()

    h, w, _ = img.shape
    grid_x, grid_y = grid
    dx, dy = w // grid_y, h // grid_x

    plt.figure(figsize=(4 * grid_y, 6 * grid_x))
    plot_idx = 1

    for i in range(grid_x):
        for j in range(grid_y):
            x0, y0 = j * dx, i * dy
            x1, y1 = (j + 1) * dx, (i + 1) * dy
            cell = img[y0:y1, x0:x1]

            # Converter para cinza (para gradiente)
            gray = cv2.cvtColor(cell, cv2.COLOR_HSV2BGR)
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

            grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            mag = cv2.magnitude(grad_x, grad_y)

            border_mask = (mag > gradient_thresh).astype(np.uint8) * 255
            interior_mask = 255 - border_mask

            # === Exibir as 3 imagens (original, borda, interior)
            plt.subplot(grid_x, grid_y * 3, plot_idx)
            plt.imshow(cv2.cvtColor(cell, cv2.COLOR_HSV2RGB))
            plt.title(f"({i},{j}) - RGB", fontsize=10)
            plt.axis('off')

            plt.subplot(grid_x, grid_y * 3, plot_idx + 1)
            plt.imshow(border_mask, cmap='gray')
            plt.title("Bordas", fontsize=10)
            plt.axis('off')

            plt.subplot(grid_x, grid_y * 3, plot_idx + 2)
            plt.imshow(interior_mask, cmap='gray')
            plt.title("Interior", fontsize=10)
            plt.axis('off')

            plot_idx += 3

    plt.subplots_adjust(hspace=hspace, wspace=wspace)
    plt.show()

def plot_feature_vector(feature, grid=(2, 3), title="Histograma Local"):
    """
    Exibe o vetor de características como gráfico de linha, separado por regiões da grade.
    """
    feature = np.array(feature).flatten()
    num_cells = grid[0] * grid[1]
    cell_len = len(feature) // num_cells

    plt.figure(figsize=(10, 4))
    for i in range(num_cells):
        start = i * cell_len
        end = (i + 1) * cell_len
        plt.plot(range(start, end), feature[start:end], label=f"Célula {i+1}")

    plt.title(title)
    plt.xlabel("Índice no vetor")
    plt.ylabel("Intensidade normalizada")
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_feature_heatmap(feature, grid=(2,3), title="Mapa de calor do vetor de características"):
    """
    Mostra o vetor de características como um mapa de calor (heatmap),
    onde cada linha corresponde a uma célula da grade.
    """
    feature = np.array(feature).flatten()
    num_cells = grid[0] * grid[1]
    cell_len = len(feature) // num_cells

    matrix = feature.reshape(num_cells, cell_len)

    plt.figure(figsize=(10, 3))
    plt.imshow(matrix, aspect='auto', cmap='viridis')
    plt.colorbar(label="Intensidade normalizada")
    plt.title(title)
    plt.xlabel("Índice do vetor (bins de cor)")
    plt.ylabel("Célula da grade")
    plt.yticks(range(num_cells), [f"Célula {i+1}" for i in range(num_cells)])
    plt.tight_layout()
    plt.show()

def compare_hist_features(f1, f2, grid=(2,3)):
    """
    Compara visualmente dois vetores de características locais.
    Mostra o módulo da diferença entre eles como heatmap.
    """
    f1, f2 = np.array(f1).flatten(), np.array(f2).flatten()
    diff = np.abs(f1 - f2)
    num_cells = grid[0] * grid[1]
    cell_len = len(diff) // num_cells
    matrix = diff.reshape(num_cells, cell_len)

    plt.figure(figsize=(10, 3))
    plt.imshow(matrix, aspect='auto', cmap='magma')
    plt.colorbar(label="|Diferença|")
    plt.title("Diferença entre histogramas locais")
    plt.xlabel("Índice (bins)")
    plt.ylabel("Célula da grade")
    plt.yticks(range(num_cells), [f"Célula {i+1}" for i in range(num_cells)])
    plt.tight_layout()
    plt.show()

def preview_frame_grid(frame, grid=(2,3), alpha=0.4):
    h, w, _ = frame.shape
    gx, gy = grid
    dx, dy = w // gy, h // gx

    plt.imshow(frame)
    plt.title("Frame original", fontsize=12)
    for i in range(1, gx):
        plt.axhline(i * dy, color='white', linestyle='--', linewidth=1)
    for j in range(1, gy):
        plt.axvline(j * dx, color='white', linestyle='--', linewidth=1)

    for i in range(gx):
            for j in range(gy):
                cx = j * dx + dx // 2
                cy = i * dy + dy // 2
                plt.text(cx, cy, f"({i},{j})", color='white',
                            fontsize=10, ha='center', va='center',
                            bbox=dict(facecolor=(0,0,0, 0.4), edgecolor='none', pad=2))
    plt.axis('off')
    plt.show()

def preview_local_histograms(frame, grid=(2,3), color_space='HSV', bins=(8,8,8), alpha=0.4, hspace=-0.85, wspace=0.1):
    """
    Mostra o frame original com a grid e índices de células,
    e ao lado exibe a matriz de histogramas locais no mesmo layout.
    """
    if frame is None:
        raise ValueError("Frame inválido.")

    # Converter espaço de cor
    if color_space.upper() == 'HSV':
        img = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
        ranges = [0, 180, 0, 256, 0, 256]
    else:
        img = frame
        ranges = [0, 256, 0, 256, 0, 256]

    h, w, _ = img.shape
    gx, gy = grid
    dx, dy = w // gy, h // gx

    # Figura principal com 2 colunas: imagem + grade de histogramas
    plt.figure()

    for i in range(gx):
        for j in range(gy):
            x0, y0 = j * dx, i * dy
            x1, y1 = (j + 1) * dx, (i + 1) * dy
            cell = img[y0:y1, x0:x1]

            # Extrai histograma da célula
            hist = cv2.calcHist([cell], [0, 1, 2], None, bins, ranges)
            hist = cv2.normalize(hist, hist).flatten()

            # Plota histograma
            plt.subplot(gx, gy, i * gy + j + 1)
            plt.plot(hist, linewidth=2)
            plt.xticks([])
            plt.yticks([])
            plt.title(f"({i},{j})", fontsize=8, pad=2)

    plt.show()
