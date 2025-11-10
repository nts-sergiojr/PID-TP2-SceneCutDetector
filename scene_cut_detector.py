# SceneCutDetector - usa as funções do seu arquivo feature_extraction.py
from feature_extraction import (
    extract_video_features,
    compute_entropy_divergence_series,
    entropy_divergence,
    detect_scene_cuts_by_entropy,
)
import matplotlib.pyplot as plt
import numpy as np
import os

class SceneCutDetector:
    """
    Classe para extrair features de um vídeo e detectar cortes de cena
    usando divergência de entropia entre histogramas locais (ou BIC).
    """
    def __init__(
        self,
        descriptor='hist',        # 'hist' ou 'bic'
        grid=(2,3),
        skip_frame=30,
        bins=(8,8,8),
        resize_factor=1.0,
        threshold_factor=2.0,
        min_gap=2,
        verbose=True
    ):
        self.descriptor = descriptor
        self.grid = grid
        self.skip_frame = skip_frame
        self.bins = bins
        self.resize_factor = resize_factor
        self.threshold_factor = threshold_factor
        self.min_gap = min_gap
        self.verbose = verbose

        # estados preenchidos após extração
        self.frame_indices = None
        self.features = None
        self.divergences = None
        self.threshold = None
        self.cuts = None
        self.raw_peaks = None

    def extract_features(self, video_path):
        """
        Extrai features do vídeo usando extract_video_features (do seu módulo).
        Popula self.frame_indices e self.features.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Vídeo não encontrado: {video_path}")

        fi, feats = extract_video_features(
            video_path,
            descriptor=self.descriptor,
            grid=self.grid,
            skip_frame=self.skip_frame,
            bins=self.bins,
            resize_factor=self.resize_factor,
            verbose=self.verbose
        )
        self.frame_indices = fi
        self.features = feats
        # limpa resultados antigos
        self.divergences = None
        self.threshold = None
        self.cuts = None
        self.raw_peaks = None
        return fi, feats

    def detect_cuts(self, plot=True, return_raw=False):
        """
        Detecta cortes com base na divergência de entropia.
        - Se return_raw=True retorna todos os picos brutos (frames onde divergência>threshold).
        - Caso contrário retorna cortes agrupados seguindo a lógica original (min_gap).
        Retorna (cuts_list, divergences, threshold).
        """
        if self.features is None or self.frame_indices is None:
            raise RuntimeError("Extraia as features primeiro com .extract_features(video_path)")

        # calcular divergências (vetorizado)
        self.divergences = compute_entropy_divergence_series(self.features)
        mean_div, std_div = self.divergences.mean(), self.divergences.std()
        self.threshold = mean_div + self.threshold_factor * std_div
        print(f"Divergência média: {mean_div:.4f}, desvio padrão: {std_div:.4f}, limiar: {self.threshold:.4f}")
        # índices de candidatos (relativos à lista features) -> +1 porque divergences aligned between i and i+1
        condition = self.divergences < self.threshold
        candidate_idxs = np.where(
            condition
        )[0] + 1
        self.raw_peaks = [self.frame_indices[i] for i in candidate_idxs]

        # Se o usuário quer os picos brutos, retorna já aqui (mantendo plot opcional)
        if return_raw:
            cuts_list = self.raw_peaks
            # plot opcional (mostra apenas picos brutos)
            if plot:
                self._plot_divergences(show_grouped=False)
            self.cuts = cuts_list
            print(f"Cortes detectados (picos brutos): {len(cuts_list)}")
            return cuts_list, self.divergences, self.threshold

        # Caso contrário, aplica agrupamento por min_gap (mesma lógica que antes)
        if len(self.raw_peaks) <= 1:
            self.cuts = self.raw_peaks
        else:
            cuts_grouped = []
            current_group = [self.raw_peaks[0]]
            for f in self.raw_peaks[1:]:
                if f - current_group[-1] <= self.min_gap:
                    current_group.append(f)
                else:
                    cuts_grouped.append(current_group[0])
                    current_group = [f]
            cuts_grouped.append(current_group[0])
            self.cuts = cuts_grouped

        if plot:
            self._plot_divergences(show_grouped=True)

        print(f"Cortes detectados (agrupados): {len(self.cuts)}")
        return self.cuts, self.divergences, self.threshold

    def _plot_divergences(self, show_grouped=True):
        """
        Plot interno das divergências com opções para mostrar só picos brutos
        ou também os cortes agrupados (caso existam).
        """
        import matplotlib.pyplot as plt
        if self.divergences is None:
            raise RuntimeError("Execute detect_cuts() antes do plot interno.")

        plt.figure(figsize=(10,4))
        plt.plot(self.frame_indices[:-1], self.divergences, label='Divergência de Entropia')
        plt.axhline(self.threshold, color='red', linestyle='--', label=f'Limiar = μ + {self.threshold_factor}σ')
        condition = self.divergences < self.threshold
        # picos brutos (sempre plotados)
        if self.raw_peaks:
            # para posicionar, buscamos valor de divergência interpolado
            xs_raw = [self.frame_indices.index(f) for f in self.raw_peaks]  # index na lista frame_indices
            ys_raw = [self.divergences[x-1] if x-1 >= 0 else self.divergences[0] for x in xs_raw]
            plt.scatter([self.frame_indices[i-1] for i in np.where(condition)[0]+1],
                        [self.divergences[i-1] for i in np.where(condition)[0]+1],
                        color='orange', s=40, label='Picos brutos')

        # cortes agrupados (opcional)
        if show_grouped and self.cuts:
            plt.scatter(self.cuts,
                        [np.interp(f, self.frame_indices[:-1], self.divergences) for f in self.cuts],
                        color='red', s=60, marker='o', label='Cortes agrupados')

        plt.title("Detecção de Cenas por Divergência de Entropia")
        plt.xlabel("Frame")
        plt.ylabel("Divergência")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def save_cuts_txt(self, path, cuts_list=None, as_seconds=False, fps=None):
        """
        Salva cortes em arquivo .txt (um valor por linha).
        - as_seconds: se True, converte índices de frame -> tempo (s) usando fps (obrigatório)
        - cuts_list: lista a salvar (padrão usa self.cuts)
        """
        if cuts_list is None:
            cuts_list = self.cuts
        if cuts_list is None:
            raise RuntimeError("Nenhuma lista de cortes fornecida e nenhum corte detectado ainda.")

        if as_seconds:
            if fps is None:
                raise ValueError("Para salvar em segundos, forneça o fps do vídeo.")
            lines = [str(int(round(f / fps))) for f in cuts_list]
        else:
            lines = [str(f) for f in cuts_list]

        with open(path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))
        if self.verbose:
            print(f"Salvo {len(lines)} cortes em {path}")

    def reset(self):
        """Reseta o estado interno (features / resultados)."""
        self.frame_indices = None
        self.features = None
        self.divergences = None
        self.threshold = None
        self.cuts = None
        self.raw_peaks = None

    def plot_detection_results(self, ref_cuts):
        """
        Plota os resultados da detecção de cortes, se disponíveis.
        """
        tolerance = 30  # quantos frames de diferença ainda consideramos correto

        true_positives = []
        false_positives = []
        false_negatives = []

        # Verifica TP e FP
        if not self.cuts:
            print("Nenhum corte detectado para plotar resultados.")
            return

        for cut in self.cuts:
            if any(abs(cut - ref) <= tolerance for ref in ref_cuts):
                true_positives.append(cut)
            else:
                false_positives.append(cut)

        # Verifica FN
        for ref in ref_cuts:
            if not any(abs(ref - cut) <= tolerance for cut in self.cuts):
                false_negatives.append(ref)

        # Plot to compare cuts_frames and ref_cuts
        plt.figure(figsize=(12, 4))
        plt.scatter(ref_cuts, [1] * len(ref_cuts), color='blue', marker='o', s=100, label='Ground Truth Cuts')
        plt.scatter(self.cuts, [0.9] * len(self.cuts), color='red', marker='x', s=100, label='Detected Cuts')

        # Indicate TP, FP, FN on the plot
        for cut in true_positives:
            plt.annotate('TP', (cut, 0.9), textcoords="offset points", xytext=(0,10), ha='center', color='green')
        for cut in false_positives:
            plt.annotate('FP', (cut, 0.9), textcoords="offset points", xytext=(0,10), ha='center', color='orange')
        for ref in false_negatives:
            plt.annotate('FN', (ref, 1), textcoords="offset points", xytext=(0,10), ha='center', color='purple')


        plt.yticks([0.9, 1], ['Detected', 'Ground Truth'])
        plt.xlabel("Frame Index")
        plt.title("Comparison of Ground Truth Cuts and Detected Cuts")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.show()
