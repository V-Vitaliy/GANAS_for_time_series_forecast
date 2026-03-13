import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import os

class EvolutionAnalyzer:
    def __init__(self, csv_path='results/evolution_history.csv'):
        """
        Inicjalizacja analizatora ewolucji.
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Nie znaleziono pliku logów: {csv_path}")

        self.df = pd.read_csv(csv_path)
        self._preprocess()

    def _preprocess(self):
        """
        Wstępne przetwarzanie danych.
        """
        # Konwersja maski cech "1011" -> [1, 0, 1, 1]
        self.df['feature_list'] = self.df['feature_mask'].apply(lambda x: [int(i) for i in str(x)])

        self.df['layers_list'] = self.df['layers'].apply(lambda x: [int(i) for i in str(x).split('-')])
        self.df['num_layers'] = self.df['layers_list'].apply(len)
        self.df['total_neurons'] = self.df['layers_list'].apply(sum)

    def save_report(self, output_path='results/evolution_report.pdf'):
        """
        Generowanie i zapisywanie raportu PDF z wykresami.
        """
        print(f"Generowanie raportu: {output_path}...")

        with PdfPages(output_path) as pdf:
            fig1 = self._plot_fitness_progress()
            pdf.savefig(fig1)
            plt.close(fig1)

            fig2 = self._plot_feature_importance()
            pdf.savefig(fig2)
            plt.close(fig2)

            fig3 = self._plot_hyperparams_dist()
            pdf.savefig(fig3)
            plt.close(fig3)

            fig4 = self._create_summary_page()
            pdf.savefig(fig4)
            plt.close(fig4)

        print("Raport został pomyślnie zapisany.")

    def _plot_fitness_progress(self):
        """
        Wykres postępu dopasowania (fitness) i RMSE.
        """
        stats = self.df.groupby('generation').agg({
            'fitness': ['max', 'mean'],
            'rmse': ['min', 'mean']
        })

        fig, ax1 = plt.subplots(figsize=(10, 6))

        ax1.plot(stats.index, stats[('fitness', 'max')], color='green', label='Max Fitness', marker='o', linewidth=2)
        ax1.plot(stats.index, stats[('fitness', 'mean')], color='green', alpha=0.3, label='Mean Fitness', linestyle='--')
        ax1.set_xlabel('Pokolenie')
        ax1.set_ylabel('Fitness (1/RMSE)', color='green')
        ax1.tick_params(axis='y', labelcolor='green')

        ax2 = ax1.twinx()
        ax2.plot(stats.index, stats[('rmse', 'min')], color='red', label='Min RMSE', marker='x', linewidth=2)
        ax2.set_ylabel('RMSE', color='red')
        ax2.tick_params(axis='y', labelcolor='red')

        plt.title('Postęp optymalizacji Algorytmu Genetycznego', pad=20)
        fig.tight_layout()
        ax1.grid(True, alpha=0.3)
        return fig

    def _plot_feature_importance(self):
        """
        Wykres istotności cech na podstawie najlepszych osobników.
        """
        top_individuals = self.df[self.df['fitness'] >= self.df['fitness'].quantile(0.75)]
        masks = np.array(top_individuals['feature_list'].tolist())
        importance = masks.mean(axis=0)

        fig, ax = plt.subplots(figsize=(10, 6))
        colors = plt.cm.viridis(importance)
        bars = ax.bar(range(1, len(importance) + 1), importance, color=colors, edgecolor='black')

        ax.set_title('Częstotliwość wyboru cech (Top 25% osobników)', pad=20)
        ax.set_xlabel('Opóźnienie czasowe (numer cechy)')
        ax.set_ylabel('Prawdopodobieństwo włączenia do modelu')
        ax.set_xticks(range(1, len(importance) + 1))
        ax.set_ylim(0, 1.1)
        ax.grid(axis='y', linestyle='--', alpha=0.7)

        return fig

    def _plot_hyperparams_dist(self):
        """
        Wykresy rozkładu hiperparametrów.
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        sns.scatterplot(data=self.df, x='lr', y='rmse', hue='generation', palette='viridis', ax=ax1)
        ax1.set_title('LR vs RMSE (według pokoleń)')
        ax1.set_xscale('log')

        sns.histplot(self.df['total_neurons'], kde=True, ax=ax2, color='orange')
        ax2.set_title('Rozkład całkowitej liczby neuronów')

        plt.tight_layout()
        return fig

    def _create_summary_page(self):
        """
        Tworzenie strony podsumowania tekstowego w raporcie.
        """
        best_row = self.df.loc[self.df['fitness'].idxmax()]

        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis('off')

        summary_text = (
            "Raport końcowy z działania Algorytmu Genetycznego\n"
            "================================================\n\n"
            f"Najlepszy wynik znaleziony w pokoleniu: {int(best_row['generation'])}\n"
            f"Minimalny RMSE: {float(best_row['rmse']):.6f}\n"
            f"Maksymalny Fitness: {float(best_row['fitness']):.6f}\n\n"
            "Optymalna konfiguracja:\n"
            "--------------------------\n"
            f"Maska cech: {best_row['feature_mask']}\n"
            f"Architektura warstw: {best_row['layers']}\n"
            f"Learning Rate: {float(best_row['lr']):.6f}\n"
            f"Liczba epok: {int(best_row['epochs'])}\n\n"
            "Analiza zakończona pomyślnie."
        )

        ax.text(0.1, 0.95, summary_text, transform=ax.transAxes,
                fontsize=12, family='monospace', verticalalignment='top')

        return fig

    def get_best_config(self):
        """
        Zwraca najlepszą konfigurację jako słownik.
        """
        return self.df.loc[self.df['fitness'].idxmax()].to_dict()
