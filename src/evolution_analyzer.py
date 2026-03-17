import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import os

class EvolutionAnalyzer:
    def __init__(self, csv_path='../results/evolution_history.csv'):
        """
        Inicjalizacja analizatora. Wczytuje logi z Fazy 2.0 (Mega-Logging).
        """
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Nie znaleziono pliku logów: {csv_path}")

        # ZABEZPIECZENIE: Automatyczne czyszczenie pliku ze starych logów (Faza 1.0)
        self._auto_clean_logs(csv_path)

        # Wczytujemy plik. DODANO dtype={'feature_mask': str}, aby Pandas nie usuwał wiodących zer z masek!
        self.df = pd.read_csv(csv_path, sep=',', encoding='utf-8-sig', dtype={'feature_mask': str})

        print(f"\n--- DEBUG: Wczytano plik CSV ---")
        print(f"Liczba wierszy (po czyszczeniu): {len(self.df)}")
        print(f"Wykryte kolumny przed czyszczeniem: {list(self.df.columns)}")

        self._preprocess()

    def _auto_clean_logs(self, csv_path):
        """
        Skanuje plik linia po linii przed wczytaniem go przez Pandas.
        Jeśli znajdzie stare wiersze (które mają 8 kolumn zamiast 13),
        automatycznie je usuwa.
        """
        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()

        valid_lines = []
        removed_count = 0

        for line in lines:
            if line.count(',') >= 12:
                valid_lines.append(line)
            else:
                removed_count += 1

        if removed_count > 0:
            print(f"UWAGA: Znaleziono i usunięto {removed_count} starych wierszy z pliku {csv_path}.")
            with open(csv_path, 'w', encoding='utf-8-sig') as f:
                f.writelines(valid_lines)

    def _preprocess(self):
        """
        Przekształca stringi z CSV z powrotem na listy i liczby.
        """
        self.df.columns = self.df.columns.str.strip().str.lower()
        self.df.columns = self.df.columns.str.replace('"', '').str.replace("'", "")

        print(f"Kolumny po czyszczeniu: {list(self.df.columns)}\n")

        rename_map = {
            'gen': 'generation',
            'id': 'ind_id',
            'fitness': 'fitness_sharpe',
            'sharpe': 'fitness_sharpe'
        }
        self.df.rename(columns=rename_map, inplace=True)

        if 'generation' not in self.df.columns:
            raise KeyError(f"Krytyczny błąd: W pliku CSV wciąż brakuje kolumny 'generation'. "
                           f"Obecne kolumny to: {list(self.df.columns)}.")

        # Definiujemy nazwy bazowych 12 cech
        self.feature_names = [
            'Open', 'High', 'Low', 'Close', 'Log_Returns', 'Volume',
            'Volume_Change', 'RSI', 'Volatility', 'Momentum',
            'Log_Intraday', 'Daily_Range'
        ]

        # POPRAWKA 1: Zapobiega błędowi "inhomogeneous shape".
        # Zapewnia, że maska ma zawsze równo 12 znaków (dodaje zera z przodu, jeśli Pandas je uciął)
        num_features = len(self.feature_names)
        self.df['feature_list'] = self.df['feature_mask'].apply(
            lambda x: [int(i) for i in str(x).replace('.0', '').zfill(num_features)]
        )

        def parse_layers(x):
            if pd.isna(x) or str(x).strip() == "":
                return []
            return [int(i) for i in str(x).split('-')]

        self.df['layers_list'] = self.df['layers'].apply(parse_layers)
        self.df['num_layers'] = self.df['layers_list'].apply(len)

    def save_report(self, output_path='../results/final_research_report.pdf'):
        """
        Generuje wielostronicowy raport PDF z wykresami analitycznymi.
        """
        print(f"Generowanie raportu naukowego do: {output_path}...")

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        sns.set_theme(style="whitegrid")

        with PdfPages(output_path) as pdf:
            fig1 = self._plot_fitness_progress()
            pdf.savefig(fig1)
            plt.close(fig1)

            fig2 = self._plot_architecture_distribution()
            if fig2:
                pdf.savefig(fig2)
                plt.close(fig2)

            fig3 = self._plot_memory_vs_horizon()
            pdf.savefig(fig3)
            plt.close(fig3)

            fig4 = self._plot_feature_survival()
            pdf.savefig(fig4)
            plt.close(fig4)

            fig5 = self._create_summary_page()
            pdf.savefig(fig5)
            plt.close(fig5)

        print("Raport PDF został wygenerowany pomyślnie!")

    def _plot_fitness_progress(self):
        stats = self.df.groupby('generation')['fitness_sharpe'].agg(['max', 'mean', 'median'])

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(stats.index, stats['max'], color='forestgreen', label='Max Sharpe (Najlepszy osobnik)', linewidth=2.5)
        ax.plot(stats.index, stats['mean'], color='limegreen', label='Mean Sharpe (Średnia populacji)', linestyle='--')
        ax.plot(stats.index, stats['median'], color='darkseagreen', label='Median Sharpe', linestyle=':')

        # APLIKACJA ADAPTACYJNEJ SKALI Y
        # Obliczamy minimum i maksimum z naszych danych
        min_val = stats[['max', 'mean', 'median']].min().min()
        max_val = stats[['max', 'mean', 'median']].max().max()

        # Dodajemy 10% marginesu dla czytelności wykresu
        margin = (max_val - min_val) * 0.1
        if margin == 0:
            margin = 0.5 # Zabezpieczenie, gdyby wszystkie osobniki miały dokładnie ten sam wynik

        # Ustawiamy ścisłe limity osi Y, co "zoomuje" wykres na mikrowahania
        ax.set_ylim(min_val - margin, max_val + margin)

        # Rysujemy czerwoną linię 0 TYLKO, jeśli mieści się w widocznym, przybliżonym obszarze
        if (min_val - margin) <= 0 <= (max_val + margin):
            ax.axhline(0, color='red', linestyle='-', alpha=0.3, linewidth=2)

        ax.set_title('Progres Ewolucji: Optymalizacja Sharpe Ratio', fontsize=14, pad=15)
        ax.set_xlabel('Pokolenie')
        ax.set_ylabel('Sharpe Ratio (Skorygowany Zysk)')
        ax.legend(loc='lower right')
        fig.tight_layout()

        return fig

    def _plot_architecture_distribution(self):
        """Wykres 2: Który typ modelu dominuje wśród najlepszych."""
        try:
            # Rozwiązanie błędu 'generation' -> używamy rank() zamiast problematycznego apply()
            # 1. Przypisujemy rangi dla osobników w każdym pokoleniu (najlepszy Sharpe = 1.0)
            ranks = self.df.groupby('generation')['fitness_sharpe'].rank(method='first', ascending=False)

            # 2. Liczymy ilu było osobników w każdym pokoleniu
            pop_sizes = self.df.groupby('generation')['generation'].transform('count')

            # 3. Wyznaczamy próg 25% (zabezpieczenie by był min. 1)
            thresholds = (pop_sizes * 0.25).clip(lower=1)

            # 4. Filtrujemy tylko elity
            top_inds = self.df[ranks <= thresholds]

            # 5. Zliczamy występowanie architektur
            arch_counts = top_inds.groupby(['generation', 'model_type']).size().unstack(fill_value=0)

            fig, ax = plt.subplots(figsize=(10, 6))
            arch_counts.plot.area(ax=ax, alpha=0.7, cmap='Set2')

            ax.set_title('Ewolucja Architektury: Przetrwanie Gatunków (Top 25% Populacji)', fontsize=14, pad=15)
            ax.set_xlabel('Pokolenie')
            ax.set_ylabel('Liczba osobników w elicie')
            ax.legend(title='Typ Modelu')
            fig.tight_layout()
            return fig
        except Exception as e:
            print(f"Pominięto wykres architektury (zbyt mało danych): {e}")
            return None

    def _plot_memory_vs_horizon(self):
        profitable = self.df[self.df['fitness_sharpe'] > 0]
        if len(profitable) < 5:
            profitable = self.df

        fig, ax = plt.subplots(figsize=(10, 6))

        sns.kdeplot(
            data=profitable, x="seq_len", y="horizon",
            fill=True, cmap="mako", alpha=0.8, ax=ax,
            cbar=True, cbar_kws={'label': 'Gęstość osobników'}
        )

        top_10 = profitable.nlargest(10, 'fitness_sharpe')
        ax.scatter(top_10['seq_len'], top_10['horizon'], color='red', s=50, label='Top 10 Modeli', zorder=5)

        ax.set_title('Pamięć vs Horyzont (Tylko zarabiające strategie)', fontsize=14, pad=15)
        ax.set_xlabel('Długość okna historii (seq_len)')
        ax.set_ylabel('Horyzont predykcji (t+n dni)')
        ax.legend()
        fig.tight_layout()

        return fig

    def _plot_feature_survival(self):
        top_elites = self.df.nlargest(max(10, int(len(self.df) * 0.1)), 'fitness_sharpe')

        masks = np.array(top_elites['feature_list'].tolist())
        importance = masks.mean(axis=0) * 100

        sma_10_freq = (top_elites['sma_choice'] == 1).mean() * 100
        sma_50_freq = (top_elites['sma_choice'] == 2).mean() * 100

        all_features = self.feature_names + ['SMA_10 (Genetyczne)', 'SMA_50 (Genetyczne)']
        all_importance = list(importance) + [sma_10_freq, sma_50_freq]

        sorted_data = sorted(zip(all_features, all_importance), key=lambda x: x[1], reverse=False)
        features, scores = zip(*sorted_data)

        fig, ax = plt.subplots(figsize=(10, 8))

        bars = ax.barh(features, scores, color=sns.color_palette("viridis", len(features)))

        ax.set_title('Feature Survival Rate: Co napędza zyskowne strategie? (Top 10%)', fontsize=14, pad=15)
        ax.set_xlabel('Procent obecności w elitarnych genomach (%)')

        for bar in bars:
            width = bar.get_width()
            ax.text(width + 1, bar.get_y() + bar.get_height()/2, f'{width:.1f}%', va='center', fontsize=10)

        ax.set_xlim(0, 110)
        fig.tight_layout()

        return fig

    def _create_summary_page(self):
        best_row = self.df.loc[self.df['fitness_sharpe'].idxmax()]

        fig, ax = plt.subplots(figsize=(8.5, 11))
        ax.axis('off')

        # Upewniamy się, że maska ma odpowiednią długość również tutaj
        mask_str = str(best_row['feature_mask']).replace('.0', '').zfill(len(self.feature_names))
        mask = [int(i) for i in mask_str]

        active_features = [self.feature_names[i] for i, val in enumerate(mask) if val == 1]
        if best_row['sma_choice'] == 1:
            active_features.append('SMA_10')
        elif best_row['sma_choice'] == 2:
            active_features.append('SMA_50')

        features_str = "\n  - ".join([""] + active_features)

        summary_text = (
            "RAPORT OPTYMALIZACJI STRATEGII (FAZA 2.0)\n"
            "=======================================================\n\n"
            f"GLOBALNE OPTIMUM ZNALEZIONE W POKOLENIU: {int(best_row['generation'])}\n"
            f"ID Osobnika: {best_row['ind_id']}\n\n"
            "METRYKI FINANSOWE:\n"
            "-------------------------------------------------------\n"
            f" => Sharpe Ratio (Zysk/Ryzyko): {float(best_row['fitness_sharpe']):.4f}\n"
            f" => RMSE (Błąd predykcji):      {float(best_row['rmse']):.6f}\n\n"
            "ARCHITEKTURA SIECI NEURONOWEJ:\n"
            "-------------------------------------------------------\n"
            f" => Typ Modelu:                 {str(best_row['model_type']).upper()}\n"
            f" => Układ warstw ukrytych:      {best_row['layers']}\n"
            f" => Całkowita liczba wag:       {int(best_row['model_size'])} parametrów\n"
            f" => Learning Rate (LR):         {float(best_row['lr']):.6f}\n"
            f" => Epoki (Walk-Forward):       {int(best_row['epochs'])}\n\n"
            "PARAMETRY CZASOWE (MEMORY & HORIZON):\n"
            "-------------------------------------------------------\n"
            f" => Pamięć wstecz (Seq_Len):    {int(best_row['seq_len'])} dni\n"
            f" => Horyzont predykcji:         t + {int(best_row['horizon'])} dni\n\n"
            "WYKORZYSTANE DANE (SURVIVED FEATURES):\n"
            "-------------------------------------------------------"
            f"{features_str}"
        )

        ax.text(0.05, 0.95, summary_text, transform=ax.transAxes,
                fontsize=11, family='monospace', verticalalignment='top')

        return fig

if __name__ == "__main__":
    try:
        analyzer = EvolutionAnalyzer('../results/evolution_history.csv')
        analyzer.save_report('../results/final_research_report.pdf')
    except Exception as e:
        print(f"Błąd podczas analizy: {e}")