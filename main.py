import os
import pandas as pd
import numpy as np
import torch
import warnings
from sklearn.preprocessing import MinMaxScaler

# Ignorowanie drobnych ostrzeżeń PyTorch
warnings.filterwarnings("ignore")

# Tymczasowo wyłączamy TimeSeriesDataset, dopóki data_loader nie będzie gotowy
# from src.data_loader import TimeSeriesDataset
from src.genetic import GeneticAlgorithm
from src.fitness import FitnessEvaluator
from src.utils import ResultsLogger
# Analizator zakomentowany na razie – uruchomimy go po zebraniu danych
# from src.evolution_analyzer import EvolutionAnalyzer

def main():
    print("Inicjalizacja środowiska badawczego (Faza 2.0)...")

    # Ścieżka do Twojego tymczasowego testowego datasetu ze wszystkimi kolumnami
    data_path = 'data/Test_data.csv'

    # Tymczasowe rozwiązanie: ładujemy gotowy testowy dataset, ignorując src.data_loader
    try:
        df_ready = pd.read_csv(data_path, index_col=0, parse_dates=True)

        # Usuwamy ewentualne wiersze z wartościami NaN
        df_ready = df_ready.replace([np.inf, -np.inf], np.nan)
        df_ready = df_ready.dropna()

        # Sprawdzamy czy mamy 14 kolumn (z OHLC)
        feature_cols = ['Open', 'High', 'Low', 'Close', 'Log_Returns', 'Volume', 'Volume_Change',
                        'RSI', 'Volatility', 'Momentum', 'Log_Intraday_Return', 'Daily_Range',
                        'SMA_10', 'SMA_50']

        # ...
        available_cols = [col for col in feature_cols if col in df_ready.columns]
        max_features = len(available_cols) - 2

        # ---  (Исключаем Log_Returns из скейлера) ---
        log_returns_idx = available_cols.index('Log_Returns')
        sma_10_idx = available_cols.index('SMA_10') if 'SMA_10' in available_cols else log_returns_idx
        sma_50_idx = available_cols.index('SMA_50') if 'SMA_50' in available_cols else log_returns_idx

        # Копируем сырые данные
        data_2d = df_ready[available_cols].values.copy()

        # Находим индексы всех колонок КРОМЕ Log_Returns
        cols_to_scale = [i for i in range(len(available_cols)) if i != log_returns_idx]

        # Масштабируем всё, кроме таргета
        scaler = MinMaxScaler(feature_range=(0, 1))
        data_2d[:, cols_to_scale] = scaler.fit_transform(data_2d[:, cols_to_scale])
        # -----------------------------------------------------------

        print(f"Dane wczytane pomyślnie z {data_path}! Kształt tablicy 2D: {data_2d.shape}")
# ...
        print(f"Dostępne cechy dla GA: {max_features}")

    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {data_path}. Upewnij się, że plik testowy istnieje.")
        return
    except Exception as e:
        print(f"Błąd ładowania danych: {e}")
        return

    # Inicjalizacja komponentów
    population_size = 20  # Można zwiększyć w zależności od sprzętu
    num_generations = 100  # Optymalnie 50-100 na nocne testowanie

    logger = ResultsLogger()
    ga = GeneticAlgorithm(population_size=population_size, max_features=max_features)
    evaluator = FitnessEvaluator(data_2d)

    # Główna pętla ewolucji
    for gen in range(num_generations):
        print(f"\n--- Rozpoczęcie Pokolenia {gen} ---")

        for i, ind in enumerate(ga.population):
            # Ewaluator tnie dane w locie, testuje metodą Walk-Forward
            # i zwraca średni Sharpe Ratio oraz RMSE
            sharpe, rmse = evaluator.evaluate(ind)

            # W Fazie 2.0 Fitness to zyskowność (Sharpe Ratio)
            ind.fitness = sharpe
            ind.metrics['rmse'] = rmse  # Zapisujemy rmse do statystyk

            # Logowanie na żywo w konsoli (używamy \r aby nadpisywać linijkę)
            print(f"Gen {gen} | Ind {i+1:2d}/{population_size} | Sharpe: {sharpe:6.3f} | RMSE: {rmse:.4f} | {ind.genome['model_type'].upper()}", end='\r')

            # Zapis do potężnego pliku Mega-Logging
            logger.log_individual(gen, i, ind, rmse)

        print() # Przejście do nowej linii po zakończeniu oceny populacji

        # Pobranie najlepszego osobnika (pod kątem wskaźnika Sharpe'a)
        best_ind = max(ga.population, key=lambda x: x.fitness)
        logger.log_generation_summary(gen, best_ind, best_ind.metrics['rmse'])

        # Podsumowanie pokolenia
        print(f"\n--- Podsumowanie Pokolenia {gen} ---")
        print(f"Najlepszy Sharpe Ratio: {best_ind.fitness:.4f} (RMSE: {best_ind.metrics['rmse']:.4f})")
        print(f"Maska cech: {best_ind.genome['feature_mask']} | Opcja SMA: {best_ind.genome['sma_choice']}")
        print(f"Architektura: {best_ind.genome['model_type'].upper()} {best_ind.genome['layers']}")
        print(f"Okno pamięci (seq_len): {best_ind.genome['seq_len']} dni | Horyzont predykcji: +{best_ind.genome['horizon']} dni")
        print("-" * 60)

        # Ewoluuj tylko jeśli to nie jest ostatnie pokolenie
        if gen < num_generations - 1:
            # Przekazujemy numer pokolenia, by odpalić 'kataklizm' (hypermutation) co 5 pokoleń
            ga.evolve(gen)

    print("\nOptymalizacja Research-Level (Faza 2.0) zakończona!")
    print("Pliki 'evolution_history.csv' oraz 'best_individuals_only.csv' czekają w folderze results/ na analizę.")

if __name__ == "__main__":
    main()