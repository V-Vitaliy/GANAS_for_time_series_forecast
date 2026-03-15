import os
import os
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

from src.data_loader import TimeSeriesDataset
from src.genetic import GeneticAlgorithm
from src.fitness import FitnessEvaluator
from src.evolution_analyzer import EvolutionAnalyzer
from src.utils import ResultsLogger

def main():
    # 1. Parametry globalne eksperymentu
    data_path = 'data/Test_data' # Używamy danych NVIDIA
    seq_len = 12 # Ujednolicona długość okna dla DataLoadera i Modelu
    
    # 2. Ładowanie i przygotowanie danych
    # try:
    #     loader = TimeSeriesDataset(data_path)
    #     # Upewniamy się, że max_window_size to dokładnie seq_len
    #     train_x, train_y, test_x, test_y = loader.prepare_data(max_window_size=seq_len)
    # except FileNotFoundError:
    #     print(f"Błąd: Plik {data_path} nie został znaleziony!")
    #     return -1


    # 2. Ładowanie i przygotowanie danych (Tymczasowe rozwiązanie w main)
    print("Wczytywanie i skalowanie danych bezpośrednio w main.py...")
    try:
        df = pd.read_csv(data_path)

        # Jeśli 'Date' jest kolumną, ustawiamy ją jako indeks (żeby nie weszła do skalowania)
        if 'Date' in df.columns:
            df = df.set_index('Date')

        df = df.replace([np.inf, -np.inf], np.nan)
        # Usuwamy ewentualne wartości NaN (np. z powodu obliczania wskaźników)
        df = df.dropna()

        # Zakładamy, że cechy są w odpowiedniej kolejności (Log_Returns na indeksie 0)
        data = df.values

        # Skalowanie danych do przedziału [0, 1]
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(data)

        # Tworzenie 3D okien (Windowing)
        X, y = [], []
        for i in range(len(scaled_data) - seq_len):
            X.append(scaled_data[i:i + seq_len])
            # Predykcja na następny dzień: indeks 0 to 'Log_Returns'
            y.append(scaled_data[i + seq_len, 0])

        X = np.array(X)
        y = np.array(y).reshape(-1, 1)

        # Podział na zbiór treningowy i testowy (80% / 20%)
        split = int(len(X) * 0.8)

        train_x = torch.tensor(X[:split], dtype=torch.float32)
        train_y = torch.tensor(y[:split], dtype=torch.float32)
        test_x = torch.tensor(X[split:], dtype=torch.float32)
        test_y = torch.tensor(y[split:], dtype=torch.float32)

        print(f"Dane przygotowane pomyślnie! Kształt train_x: {train_x.shape}")

    except FileNotFoundError:
        print(f"Błąd: Plik {data_path} nie został znaleziony!")
        return
    except Exception as e:
        print(f"Wystąpił błąd podczas przetwarzania danych: {e}")
        return

    logger = ResultsLogger()

    # 3. Inicjalizacja Algorytmu Genetycznego i Ewaluatora
    # max_features=10 (Log_Returns, Volume, Volume_Change, RSI, Volatility, Momentum, Log_Intraday_Return, Daily_Range, SMA_10, SMA_50)
    ga = GeneticAlgorithm(population_size=12, max_features=10)
    evaluator = FitnessEvaluator(train_x, train_y, test_x, test_y, seq_len=seq_len)

    num_generations = 10

    # 4. Główna pętla ewolucji
    for gen in range(num_generations):

        
        for i, ind in enumerate(ga.population):
            # Ewaluator zwraca TYLKO błąd RMSE
            rmse = evaluator.evaluate(ind)

            # Wypisujemy na bieżąco, zamazując poprzednią linię (\r)
            print(f"Gen {gen} | Ind {i+1:2d}/{len(ga.population)} | RMSE: {rmse:.4f} | Fitness: {ind.fitness:.4f} | Model {ind.genome['model_type']}", end='\n')
            
            # Zapisujemy do logów
            logger.log_individual(gen, i, ind, rmse)

        print('===========================================')

        # 5. Szukanie najlepszego w obecnym pokoleniu
        best_ind = max(ga.population, key=lambda x: x.fitness)

        print(f"\n--- Pokolenie {gen} zakończone ---")
        print(f"Najlepszy Fitness: {best_ind.fitness:.6f} (RMSE: {1.0/best_ind.fitness:.6f})")
        print(f"Maska (cechy): {best_ind.genome['feature_mask']} | Opcja SMA: {best_ind.genome['sma_choice']}")
        print(f"Model: {best_ind.genome['model_type'].upper()}, Architektura: {best_ind.genome['layers']}, LR: {best_ind.genome['lr']:.4f}")
        print("-" * 50)

        # Ewolucja (krzyżowanie i mutacja) - pomijamy w ostatnim pokoleniu
        if gen < num_generations - 1:
            ga.evolve()

    print("\nOptymalizacja zakończona!")
    final_best = max(ga.population, key=lambda x: x.fitness)
    print(f"Ostateczna najlepsza architektura: {final_best.genome['model_type'].upper()} {final_best.genome['layers']}")

    # 6. Analiza i generowanie raportu
    try:
        analyzer = EvolutionAnalyzer('results/evolution_history.csv')
        analyzer.save_report('results/final_evolution_report.pdf')
        print("Wszystko gotowe! Sprawdź plik results/final_evolution_report.pdf")
    except Exception as e:
        print(f"Wystąpił problem przy generowaniu raportu PDF: {e}")

if __name__ == "__main__":
    main()