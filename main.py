import os
import pandas as pd
import torch
import warnings

# Ignorowanie drobnych ostrzeżeń PyTorch
warnings.filterwarnings("ignore")

# Włączamy nasz gotowy data loader!
from src.data_loader import TimeSeriesDataset
from src.genetic import GeneticAlgorithm
from src.fitness import FitnessEvaluator
from src.utils import ResultsLogger

def main():
    print("Inicjalizacja środowiska badawczego (Faza 2.0)...")

    # Ścieżka do surowego pliku z danymi (musi zawierać Date, Open, High, Low, Close, Volume)
    data_path = 'data/NVDA_stock_data.csv'

    try:
        # 1. Ładowanie i przygotowanie danych przez nasz nowy Data Loader
        loader = TimeSeriesDataset(data_path)
        data_2d_tensor, dates = loader.prepare_data()

        # Konwersja na numpy array dla ewaluatora (FitnessEvaluator i tak przerobi to na tensory w locie)
        data_2d = data_2d_tensor.numpy()

        # W loaderze zdefiniowaliśmy stałą kolejność 14 kolumn.
        # Cechy dla maski genetycznej to wszystkie z wyjątkiem dwóch SMA = 12 cech.
        max_features = 12

        print(f"Dane wczytane pomyślnie z {data_path}! Kształt tablicy 2D: {data_2d.shape}")

        # Dokładne indeksy z kolumn loadera (zgodnie z `columns_order`)
        log_returns_idx = 4
        sma_10_idx = 12
        sma_50_idx = 13

    except FileNotFoundError:
        print(f"Błąd: Nie znaleziono pliku {data_path}.")
        return
    except Exception as e:
        print(f"Błąd ładowania danych: {e}")
        return

    # 2. Inicjalizacja komponentów
    population_size = 16
    num_generations = 30

    logger = ResultsLogger()
    ga = GeneticAlgorithm(population_size=population_size, max_features=max_features)

    evaluator = FitnessEvaluator(data_2d)
    # Przekazujemy ewaluatorowi, gdzie dokładnie leżą kluczowe kolumny
    evaluator.log_returns_idx = log_returns_idx
    evaluator.sma_10_idx = sma_10_idx
    evaluator.sma_50_idx = sma_50_idx

    # 3. Główna pętla ewolucji
    for gen in range(num_generations):
        print(f"\n--- Rozpoczęcie Pokolenia {gen} ---")

        for i, ind in enumerate(ga.population):
            sharpe, rmse = evaluator.evaluate(ind)

            ind.fitness = sharpe
            ind.metrics['rmse'] = rmse

            print(f"Gen {gen} | Ind {i+1:2d}/{population_size} | Sharpe: {sharpe:6.3f} | RMSE: {rmse:.4f} | {ind.genome['model_type'].upper()}", end='\r')

            logger.log_individual(gen, i, ind, rmse)

        print()

        best_ind = max(ga.population, key=lambda x: x.fitness)
        logger.log_generation_summary(gen, best_ind, best_ind.metrics['rmse'])

        print(f"\n--- Podsumowanie Pokolenia {gen} ---")
        print(f"Najlepszy Sharpe Ratio: {best_ind.fitness:.4f} (RMSE: {best_ind.metrics['rmse']:.4f})")
        print(f"Maska cech: {best_ind.genome['feature_mask']} | Opcja SMA: {best_ind.genome['sma_choice']}")
        print(f"Architektura: {best_ind.genome['model_type'].upper()} {best_ind.genome['layers']}")
        print(f"Okno pamięci (seq_len): {best_ind.genome['seq_len']} dni | Horyzont predykcji: +{best_ind.genome['horizon']} dni")
        print("-" * 60)

        if gen < num_generations - 1:
            ga.evolve(gen)

    print("\nOptymalizacja Fazy 2.0 zakończona!")
    print("Uruchom: python -m src.evolution_analyzer aby wygenerować raport PDF.")

if __name__ == "__main__":
    main()