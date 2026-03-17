import csv
import os

class ResultsLogger:
    def __init__(self, file_path='results/evolution_history.csv'):
        self.file_path = file_path

        # Zaktualizowane nagłówki uwzględniające architekturę (Faza 2.0)
        self.header = [
            'generation', 'ind_id', 'fitness_sharpe', 'rmse',
            'model_type', 'model_size', 'seq_len', 'horizon',
            'feature_mask', 'sma_choice', 'layers', 'lr', 'epochs'
        ]

        # Tworzenie folderu na wyniki, jeśli nie istnieje
        if not os.path.exists('results'):
            os.makedirs('results')

        # Inicjalizacja pliku CSV z nagłówkami, jeśli plik jeszcze nie istnieje
        if not os.path.exists(self.file_path):
            with open(self.file_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.header)

    def log_individual(self, gen, ind_id, individual, rmse, target_file=None):
        """
        Zapisuje pełne metadane pojedynczego osobnika do pliku CSV.
        Umożliwia późniejszą wielowymiarową analizę (Mega-Logging).
        """
        # Jeśli nie podano ścieżki docelowej, używamy głównego pliku historii
        path = target_file if target_file else self.file_path

        # Konwersja list na ciągi znaków (stringi) z odpowiednimi separatorami
        layers_str = "-".join(map(str, individual.genome['layers']))
        mask_str = "".join(map(str, individual.genome['feature_mask']))

        # Pobieranie wielkości modelu (liczby parametrów) zeskrapowanej przez FitnessEvaluator
        # Używamy .get() na wypadek, gdyby metryka z jakiegoś powodu nie została zapisana
        model_size = individual.metrics.get('model_size', 0)

        # Formowanie pełnego wiersza danych zgodnie z układem self.header
        row = [
            gen,
            ind_id,
            f"{individual.fitness:.6f}",  # Teraz to jest Sharpe Ratio
            f"{rmse:.6f}",                # Błąd RMSE z fazy testowej
            individual.genome['model_type'],
            model_size,
            individual.genome['seq_len'],
            individual.genome['horizon'],
            mask_str,
            individual.genome['sma_choice'],
            layers_str,
            f"{individual.genome['lr']:.5f}",
            individual.genome['epochs']
        ]

        # Dopisywanie wiersza do pliku (tryb 'append')
        with open(path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def log_generation_summary(self, gen, best_individual, rmse):
        """
        Zapisuje tylko najlepszego osobnika z każdego pokolenia do osobnego pliku.
        Przydatne do szybkiego przeglądania postępów ewolucji.
        """
        summary_path = 'results/best_individuals_only.csv'

        # Jeśli plik podsumowania nie istnieje, stwórz go i dodaj nagłówki
        if not os.path.exists(summary_path):
            with open(summary_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.header)

        # Wykorzystanie bazowej metody log_individual ze wskazanym plikiem docelowym
        self.log_individual(gen, "BEST", best_individual, rmse, target_file=summary_path)