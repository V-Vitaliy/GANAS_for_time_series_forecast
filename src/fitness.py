import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import concurrent.futures # Dodano do wielowątkowości/wieloprocesowości

# Importujemy nasz hybrydowy model
from src.model import HybridModel

class FitnessEvaluator:
    def __init__(self, data_2d):
        """
        Wersja 2.0 GPU: Ewaluator otrzymuje CAŁY zbiór danych w postaci płaskiej tablicy 2D.
        Automatycznie wykrywa i włącza akcelerację GPU (CUDA).
        """
        # 1. WYKRYWANIE GPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Ewaluator używa urządzenia: {self.device.type.upper()}")

        # 2. PRZESŁANIE DANYCH NA GPU: Ładujemy CAŁY dataset do pamięci VRAM (jest mały, więc wejdzie bez problemu)
        # Dzięki temu unikamy powolnego kopiowania danych z RAM do VRAM na każdej epoce!
        self.data = torch.tensor(data_2d, dtype=torch.float32).to(self.device)

        # Mapowanie indeksów kolumn
        self.log_returns_idx = 4
        self.sma_10_idx = 12
        self.sma_50_idx = 13

    def _get_active_features(self, genome):
        """
        Tłumaczy genom na listę indeksów kolumn (uwzględniając OHLC).
        """
        active_indices = []
        mask = genome['feature_mask']

        for i, active in enumerate(mask):
            if active:
                active_indices.append(i)

        if genome['sma_choice'] == 1:
            active_indices.append(self.sma_10_idx)
        elif genome['sma_choice'] == 2:
            active_indices.append(self.sma_50_idx)

        if not active_indices:
            active_indices.append(self.log_returns_idx)

        return sorted(active_indices)

    def count_parameters(self, model):
        """
        Zlicza wszystkie trenowalne parametry modelu.
        """
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    def evaluate(self, individual):
        """
        Dynamiczna ewaluacja osobnika.
        Tnie dane "w locie" i zwraca Sharpe Ratio jako Fitness.
        """
        genome = individual.genome
        seq_len = genome['seq_len']
        horizon = genome['horizon']

        active_indices = self._get_active_features(genome)
        input_size = len(active_indices)

        X, y = [], []
        # Dane są już na GPU, więc X i y też będą listami tensorów z GPU
        for i in range(len(self.data) - seq_len - horizon + 1):
            X.append(self.data[i:i+seq_len, active_indices])
            y.append(self.data[i+seq_len+horizon-1, self.log_returns_idx])

        # Łączymy listy w tensory robocze
        X_tensor = torch.stack(X)
        y_tensor = torch.stack(y)

        num_folds = 4
        fold_size = len(X_tensor) // num_folds
        all_sharpes, all_rmses = [], []

        from .model import NCPS_AVAILABLE

        # 3. WYSŁANIE MODELU NA GPU: Inicjalizujemy model i od razu przenosimy na kartę
        model_dummy = HybridModel(input_size=input_size,
                                  hidden_layers=genome['layers'],
                                  seq_len=seq_len,
                                  model_type=genome['model_type']).to(self.device)

        if not hasattr(individual, 'metrics'):
            individual.metrics = {}
        individual.metrics['model_size'] = self.count_parameters(model_dummy)

        if genome['model_type'] == 'lnn' and not NCPS_AVAILABLE:
            return -999.0, 999.0

        for k in range(1, num_folds):
            train_x = X_tensor[0 : k * fold_size]
            train_y = y_tensor[0 : k * fold_size]

            if k == num_folds - 1:
                test_x = X_tensor[k * fold_size :]
                test_y = y_tensor[k * fold_size :]
            else:
                test_x = X_tensor[k * fold_size : (k + 1) * fold_size]
                test_y = y_tensor[k * fold_size : (k + 1) * fold_size]

            # Inicjalizacja prawdziwego modelu do treningu i wysłanie na GPU
            model = HybridModel(input_size=input_size,
                                hidden_layers=genome['layers'],
                                seq_len=seq_len,
                                model_type=genome['model_type']).to(self.device)

            epochs = genome['epochs']
            lr = genome['lr']
            batch_size = genome['batch_size']
            optimizer = optim.Adam(model.parameters(), lr=lr)
            criterion = nn.MSELoss()

            model.train()
            for epoch in range(epochs):
                # Permutacja indeksów (tasowanie) też musi dziać się na GPU
                perm = torch.randperm(len(train_x), device=self.device)

                for batch_idx in range(0, len(train_x), batch_size):
                    batch_x = train_x[perm[batch_idx:batch_idx+batch_size]]
                    batch_y = train_y[perm[batch_idx:batch_idx+batch_size]]

                    optimizer.zero_grad()
                    output = model(batch_x)

                    loss = criterion(output.squeeze(), batch_y.squeeze())
                    loss.backward()

                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()

            model.eval()
            with torch.no_grad():
                predictions = model(test_x)
                signals = torch.where(predictions > 0, 1.0, -1.0)

                strategy_returns = signals.squeeze() * test_y.squeeze()
                strategy_returns = strategy_returns - 0.001

                std_returns = strategy_returns.std() + 1e-9
                sharpe_ratio = ((strategy_returns.mean() / std_returns) * math.sqrt(252)).item()

                mse = criterion(predictions.squeeze(), test_y.squeeze())
                rmse = torch.sqrt(mse).item()

                all_sharpes.append(sharpe_ratio)
                all_rmses.append(rmse)

        final_sharpe = float(np.mean(all_sharpes))
        final_rmse = float(np.mean(all_rmses))

        individual.fitness = final_sharpe
        return final_sharpe, final_rmse

    def evaluate_population(self, population, max_workers=4):
        """
        Zrównoleglona ewaluacja całej populacji.
        Wykorzystuje ThreadPool dla GPU i ProcessPool dla CPU.
        """
        worker_type = "wątków" if self.device.type == 'cuda' else "procesów"
        print(f"Rozpoczynamy równoległą ewaluację ({max_workers} {worker_type} jednoczesnych)...")

        # Dynamiczny wybór Executora
        if self.device.type == 'cuda':
            executor_class = concurrent.futures.ThreadPoolExecutor
        else:
            executor_class = concurrent.futures.ProcessPoolExecutor

        future_to_ind = {}
        with executor_class(max_workers=max_workers) as executor:
            # Rozdzielamy zadania ewaluacji
            for ind in population:
                future = executor.submit(self.evaluate, ind)
                future_to_ind[future] = ind

            # Zbieramy wyniki asynchronicznie w miarę ich kończenia
            completed = 0
            for future in concurrent.futures.as_completed(future_to_ind):
                ind = future_to_ind[future]
                completed += 1
                try:
                    sharpe, rmse = future.result()
                    # Przypisanie wyników do obiektu osobnika
                    ind.fitness = sharpe
                    ind.metrics['rmse'] = rmse
                    print(f"[{completed:2d}/{len(population)}] Oceniono: Sharpe {sharpe:6.3f} | RMSE {rmse:.4f} | {ind.genome['model_type'].upper()}")
                except Exception as exc:
                    print(f"[{completed:2d}/{len(population)}] Błąd podczas uczenia modelu: {exc}")
                    ind.fitness = -999.0
                    ind.metrics['rmse'] = 999.0