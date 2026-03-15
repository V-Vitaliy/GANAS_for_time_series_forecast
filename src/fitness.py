import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from .model import HybridModel

class FitnessEvaluator:
    def __init__(self, train_x, train_y, test_x, test_y, seq_len):
        """
        Klasa odpowiedzialna za ocenę (fitness) pojedynczego osobnika.
        Otrzymuje pełne dane 3D: (Batch, Seq_Len, Max_Features).
        """
        self.train_x = torch.tensor(train_x, dtype=torch.float32)
        self.train_y = torch.tensor(train_y, dtype=torch.float32)
        self.test_x = torch.tensor(test_x, dtype=torch.float32)
        self.test_y = torch.tensor(test_y, dtype=torch.float32)
        self.seq_len = seq_len

        # Mapowanie indeksów kolumn
        # Zakładamy kolejność: 0:Log_Returns, 1:Volume, 2:Volume_Change, 3:RSI,
        # 4:Volatility, 5:Momentum, 6:Log_Intraday_Return, 7:Daily_Range, 8:SMA_10, 9:SMA_50
        self.feature_mapping = {
            'Log_Returns': 0, 'Volume': 1, 'Volume_Change': 2, 'RSI': 3,
            'Volatility': 4, 'Momentum': 5, 'Log_Intraday_Return': 6, 'Daily_Range': 7
        }
        self.sma_10_idx = 8
        self.sma_50_idx = 9

    def _get_active_features(self, genome):
        """
        Prywatna metoda tłumacząca genom na listę indeksów kolumn,
        które zostaną użyte do uczenia modelu.
        """
        active_indices = []
        mask = genome['feature_mask']

        # Dodajemy wszystkie cechy wybrane w genomie do active_indices
        for i, active in enumerate(mask):
            if active:
                active_indices.append(i)

        # Obsługa SMA
        if genome['sma_choice'] == 1:
            active_indices.append(self.sma_10_idx)
        elif genome['sma_choice'] == 2:
            active_indices.append(self.sma_50_idx)

        # Zabezpieczenie przed pustą maską
        if not active_indices:
            active_indices.append(0)

        return active_indices

    def evaluate(self, individual):
        """
        Główna metoda oceniająca. Zwraca wartość RMSE.
        """
        genome = individual.genome

        # 1. Filtrowanie cech na podstawie genomu
        active_indices = self._get_active_features(genome)
        input_size = len(active_indices)
        filtered_train_x = self.train_x[:, :, active_indices]
        filtered_test_x = self.test_x[:, :, active_indices]

        # 2. Inicjalizacja wybranego modelu
        model = HybridModel(
            input_size=input_size,
            hidden_layers=genome['layers'],
            seq_len=self.seq_len,
            model_type=genome['model_type']
        )

        # Zabezpieczenie LNN: Jeśli wybrano 'lnn', a model nie ma atrybutu 'rnn'
        if genome['model_type'] == 'lnn' and not hasattr(model, 'rnn'):
            return 999.0

        # 3. Parametry uczenia
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=genome['lr'])
        epochs = genome['epochs']
        batch_size = genome['batch_size']

        # 4. Pętla uczenia (Training Loop)
        model.train()
        dataset_size = filtered_train_x.size(0)

        for epoch in range(epochs):
            # Tasowanie (shuffling) okien czasowych, aby zapobiec przeuczeniu.
            # Ważne: tasujemy kolejność niezależnych okien, a nie dni wewnątrz pojedynczego okna.
            permutation = torch.randperm(dataset_size)

            for i in range(0, dataset_size, batch_size):
                batch_indices = permutation[i:i + batch_size]
                batch_x = filtered_train_x[batch_indices]
                batch_y = self.train_y[batch_indices]

                # Wyzerowanie gradientów przed nową iteracją
                optimizer.zero_grad()

                # Forward pass (przepuszczenie danych przez model)
                outputs = model(batch_x)

                # Obliczenie błędu. Używamy squeeze(), aby upewnić się,
                # że tensory mają ten sam wymiar np. (Batch) zamiast (Batch, 1)
                loss = criterion(outputs.squeeze(), batch_y.squeeze())

                # Backward pass (obliczenie gradientów)
                loss.backward()

                # Gradient clipping: zabezpieczenie przed wybuchającymi gradientami
                # (exploding gradients), bardzo częsty problem w sieciach RNN i LSTM.
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                # Aktualizacja wag
                optimizer.step()

        # 5. Ewaluacja na zbiorze testowym (Validation Loop)
        model.eval()
        with torch.no_grad():
            test_outputs = model(filtered_test_x)

            loss_test = criterion(test_outputs.squeeze(), self.test_y.squeeze())

            rmse = torch.sqrt(loss_test).item()

        # Obliczamy Fitness (im mniejszy błąd, tym wyższy fitness)
        # Dodajemy 1e-6, aby uniknąć dzielenia przez zero w przypadku idealnej predykcji
        individual.fitness = 1.0 / (rmse + 1e-6)

        return rmse