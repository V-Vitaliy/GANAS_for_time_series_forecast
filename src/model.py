import torch
import torch.nn as nn

try:
    from ncps.torch import CfC
    NCPS_AVAILABLE = True
except ImportError:
    NCPS_AVAILABLE = False
    print("Nie znaleziono biblioteki ncps. Architektura LNN (CfC) jest niedostępna.")

class HybridModel(nn.Module):
    def __init__(self, input_size, hidden_layers, seq_len, model_type='mlp'):
        """
        Uniwersalny model hybrydowy dla szeregów czasowych.
        Obsługuje architektury: MLP, LSTM, RNN oraz LNN (Liquid Neural Networks).
        """
        super(HybridModel, self).__init__()
        self.model_type = model_type.lower()
        self.seq_len = seq_len
        self.input_size = input_size

        # Zabezpieczenie przed przekazaniem pustej listy warstw ukrytych
        if not hidden_layers:
            hidden_layers = [32]

        # Model przewiduje jedną wartość (Log_Returns na następny dzień)
        output_size = 1

        if self.model_type == 'mlp':
            # Tworzenie architektury Multi-Layer Perceptron (MLP)
            self.network = nn.Sequential()

            # MLP nie rozumie wymiaru czasu, więc wejście 3D (Batch, Seq, Features)
            # musi zostać spłaszczone do wektora 2D
            flat_input_size = input_size * seq_len
            current_dim = flat_input_size

            layers = []
            for h in hidden_layers:
                layers.append(nn.Linear(current_dim, h))
                layers.append(nn.ReLU()) # Funkcja aktywacji
                # Dropout (20%) jako technika regularyzacji zapobiegająca przeuczeniu (overfitting)
                layers.append(nn.Dropout(0.2))
                current_dim = h

            # Ostatnia warstwa liniowa zwracająca wynik
            layers.append(nn.Linear(current_dim, output_size))
            self.network = nn.Sequential(*layers)

        elif self.model_type == 'lstm':
            # Tworzenie architektury Long Short-Term Memory (LSTM)
            # batch_first=True gwarantuje, że wymiar Batch jest pierwszy: (Batch, Seq, Features)
            self.rnn = nn.LSTM(input_size, hidden_layers[0], num_layers=len(hidden_layers), batch_first=True)
            self.fc = nn.Linear(hidden_layers[0], output_size)

        elif self.model_type == 'rnn':
            # Tworzenie standardowej sieci rekurencyjnej (Vanilla RNN)
            self.rnn = nn.RNN(input_size, hidden_layers[0], num_layers=len(hidden_layers), batch_first=True)
            self.fc = nn.Linear(hidden_layers[0], output_size)

        elif self.model_type == 'lnn':
            # Tworzenie Liquid Neural Network (LNN) bazującej na równaniach różniczkowych
            if not NCPS_AVAILABLE:
                raise RuntimeError("Próba utworzenia sieci LNN, ale biblioteka ncps nie jest zainstalowana.")

            self.rnn = CfC(input_size, hidden_layers[0], batch_first=True)
            self.fc = nn.Linear(hidden_layers[0], output_size)

        else:
            raise ValueError(f"Nieznany typ modelu: {self.model_type}")

    def forward(self, x):
        """
        Przejście w przód (Forward pass).
        Oczekuje na wejściu tensora o wymiarach 3D: (Batch_Size, Sequence_Length, Features).
        """

        if self.model_type == 'mlp':
            # Transformacja tensora 3D na 2D: (Batch, Seq * Features)
            # .size(0) zachowuje oryginalny rozmiar batcha (Batch_Size)
            x_flat = x.reshape(x.size(0), -1)
            return self.network(x_flat)

        elif self.model_type in ['lstm', 'rnn', 'lnn']:
            # Sieci rekurencyjne zwracają całą sekwencję wyjść dla każdego kroku czasowego
            # rnn_out ma kształt: (Batch, Seq_Len, Hidden_Dim)
            rnn_out, _ = self.rnn(x)

            # Interesuje nas tylko predykcja z ostatniego kroku czasowego (najbardziej aktualna informacja)
            last_out = rnn_out[:, -1, :]

            # Przekazanie ostatniego stanu ukrytego przez warstwę w pełni połączoną (FC)
            return self.fc(last_out)