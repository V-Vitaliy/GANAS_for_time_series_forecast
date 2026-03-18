import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import torch

class TimeSeriesDataset:
    def __init__(self, path): # ИСПРАВЛЕНО: Двойные подчеркивания!
        """
        Inicjalizacja ładowarki danych.
        Wymaga pliku CSV z kolumnami OHLCV.
        """
        self.path = path
        self.df = pd.read_csv(path)
        self.df['Date'] = pd.to_datetime(self.df['Date'])
        self.df = self.df.sort_values('Date')

        # Inicjalizacja skalera dla wszystkich cech, poza docelową stopą zwrotu
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def _calculate_indicators(self):
        """
        Obliczanie 14 niezbędnych wskaźników technicznych.
        """
        df = self.df.copy()

        # 1-4. OHLC (są już obecne)

        # 5. Log_Returns (Zmienna docelowa, wyłączona ze skalowania)
        df['Log_Returns'] = np.log(df['Close'] / df['Close'].shift(1))

        # 6. Volume (jest już obecny)

        # 7. Volume_Change
        df['Volume_Change'] = df['Volume'].pct_change()

        # 8. RSI (14 dni)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # 9. Volatility (20 dni)
        df['Volatility'] = df['Log_Returns'].rolling(window=20).std()

        # 10. Momentum (10 dni) - ИСПРАВЛЕНО: Синхронизировано с live_test.py
        df['Momentum'] = df['Close'] / df['Close'].shift(10) - 1

        # 11. Log_Intraday_Return (ZGODNE)
        df['Log_Intraday_Return'] = np.log(df['Close'] / df['Open'])

        # 12. Daily_Range - ИСПРАВЛЕНО: Синхронизировано с live_test.py
        df['Daily_Range'] = (df['High'] - df['Low']) / df['Close']

        # 13. SMA_10
        df['SMA_10'] = df['Close'].rolling(window=10).mean()

        # 14. SMA_50
        df['SMA_50'] = df['Close'].rolling(window=50).mean()

        # Ścisła kolejność kolumn zgodnie ze specyfikacją
        columns_order = [
            'Open', 'High', 'Low', 'Close', 'Log_Returns', 'Volume',
            'Volume_Change', 'RSI', 'Volatility', 'Momentum',
            'Log_Intraday_Return', 'Daily_Range', 'SMA_10', 'SMA_50'
        ]

        # Usuwanie NaN (SMA_50 tworzy 50 pustych wierszy na początku)
        df = df.dropna()

        # Zapisujemy daty przed wyrzuceniem ich z DataFrame'a
        self.dates = df['Date'].values
        return df[columns_order]

    def prepare_data(self):
        """
        Przygotowanie macierzy 2D (N, 14).
        Log_Returns pozostaje w formie surowej, pozostałe cechy są skalowane.
        """
        features_df = self._calculate_indicators()

        # Kopiujemy surowe wartości do tablicy Numpy
        data_2d = features_df.values.copy()

        # Znajdujemy indeks kolumny Log_Returns
        log_returns_idx = features_df.columns.get_loc('Log_Returns')

        # Tworzymy listę indeksów dla wszystkich INNYCH kolumn
        cols_to_scale = [i for i in range(features_df.shape[1]) if i != log_returns_idx]

        # Skalujemy wszystko poza Log_Returns w miejscu (in-place)
        data_2d[:, cols_to_scale] = self.scaler.fit_transform(data_2d[:, cols_to_scale])

        return torch.FloatTensor(data_2d), self.dates

if __name__ == "__main__":
    # Uruchomienie testowe (odkomentuj, żeby sprawdzić)
    # loader = TimeSeriesDataset('data/NVDA.csv')
    # data, dates = loader.prepare_data()
    # print(f"Kształt: {data.shape}")
    # print(f"Próbka Log_Returns (surowa): {data[0, 4]}") # Indeks 4 to Log_Returns
    pass