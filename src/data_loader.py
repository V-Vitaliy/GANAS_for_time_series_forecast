import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

class TimeSeriesDataset:
    def __init__(self, file_path, target_column='Month', value_column='#Passengers'):
        self.file_path = file_path
        self.value_column = value_column
        self.scaler = MinMaxScaler(feature_range=(0, 1))

    def load_and_preprocess(self):

        df = pd.read_csv(self.file_path)
        values = df[[self.value_column]].to_numpy()
        data = self.scaler.fit_transform(values)

        return data

    def create_windows(self, data, max_window_size):
        """
        Lag window
        """
        X = np.lib.stride_tricks.sliding_window_view(
        data,
        window_shape=max_window_size,
        axis=0
        )


        X = X[:-1]

        y = data[max_window_size:]

        return X,y


    def prepare_data(self, max_window_size, train_split=0.8):


        data = self.load_and_preprocess()
        X, y = self.create_windows(data,max_window_size)

        split_idx = int(len(X) * train_split)

        train_x = torch.from_numpy(X[:split_idx].copy()).float()
        test_x = torch.from_numpy(X[split_idx:].copy()).float()

        train_y = torch.from_numpy(y[:split_idx].copy()).float()
        test_y = torch.from_numpy(y[split_idx:].copy()).float()
        return train_x,train_y,test_x,test_y

if __name__ == "__main__":
    loader = TimeSeriesDataset('../data/AirPassengers.csv')
    train_x, train_y, test_x, test_y = loader.prepare_data(max_window_size=12)
    print(train_x.shape)
    pass