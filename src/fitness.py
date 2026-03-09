import torch
import torch.nn as nn
import torch.optim as optim
from src.model import DynamicMLP
import numpy as np

class FitnessEvaluator:
    def __init__(self, train_x, train_y, test_x, test_y):
        self.train_x = train_x
        self.train_y = train_y
        self.test_x = test_x
        self.test_y = test_y

    def evaluate(self, individual):
        """
        Glowna metoda oceny.
        """
        genome = individual.genome

        mask = [bool(b) for b in genome['feature_mask']]
        if sum(mask) == 0:
            return 0.00001

        x_train = self.train_x[:,:, mask]
        x_test = self.test_x[:,:, mask]


        input_size = sum(mask)
        model = DynamicMLP(input_size=input_size, hidden_layers=genome['layers'])


        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=genome['lr'])

        model.train()
        for epoch in range(genome['epochs']):
            optimizer.zero_grad()
            outputs = model(x_train)
            loss = criterion(outputs, self.train_y)
            if loss.isnan():
                raise ValueError("Loss is NaN")
            loss.backward()
            optimizer.step()



        model.eval()
        with torch.no_grad():
            preds = model(x_test)
            mse = criterion(preds, self.test_y)
            rmse = torch.sqrt(mse).item()

        complexity_penalty = 0.01 * (sum(mask) + sum(genome['layers']))
        fitness = 1.0 / (rmse + complexity_penalty + 1e-6)

        return fitness, rmse