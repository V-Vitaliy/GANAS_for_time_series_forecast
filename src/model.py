import torch
import torch.nn as nn

class DynamicMLP(nn.Module):
    def __init__(self, input_size, hidden_layers, output_size=1):

        super(DynamicMLP, self).__init__()
        self.layers = nn.ModuleList()


        current_dim = input_size
        all_layers = hidden_layers.copy()
        all_layers.append(output_size)

        for i in all_layers:
            self.layers.append(nn.Linear(current_dim, i))
            current_dim = i

        self.activation = nn.ReLU()

    def forward(self, x):   
        for i in range(len(self.layers) - 1):
            x = self.layers[i](x)
            x = self.activation(x)
        x = self.layers[-1](x)
        return x

# Проверка в PyCharm:
if __name__ == "__main__":
    # # Тестовый прогон:
    # model = DynamicMLP(input_size=5, hidden_layers=[32, 16])
    # test_input = torch.randn(10, 5) # 10 примеров, 5 фичей
    # output = model(test_input)
    # print(output.shape) # Ожидаем [10, 1]
    # print(output)
    pass