from torch.nn.functional import max_pool1d_with_indices

from src.data_loader import TimeSeriesDataset
from src.genetic import GeneticAlgorithm
from src.fitness import FitnessEvaluator
import torch

def main():
    # 1. Подготовка данных
    # Задание: Укажи путь к AirPassengers.csv, выбери max_window_size (например, 12)
    data = TimeSeriesDataset('data/AirPassengers.csv')
    train_x, train_y, test_x, test_y = data.prepare_data(max_window_size=12)


    # 2. Настройка GA
    # Задание: Инициализируй GA с размером популяции (например, 10 или 20)
    ga = GeneticAlgorithm(10, 12)


    # 3. Настройка оценщика
    evaluator = FitnessEvaluator(train_x, train_y, test_x, test_y)

    num_generations = 10 # Для начала возьми немного

    for gen in range(num_generations):
        print(f"--- Поколение {gen} ---")

        # Задание:
        # 1. Пройдись циклом по ga.population.
        # 2. Для каждого individual вызови evaluator.evaluate(individual).
        # 3. Присвой результат в individual.fitness.

        for individual in ga.population:
            fitness = evaluator.evaluate(individual)
            individual.fitness = fitness
            print(f"Fitness: {individual.fitness:.4f}")

        # 4. Логирование результатов
        # Задание: Найди лучшую особь (с макс. fitness) и выведи её RMSE и геном.
        best_ind = max(ga.population, key=lambda x: x.fitness)
        print(f"Лучший Fitness: {best_ind.fitness:.4f}")
        print(f"Лучший геном: {best_ind.genome}")

        # 5. Эволюция
        # Создаем следующее поколение (кроме последнего шага)
        if gen < num_generations - 1:
            ga.evolve()

if __name__ == "__main__":
    main()