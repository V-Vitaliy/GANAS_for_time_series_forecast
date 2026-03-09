from src.data_loader import TimeSeriesDataset
from src.genetic import GeneticAlgorithm
from src.fitness import FitnessEvaluator
from src.evolution_analyzer import EvolutionAnalyzer
from src.utils import ResultsLogger

def main():
    try:
        loader = TimeSeriesDataset('data/AirPassengers.csv')
        train_x, train_y, test_x, test_y = loader.prepare_data(max_window_size=12)
    except FileNotFoundError:
        print("Ошибка: Файл AirPassengers.csv не найден в папке data/")
        return

    logger = ResultsLogger()

    max_features = 12
    ga = GeneticAlgorithm(population_size=12, max_features=max_features)
    evaluator = FitnessEvaluator(train_x, train_y, test_x, test_y)

    num_generations = 10

    for gen in range(num_generations):

        for i, ind in enumerate(ga.population):

            ind.fitness,rmse = evaluator.evaluate(ind)
            print(f"Gen {gen} | Ind {i+1}/{len(ga.population)} | Fitness: {ind.fitness:.4f}", end='\r')
            logger.log_individual(gen,i,ind,rmse)


        # Поиск лучшего
        best_ind = max(ga.population, key=lambda x: x.fitness)

        print(f"\n--- Поколение {gen} завершено ---")
        print(f"Лучший Fitness: {best_ind.fitness:.6f}")
        print(f"Лучшие лаги (маска): {best_ind.genome['feature_mask']}")
        print(f"Архитектура: {best_ind.genome['layers']}, LR: {best_ind.genome['lr']:.4f}")
        print("-" * 30)

        # Эволюция
        if gen < num_generations - 1:
            ga.evolve()

    print("\nОптимизация завершена!")
    final_best = max(ga.population, key=lambda x: x.fitness)
    print(f"Итоговая лучшая архитектура: {final_best.genome['layers']}")

    analyzer = EvolutionAnalyzer('results/evolution_history.csv')
    analyzer.save_report('results/final_evolution_report.pdf')

    print("Все готово! Проверь файл results/final_evolution_report.pdf")

if __name__ == "__main__":
    main()