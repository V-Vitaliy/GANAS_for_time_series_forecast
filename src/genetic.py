import random
import numpy as np

class Individual:
    def __init__(self, max_features=8, max_layers=4):
        num_layers = random.randint(2, max_layers)
        self.genome = {
            'feature_mask': [random.randint(0, 1) for _ in range(max_features)],
            'sma_choice': random.randint(0, 2), # 0 - nie używać, 1 - SMA_10, 2 - SMA_50
            'model_type' : random.choice(['mlp', 'lstm', 'rnn', 'lnn']),
            'layers': [random.choice([8, 16, 32, 64, 128]) for _ in range(num_layers)],
            'lr': np.random.uniform(0.0001, 0.003),
            'epochs': np.random.randint(30, 100),
            'batch_size': 32
        }
        self.fitness = 0.0

class GeneticAlgorithm:
    def __init__(self, population_size, max_features=10):
        self.population_size = population_size
        self.max_features = max_features
        self.population = []

        for _ in range(population_size):
            self.population.append(Individual(max_features))

    def selection(self, tournament_size=3):
        tournament_size_rand = np.random.choice(self.population_size, size=tournament_size, replace=False)
        selected = [self.population[i] for i in tournament_size_rand]
        return max(selected, key=lambda x: x.fitness)

    def crossover(self, parent1, parent2):
        child = Individual(self.max_features)

        for i in child.genome:
            chosen_gene = random.choice([parent1.genome[i], parent2.genome[i]])

            if isinstance(chosen_gene, list):
                child.genome[i] = list(chosen_gene) # Tworzymy kopię listy
            else:
                child.genome[i] = chosen_gene

        return child

    def mutate(self, individual, mutation_rate=0.1):
        if random.random() < mutation_rate:
            random_field = random.choice(list(individual.genome.keys()))

            if random_field == 'feature_mask':
                idx = random.randint(0, self.max_features - 1)
                individual.genome[random_field][idx] = 1 - individual.genome[random_field][idx]

            elif random_field == 'sma_choice':
                individual.genome[random_field] = random.randint(0, 2)

            elif random_field == 'model_type':
                individual.genome[random_field] = random.choice(['mlp', 'lstm', 'rnn', 'lnn'])

            elif random_field == 'layers':
                idx = random.randint(0, len(individual.genome[random_field]) - 1)
                individual.genome[random_field][idx] = random.choice([8, 16, 32, 64, 128])

            elif random_field == 'lr':
                individual.genome[random_field] = np.random.uniform(0.0001, 0.01)

            elif random_field == 'epochs':
                individual.genome[random_field] = np.random.randint(30, 100)

        return individual

    def evolve(self):
        # Elitaryzm: zachowujemy najlepszego osobnika, by nie stracić go przez mutację
        self.population.sort(key=lambda x: x.fitness, reverse=True)
        new_population = [self.population[0]]

        while len(new_population) < self.population_size:
            parent1 = self.selection()
            parent2 = self.selection()

            child = self.crossover(parent1, parent2)
            child = self.mutate(child)

            new_population.append(child)

        self.population = new_population

if __name__ == "__main__":
    ga = GeneticAlgorithm(population_size=10, max_features=10)
    print("Przykładowy genom pierwszego osobnika:")
    print(ga.population[0].genome)