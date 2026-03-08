import random
import numpy as np

class Individual:
    def __init__(self, max_features, max_layers=4):

        self.max_features = max_features
        num_layers = random.randint(2, max_layers)
        self.genome = {
            'feature_mask': [random.randint(0, 1) for _ in range(max_features)],
            'layers': [random.choice([8,16, 32, 64, 128]) for _ in range(num_layers)],
            'lr': np.random.uniform(0.0001, 0.01),
            'epochs': np.random.randint(10, 100),
            'batch_size': 32
        }
        self.fitness = 0.0

class GeneticAlgorithm:
    def __init__(self, population_size, max_features):
        self.population_size = population_size
        self.max_features = max_features
        self.population = []

        for _ in range(population_size):
            self.population.append(Individual(max_features))

    def selection(self, tournament_size=3):

        tournament_size_rand = np.random.choice([i for i in range(0,self.population_size-1)], size=tournament_size, replace=False)

        selected = [self.population[i] for i in tournament_size_rand]

        return max(selected, key=lambda x: x.fitness)

    def crossover(self, parent1, parent2):

        child = Individual(self.max_features)
        for i in child.genome:
            child.genome[i] = random.choice([parent1.genome[i], parent2.genome[i]])

        return child

    def mutate(self, individual, mutation_rate=0.1):

        if random.random() < mutation_rate:
            rondom_field = random.choice(list(individual.genome.keys()))
            if rondom_field == 'feature_mask':
                individual.genome[rondom_field][random.randint(0, self.max_features-1)] = 1 - individual.genome[rondom_field][random.randint(0, self.max_features-1)]
            elif rondom_field == 'layers':
                individual.genome[rondom_field][random.randint(0, len(individual.genome[rondom_field])-1)] = random.choice([8,16, 32, 64, 128])
            elif rondom_field == 'lr':
                individual.genome[rondom_field] = np.random.uniform(0.0001, 0.01)
            elif rondom_field == 'epochs':
                individual.genome[rondom_field] = np.random.randint(10, 100)

        return individual




    def evolve(self):

        new_population = []

        while len(new_population) < self.population_size:
            parent1 = self.selection()
            parent2 = self.selection()
            child = self.crossover(parent1, parent2)
            child = self.mutate(child)
            new_population.append(child)

        self.population = new_population

        pass

if __name__ == "__main__":
    ga = GeneticAlgorithm(population_size=10, max_features=12)
    print(ga.population[0].genome)
    pass