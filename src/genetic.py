import random
import numpy as np
import copy

class Individual:
    def __init__(self, max_features=12, max_layers=2):
        """
        max_features = 4 (OHLC) + 10 (Wskaźniki) - 2 (SMA) = 12
        """
        num_layers = random.randint(1, max_layers)

        self.genome = {
            'feature_mask': [random.randint(0, 1) for _ in range(max_features)],
            'sma_choice': random.randint(0, 2),
            'model_type' : random.choice(['mlp', 'lstm', 'rnn', 'lnn']),
            'layers': [random.choice([4, 8, 16, 32]) for _ in range(num_layers)],
            'seq_len': random.randint(5, 30),
            'horizon': random.randint(1, 5),
            'lr': float(np.random.uniform(0.0001, 0.01)),
            # Zmniejszono liczbę epok, aby skompensować czasochłonność Walk-Forward (3-4 krotne trenowanie)
            'epochs': int(random.randint(15, 40)),
            'batch_size': int(random.choice([16, 32, 64]))
        }

        self.fitness = 0.0
        self.metrics = {}

    def clone(self):
        new_ind = Individual()
        new_ind.genome = copy.deepcopy(self.genome)
        new_ind.fitness = self.fitness
        new_ind.metrics = copy.deepcopy(self.metrics)
        return new_ind

class GeneticAlgorithm:
    def __init__(self, population_size, max_features):
        self.population_size = population_size
        self.max_features = max_features
        self.population = [Individual(max_features) for _ in range(population_size)]

    def _hamming_distance(self, mask1, mask2):
        """Pomocnicza metoda do obliczania różnic między dwiema maskami cech."""
        return sum(c1 != c2 for c1, c2 in zip(mask1, mask2))

    def apply_novelty_search(self):
        """
        --- Novelty Search (Wersja Dynamiczna) ---
        Cel: Dać bonus (np. +10% do fitness) osobnikom, które są bardziej unikalne niż średnia populacji.
        """
        pop_size = len(self.population)
        if pop_size < 2:
            return

        # 1. Obliczamy wszystkie unikalne dystanse w populacji, by znaleźć globalną średnią
        all_distances = []
        for i in range(pop_size):
            mask_i = self.population[i].genome['feature_mask']
            for j in range(i + 1, pop_size):
                mask_j = self.population[j].genome['feature_mask']
                all_distances.append(self._hamming_distance(mask_i, mask_j))

        # Globalny próg (średni dystans dla całej populacji)
        global_mean_dist = sum(all_distances) / len(all_distances)

        # 2. Oceniamy unikalność każdego osobnika względem globalnej średniej
        for ind in self.population:
            mask = ind.genome['feature_mask']
            total_dist = 0

            # Liczymy dystans do WSZYSTKICH innych osobników
            for other in self.population:
                if ind is not other:
                    total_dist += self._hamming_distance(mask, other.genome['feature_mask'])

            avg_dist = total_dist / (pop_size - 1)

            # Jeśli osobnik jest bardziej unikalny niż wynosi średnia populacji, dajemy bonus
            if avg_dist > global_mean_dist:
                ind.fitness *= 1.1

    def selection(self, population_subset, tournament_size=3):
        """Wybiera najlepszego osobnika z PODANEJ subpopulacji (gatunku)."""
        if len(population_subset) < tournament_size:
            tournament_size = len(population_subset)
        if tournament_size == 0:
            return None

        tournament_size_rand = np.random.choice(len(population_subset), size=tournament_size, replace=False)
        selected = [population_subset[i] for i in tournament_size_rand]
        return max(selected, key=lambda x: x.fitness)

    def crossover(self, parent1, parent2):
        child = Individual(self.max_features)
        for key in child.genome:
            chosen_gene = random.choice([parent1.genome[key], parent2.genome[key]])
            if isinstance(chosen_gene, list):
                child.genome[key] = list(chosen_gene)
            else:
                child.genome[key] = chosen_gene
        # Dziecko zawsze dziedziczy gatunek (model_type) po rodzicach
        child.genome['model_type'] = parent1.genome['model_type']
        return child

    def mutate(self, individual, mutation_rate=0.15, hypermutation=False):
        current_rate = 0.5 if hypermutation else mutation_rate

        if random.random() < current_rate:
            gene_to_mutate = random.choice(list(individual.genome.keys()))

            if gene_to_mutate == 'feature_mask':
                flips = random.randint(1, 3) if hypermutation else 1
                for _ in range(flips):
                    idx = random.randint(0, self.max_features - 1)
                    individual.genome['feature_mask'][idx] = 1 - individual.genome['feature_mask'][idx]

            elif gene_to_mutate == 'sma_choice':
                individual.genome['sma_choice'] = random.randint(0, 2)

            elif gene_to_mutate == 'model_type':
                # UWAGA: Mutacja gatunku pozwala osobnikowi "przeskoczyć" do innego plemienia
                individual.genome['model_type'] = random.choice(['mlp', 'lstm', 'rnn', 'lnn'])

            elif gene_to_mutate == 'layers':
                idx = random.randint(0, len(individual.genome['layers']) - 1)
                individual.genome['layers'][idx] = random.choice([8, 16, 32, 64, 128])

            elif gene_to_mutate == 'seq_len':
                shift = random.choice([-2, -1, 1, 2])
                individual.genome['seq_len'] = max(5, min(30, individual.genome['seq_len'] + shift))

            elif gene_to_mutate == 'horizon':
                individual.genome['horizon'] = random.randint(1, 5)

            elif gene_to_mutate == 'lr':
                individual.genome['lr'] = float(np.random.uniform(0.0001, 0.01))

        return individual

    def evolve(self, generation_number):
        """
        Ewolucja z podziałem na gatunki (Speciation).
        """
        # Aplikujemy bonus za innowacyjność przed krzyżowaniem
        self.apply_novelty_search()

        self.population.sort(key=lambda x: x.fitness, reverse=True)
        new_population = []

        # Elitaryzm (najlepsze 2 z całej populacji niezależnie od gatunku)
        new_population.extend([self.population[0].clone(), self.population[1].clone()])

        # Imigranci zapobiegający stagnacji
        for _ in range(2):
            new_population.append(Individual(self.max_features))

        is_cataclysm = (generation_number % 5 == 0 and generation_number > 0)

        # Używamy słownika, co jest dużo czystsze niż 4 osobne listy
        species_dict = {'mlp': [], 'lstm': [], 'rnn': [], 'lnn': []}
        for ind in self.population:
            species_dict[ind.genome['model_type']].append(ind)

        while len(new_population) < self.population_size:
            # Losujemy plemię, które chcemy rozmnożyć
            gatunek = random.choice(['mlp', 'lstm', 'rnn', 'lnn'])
            species_pop = species_dict[gatunek]

            # Jeśli plemię ma wystarczająco dużo członków, krzyżujemy wewnątrz plemienia
            if len(species_pop) >= 2:
                parent1 = self.selection(species_pop)
                parent2 = self.selection(species_pop)
            else:
                # Opcja awaryjna: dobieramy z całej populacji
                parent1 = self.selection(self.population)
                parent2 = self.selection(self.population)

            child = self.crossover(parent1, parent2)
            child = self.mutate(child, hypermutation=is_cataclysm)
            new_population.append(child)

        self.population = new_population