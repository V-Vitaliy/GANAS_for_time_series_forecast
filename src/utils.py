import csv
import os

class ResultsLogger:
    def __init__(self, file_path='results/evolution_history.csv'):
        self.file_path = file_path
        self.header = [
            'generation', 'ind_id', 'fitness', 'rmse',
            'feature_mask', 'layers', 'lr', 'epochs'
        ]

        if not os.path.exists('results'):
            os.makedirs('results')

        if not os.path.exists(self.file_path):
            with open(self.file_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.header)

    def log_individual(self, gen, ind_id, individual, rmse, target_file=None):

        path = target_file if target_file else self.file_path

        layers_str = "-".join(map(str, individual.genome['layers']))
        mask_str = "".join(map(str, individual.genome['feature_mask']))

        row = [
            gen,
            ind_id,
            f"{individual.fitness:.6f}",
            f"{rmse:.6f}",
            mask_str,
            layers_str,
            f"{individual.genome['lr']:.5f}",
            individual.genome['epochs']
        ]

        with open(path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(row)

    def log_generation_summary(self, gen, best_individual, rmse):

        summary_path = 'results/best_individuals_only.csv'

        if not os.path.exists(summary_path):
            with open(summary_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(self.header)

        self.log_individual(gen, "BEST", best_individual, rmse, target_file=summary_path)