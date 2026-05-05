# Evaluation

Implement one shared evaluator that:

1. Loads the same records/splits for all methods
2. Runs each detector
3. Matches detected peaks to reference annotations with a fixed tolerance window
4. Reports precision, recall, F1 for each method

Keep this module detector-agnostic.
