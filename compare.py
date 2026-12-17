
import csv
from pathlib import Path


# ==========================================
# LOAD EXPERIMENT RESULTS
# ==========================================

RESULTS_FILE = Path("results/comparison_results.csv")


def load_results():

    results = []

    with open(RESULTS_FILE, "r", newline="") as file:

        reader = csv.DictReader(file)

        for row in reader:
            results.append(row)

    return results


# ==========================================
# COMPARE MODELS
# ==========================================

def compare_models(results):

    print("\n" + "=" * 65)
    print("LSTM VS TRANSFORMER - PERFORMANCE COMPARISON")
    print("=" * 65)

    print(
        f"{'Model':<15}"
        f"{'Accuracy':<18}"
        f"{'Training Time':<18}"
    )

    print("-" * 65)

    for result in results:

        print(
            f"{result['Model']:<15}"
            f"{result['Test Accuracy (%)']}%{'':<12}"
            f"{result['Training Time (seconds)']} sec"
        )

    # Find best accuracy
    best_accuracy = max(
        results,
        key=lambda x: float(x["Test Accuracy (%)"])
    )

    # Find fastest model
    fastest_model = min(
        results,
        key=lambda x: float(x["Training Time (seconds)"])
    )

    lstm_time = float(results[0]["Training Time (seconds)"])
    transformer_time = float(results[1]["Training Time (seconds)"])

    time_difference = transformer_time - lstm_time

    print("\n" + "=" * 65)
    print("EXPERIMENT OBSERVATIONS")
    print("=" * 65)

    print(
        f"Best accuracy: {best_accuracy['Model']} "
        f"({best_accuracy['Test Accuracy (%)']}%)"
    )

    print(
        f"Fastest training: {fastest_model['Model']} "
        f"({fastest_model['Training Time (seconds)']} seconds)"
    )

    print(
        f"Training time difference: {time_difference:.2f} seconds"
    )

    print(
        f"Transformer took "
        f"{transformer_time / lstm_time:.2f} times "
        f"as long as LSTM."
    )

    print("\nComparison completed successfully!")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    if not RESULTS_FILE.exists():

        print("Results file not found!")
        print("Please run the training experiment first.")

    else:

        results = load_results()

        compare_models(results)
