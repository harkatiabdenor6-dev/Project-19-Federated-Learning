
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from src.data_partition import (
    create_balanced_partitions,
    create_heterogeneous_partitions
)

from src.federated_learning import train_federated


def run_experiments():

    # Experiment configuration
    NUM_RUNS = 5
    NUM_CLIENTS = 5
    NUM_ROUNDS = 10
    LOCAL_EPOCHS = 5

    seeds = [42, 43, 44, 45, 46]

    # 1. Generate synthetic dataset
    rng = np.random.default_rng(42)

    X = np.vstack([
        rng.normal(loc=[-2, -2], scale=0.7, size=(100, 2)),
        rng.normal(loc=[2, -2], scale=0.7, size=(100, 2)),
        rng.normal(loc=[0, 2], scale=0.7, size=(100, 2))
    ])

    y = np.repeat([0, 1, 2], 100)

    # 2. Split into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=2026,
        stratify=y
    )

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    all_results = []
    all_histories = []

    # 3. Run five independent experiments
    for run, seed in enumerate(seeds, start=1):

        print(f"\n========== RUN {run}/{NUM_RUNS} ==========")

        distributions = {
            "Balanced": create_balanced_partitions(
                y_train, NUM_CLIENTS, seed=seed
            ),

            "Heterogeneous": create_heterogeneous_partitions(
                y_train, NUM_CLIENTS, alpha=0.3, seed=seed
            )
        }
        if run == 1:

            for name, partitions in distributions.items():

                print(f"\n--- CLIENT DISTRIBUTION: {name} ---")

                for client_id, indices in partitions.items():

                    counts = np.bincount(
                        y_train[indices],
                        minlength=3
                    )

                    percentages = np.round(
                        counts / len(indices) * 100, 1
                    )

                    print(
                        f"Client {client_id}: "
                        f"Samples={len(indices)} | "
                        f"Classes={counts} | "
                        f"Percentages={percentages}%"
                    )

        for distribution, partitions in distributions.items():

            print(f"\n--- {distribution} ---")

            _, history = train_federated(
                X_train,
                y_train,
                partitions,
                num_classes=3,
                rounds=NUM_ROUNDS,
                local_epochs=LOCAL_EPOCHS,
                learning_rate=0.1,
                seed=seed,
                X_test=X_test,
                y_test=y_test
            )

            final = history[-1]

            all_results.append({
                "Run": run,
                "Seed": seed,
                "Distribution": distribution,
                "Accuracy": final["accuracy"],
                "Loss": final["loss"]
            })

            for record in history:
                all_histories.append({
                    "Run": run,
                    "Seed": seed,
                    "Distribution": distribution,
                    **record
                })

    # 4. Calculate mean and standard deviation
    results_df = pd.DataFrame(all_results)

    summary = results_df.groupby("Distribution").agg(
        Accuracy_Mean=("Accuracy", "mean"),
        Accuracy_Std=("Accuracy", "std"),
        Loss_Mean=("Loss", "mean"),
        Loss_Std=("Loss", "std")
    ).reset_index()

    print("\n========== EXPERIMENT SUMMARY ==========")
    print(summary.round(4).to_string(index=False))

    # 5. Save results
    results_df.to_csv(
        "results/individual_runs.csv", index=False
    )

    summary.to_csv(
        "results/summary.csv", index=False
    )

    # 6. Calculate average learning curves
    history_df = pd.DataFrame(all_histories)

    curve_summary = history_df.groupby(
        ["Distribution", "round"]
    ).agg(
        Accuracy_Mean=("accuracy", "mean"),
        Accuracy_Std=("accuracy", "std"),
        Loss_Mean=("loss", "mean"),
        Loss_Std=("loss", "std")
    ).reset_index()

    curve_summary.to_csv(
        "results/learning_curves.csv", index=False
    )

    # 7. Plot mean accuracy
    plt.figure(figsize=(9, 5))

    for distribution in ["Balanced", "Heterogeneous"]:

        data = curve_summary[
            curve_summary["Distribution"] == distribution
        ]

        plt.plot(
            data["round"],
            data["Accuracy_Mean"],
            marker="o",
            label=distribution
        )

        plt.fill_between(
            data["round"],
            data["Accuracy_Mean"] - data["Accuracy_Std"].fillna(0),
            data["Accuracy_Mean"] + data["Accuracy_Std"].fillna(0),
            alpha=0.15
        )

    plt.xlabel("Communication Rounds")
    plt.ylabel("Test Accuracy")
    plt.title("Mean Test Accuracy Across Five Runs")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("results/accuracy_comparison.png")
    plt.close()

    # 8. Plot mean loss
    plt.figure(figsize=(9, 5))

    for distribution in ["Balanced", "Heterogeneous"]:

        data = curve_summary[
            curve_summary["Distribution"] == distribution
        ]

        plt.plot(
            data["round"],
            data["Loss_Mean"],
            marker="o",
            label=distribution
        )

        plt.fill_between(
            data["round"],
            np.maximum(
                0, data["Loss_Mean"] - data["Loss_Std"].fillna(0)
            ),
            data["Loss_Mean"] + data["Loss_Std"].fillna(0),
            alpha=0.15
        )

    plt.xlabel("Communication Rounds")
    plt.ylabel("Test Loss")
    plt.title("Mean Test Loss Across Five Runs")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig("results/loss_comparison.png")
    plt.close()

    print("\nAll experiments completed successfully!")
    print("Results saved in the results/ folder.")


if __name__ == "__main__":
    run_experiments()



def create_balanced_partitions(labels, num_clients, seed=42):

    rng = np.random.default_rng(seed)

    indices = rng.permutation(len(labels))

    partitions = np.array_split(indices, num_clients)

    return {
        client_id: partition
        for client_id, partition in enumerate(partitions)
    }