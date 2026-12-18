
import numpy as np

from src.model import (
    initialize_model,
    train_local_model,
    evaluate_model
)


def federated_averaging(local_models, client_sizes):
    """Aggregate local models using FedAvg."""

    total_samples = sum(client_sizes)

    global_weights = np.zeros_like(
        local_models[0]["weights"]
    )

    global_bias = np.zeros_like(
        local_models[0]["bias"]
    )

    for model, size in zip(local_models, client_sizes):

        weight = size / total_samples

        global_weights += weight * model["weights"]
        global_bias += weight * model["bias"]

    return {
        "weights": global_weights,
        "bias": global_bias
    }


def train_federated(
    X, y, client_partitions,
    num_classes,
    rounds=20,
    local_epochs=5,
    learning_rate=0.1,
    seed=42,
    X_test=None,
    y_test=None
):
    """Run Federated Learning using FedAvg."""

    global_model = initialize_model(
        X.shape[1], num_classes, seed
    )

    # Use test data when provided
    X_eval = X if X_test is None else X_test
    y_eval = y if y_test is None else y_test

    history = []

    for round_number in range(rounds):

        local_models = []
        client_sizes = []

        for indices in client_partitions.values():

            local_model = {
                "weights": global_model["weights"].copy(),
                "bias": global_model["bias"].copy()
            }

            local_model = train_local_model(
                local_model,
                X[indices],
                y[indices],
                learning_rate,
                local_epochs
            )

            local_models.append(local_model)
            client_sizes.append(len(indices))

        global_model = federated_averaging(
            local_models, client_sizes
        )

        metrics = evaluate_model(
            global_model, X_eval, y_eval
        )

        history.append({
            "round": round_number + 1,
            "accuracy": metrics["accuracy"],
            "loss": metrics["loss"]
        })

        print(
            f"Round {round_number + 1}/{rounds} | "
            f"Accuracy: {metrics['accuracy']:.4f} | "
            f"Loss: {metrics['loss']:.4f}"
        )

    return global_model, history

