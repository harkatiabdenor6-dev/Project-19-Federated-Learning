

import numpy as np


def create_heterogeneous_partitions(
    labels,
    num_clients,
    alpha=0.3,
    seed=42,
    min_samples=30,
    max_attempts=10000
):
    """
    Create Non-IID partitions using a Dirichlet distribution.

    Each client receives at least min_samples,
    while preserving different class proportions.
    """

    if num_clients <= 0:
        raise ValueError("num_clients must be positive")

    if alpha <= 0:
        raise ValueError("alpha must be positive")

    if min_samples < 1:
        raise ValueError("min_samples must be positive")

    if min_samples * num_clients > len(labels):
        raise ValueError("Not enough samples for all clients")

    rng = np.random.default_rng(seed)
    classes = np.unique(labels)

    for attempt in range(max_attempts):

        client_indices = [[] for _ in range(num_clients)]

        for class_label in classes:

            class_indices = np.where(labels == class_label)[0]
            rng.shuffle(class_indices)

            proportions = rng.dirichlet(
                np.full(num_clients, alpha)
            )

            counts = rng.multinomial(
                len(class_indices), proportions
            )

            start = 0

            for client_id, count in enumerate(counts):

                client_indices[client_id].extend(
                    class_indices[start:start + count]
                )

                start += count

        if all(
            len(indices) >= min_samples
            for indices in client_indices
        ):

            return {
                client_id: rng.permutation(indices)
                for client_id, indices in enumerate(client_indices)
            }

    raise RuntimeError(
        "Could not create valid partitions. "
        "Try increasing max_attempts or reducing min_samples."
    )


def create_balanced_partitions(labels, num_clients, seed=42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(labels))
    partitions = np.array_split(indices, num_clients)

    return {
        client_id: partition
        for client_id, partition in enumerate(partitions)
    }