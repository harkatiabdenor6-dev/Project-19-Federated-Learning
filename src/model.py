
import numpy as np


def initialize_model(input_dim, num_classes, seed=42):
    """Create the initial global model."""

    rng = np.random.default_rng(seed)

    weights = rng.normal(
        0, 0.01, size=(input_dim, num_classes)
    )

    bias = np.zeros(num_classes)

    return {
        "weights": weights,
        "bias": bias
    }


def predict_proba(model, X):
    """Calculate class probabilities."""

    logits = X @ model["weights"] + model["bias"]

    logits -= np.max(logits, axis=1, keepdims=True)

    exp_logits = np.exp(logits)

    return exp_logits / np.sum(
        exp_logits, axis=1, keepdims=True
    )


def predict(model, X):
    """Predict the class of each sample."""

    probabilities = predict_proba(model, X)

    return np.argmax(probabilities, axis=1)


def train_local_model(
    model, X, y, learning_rate=0.1, epochs=10
):
    """Train a local model using gradient descent."""

    num_samples = len(y)
    num_classes = model["bias"].shape[0]

    for _ in range(epochs):

        probabilities = predict_proba(model, X)

        targets = np.eye(num_classes)[y]

        error = probabilities - targets

        grad_weights = X.T @ error / num_samples
        grad_bias = np.mean(error, axis=0)

        model["weights"] -= learning_rate * grad_weights
        model["bias"] -= learning_rate * grad_bias

    return model



    

def evaluate_model(model, X, y):
    """Evaluate the model using accuracy and loss."""

    probabilities = predict_proba(model, X)

    predictions = np.argmax(probabilities, axis=1)

    accuracy = np.mean(predictions == y)

    loss = -np.mean(
        np.log(probabilities[np.arange(len(y)), y] + 1e-12)
    )

    return {
        "accuracy": float(accuracy),
        "loss": float(loss)
    }
