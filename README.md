# Project 19 – Federated Learning

## The Influence of Data Distribution on Federated Learning Performance

### 1. Overview

This project investigates how data distribution among clients affects the performance of a Federated Learning model using the Federated Averaging (FedAvg) algorithm.

Two data distribution scenarios are compared:
- Balanced (IID-like) data distribution.
- Heterogeneous (Non-IID) data distribution using a Dirichlet distribution.

### 2. Objectives

- Implement balanced and heterogeneous data partitioning.
- Simulate federated learning across multiple clients.
- Apply the FedAvg aggregation algorithm.
- Evaluate model performance using Accuracy and Loss.
- Compare results across multiple independent experiments.

### 3. Experimental Configuration

| Parameter | Value |
|---|---:|
| Total samples | 300 |
| Number of classes | 3 |
| Number of clients | 5 |
| Independent runs | 5 |
| Communication rounds | 10 |
| Local epochs | 5 |
| Test size | 20% |
| Dirichlet alpha | 0.3 |

The dataset is synthetically generated using Gaussian distributions.

### 4. Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

### 5. Project Structure

```text
Project-19-Federated-Learning/
│
├── main.py
├── requirements.txt
├── README.md
│
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── data_partition.py
│   └── federated_learning.py
│
└── results/
    ├── summary.csv
    ├── individual_runs.csv
    ├── learning_curves.csv
    ├── accuracy_comparison.png
    └── loss_comparison.png
```

### 6. Experimental Results

The experiments produced the following average results:

| Metric | Balanced | Heterogeneous |
|---|---:|---:|
| Mean Accuracy | 1.0000 | 1.0000 |
| Accuracy Std | 0.0000 | 0.0000 |
| Mean Loss | 0.0986 | 0.1047 |

Both scenarios achieved 100% test accuracy in the conducted experiments.

The balanced scenario obtained a slightly lower average loss.

These results describe the current synthetic dataset and experimental configuration and should not be generalized to real-world datasets.

### 7. How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the experiments:

```bash
python main.py
```

The generated CSV files and comparison plots are saved in the `results/` directory.

### 8. Team Members

- HARKATI ABDENNOUT
- ALLAG MOUHAMED TAKY EDDINE

### 9. Project Status

Core implementation and experimental execution completed.