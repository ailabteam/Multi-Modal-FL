# Multi-Modal Federated Learning for Human Activity Recognition

This repository contains the code for a federated learning system designed for human activity recognition using multi-modal sensor data from the PAMAP2 dataset.

## Table of Contents

- [Introduction](#introduction)
- [Dataset](#dataset)
- [Models](#models)
- [Federated Learning Setup](#federated-learning-setup)
- [Usage](#usage)
- [File Descriptions](#file-descriptions)

## Introduction

This project explores the application of federated learning (FL) to multi-modal sensor data for human activity recognition (HAR). The goal is to train a model that can accurately classify human activities based on data from wearable sensors, without centralizing the data from individual users. This approach preserves data privacy while still allowing for the collaborative training of a powerful model.

The system is designed to work with the PAMAP2 dataset, which contains data from sensors placed on the hand, chest, and ankle. The project includes scripts for preprocessing the data, training different models, and simulating a federated learning environment.

## Dataset

The project uses the [PAMAP2 Physical Activity Monitoring dataset](https://archive.ics.uci.edu/ml/datasets/pamap2+physical+activity+monitoring). This dataset contains data from 9 subjects performing 18 different activities, captured by 3 Inertial Measurement Units (IMUs) located on the hand, chest, and ankle.

### Preprocessing

The raw data is processed using the scripts in the `preprocessing/` directory. The key preprocessing steps include:

1.  **Data Cleaning:** Handling missing values through interpolation and forward/backward fill.
2.  **Sliding Windows:** Segmenting the time-series data into windows of a fixed size (e.g., 100 timesteps).
3.  **Labeling:** Assigning a single activity label to each window based on the mode of the labels within that window.
4.  **Federated Partitioning:** Splitting the data by subject to simulate a federated learning environment where each subject is a client.
5.  **Filtering:** The preprocessed data is filtered to include only the top 8 most frequent activities and the top 8 clients with the most data.

The final preprocessed data is saved as a `.npz` file containing the feature data (`X`), labels (`y`), and client IDs (`client_ids`).

## Models

Several models are implemented in this project, demonstrating different approaches to the HAR task:

1.  **`MLP` (`train_fl_v1.py`):** A simple Multi-Layer Perceptron that takes the flattened sensor data as input. This serves as a baseline model.

2.  **`LateFusionMLP` (`train_fl_late_fusion.py`):** This model uses a late fusion approach, where separate MLPs are used to process the data from each modality (hand, chest, ankle). The outputs of these MLPs are then concatenated and passed to a final classifier.

3.  **`LateFusionLSTM` (`train_late_fusion_update.py`):** This is the most advanced model in the project. It uses Long Short-Term Memory (LSTM) networks to process the time-series data from each modality. The hidden states of the LSTMs are then concatenated and fed to a classifier. This model is better suited for capturing the temporal dependencies in the sensor data.

## Federated Learning Setup

The federated learning process is simulated as follows:

1.  **Initialization:** A global model is initialized on a central server.
2.  **Distribution:** The global model's weights are sent to each client.
3.  **Local Training:** Each client trains the model on its own local data for a few epochs.
4.  **Aggregation:** The updated model weights from each client are sent back to the server.
5.  **Averaging:** The server aggregates the client weights (e.g., using Federated Averaging) to produce a new global model.
6.  **Iteration:** This process is repeated for a fixed number of rounds.

## Usage

To run the project, you first need to preprocess the data and then run one of the training scripts.

### 1. Preprocessing

1.  Download the PAMAP2 dataset and place it in a directory named `PAMAP2_Dataset/Protocol/`.
2.  Run the preprocessing script:
    ```bash
    python preprocessing/preprocess_pamap2_federated.py
    ```
    This will generate the `data_pamap2_federated_top8.npz` file.

### 2. Training

To train one of the models, run the corresponding script:

-   **Baseline MLP:**
    ```bash
    python train_fl_v1.py
    ```
-   **Late Fusion MLP:**
    ```bash
    python train_fl_late_fusion.py
    ```
-   **Late Fusion LSTM:**
    ```bash
    python train_late_fusion_update.py
    ```

## File Descriptions

-   **`train_fl_v1.py`**: A simple federated learning setup with a basic MLP model.
-   **`train_fl_late_fusion.py`**: Implements a late fusion approach with separate MLPs for each modality.
-   **`train_late_fusion_update.py`**: The most recent version, which uses LSTMs for each modality in a late fusion architecture.
-   **`preprocessing/`**: This directory contains scripts for data preprocessing.
    -   **`preprocess_pamap2.py`**: A script for basic preprocessing of the PAMAP2 dataset.
    -   **`preprocess_pamap2_federated.py`**: A script that preprocesses the data and partitions it by client for the federated learning setup.
