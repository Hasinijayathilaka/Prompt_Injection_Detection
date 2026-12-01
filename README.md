# Federated Learning-Based Prompt Injection Detection for Large Language Models

## Overview

This project investigates the use of federated learning for detecting prompt injection attacks targeting large language models (LLMs).

Prompt injection attacks can manipulate the behaviour of language models through carefully designed inputs. This research explores a collaborative detection approach in which multiple clients participate in model training without directly combining their local training data.

## Research Objective

The main objective was to explore whether federated learning could support prompt injection detection across distributed data sources.

The project focuses on combining NLP-based classification with federated training to investigate a privacy-conscious approach to identifying potentially malicious prompts.

## Approach

The research uses:

- **BERT and DistilBERT:** Transformer-based models for text classification.
- **Federated Learning:** Training across multiple participating clients.
- **Federated Averaging (FedAvg):** Combining locally trained model updates.
- **Non-IID Data:** Exploring federated training when clients have different data distributions.
- **Local Training:** Training models on individual client datasets before aggregation.

The experiments examine how the global model develops through multiple rounds of local training and aggregation.

## Federated Learning Workflow

1. Initialize the global classification model.
2. Distribute the model to participating clients.
3. Train each model locally using the client's data.
4. Collect locally trained model updates.
5. Aggregate updates using FedAvg.
6. Update the global model and continue training.

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- BERT
- DistilBERT
- Federated Learning
- FedAvg
- Natural Language Processing

## Repository Contents

The Jupyter Notebook contains the implementation, experimental setup, and evaluation results.

## Research Output

This work is available as an arXiv preprint.

**“Federated Learning-Based Prompt Injection Detection for Large Language Models”**

## Author

**Hasini Jayathilaka**

BSc (Joint Major) Computing and Information Systems and Mathematics  
Wayamba University of Sri Lanka
