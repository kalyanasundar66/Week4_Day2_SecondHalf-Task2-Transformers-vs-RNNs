
import time
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split

from dataset import create_dataset
from models import LSTMClassifier, TransformerClassifier


# ==========================================
# CONFIGURATION
# ==========================================

BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
RANDOM_SEED = 42

torch.manual_seed(RANDOM_SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# DATASET PREPARATION
# ==========================================

def prepare_data():

    X, y = create_dataset(
        num_samples=2000,
        seq_length=8,
        seed=RANDOM_SEED
    )

    dataset = TensorDataset(X, y)

    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(RANDOM_SEED)

    train_dataset, test_dataset = random_split(
        dataset,
        [train_size, test_size],
        generator=generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, test_loader


# ==========================================
# MODEL TRAINING
# ==========================================

def train_model(model, train_loader, test_loader, model_name):

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    start_time = time.perf_counter()

    print(f"\nTraining {model_name}")
    print("-" * 45)

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for inputs, labels in train_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        epoch_loss = total_loss / len(train_loader)
        train_accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Loss: {epoch_loss:.4f} "
            f"Accuracy: {train_accuracy:.2f}%"
        )

    # Calculate training time
    if device.type == "cuda":
        torch.cuda.synchronize()

    training_time = time.perf_counter() - start_time

    # ======================================
    # MODEL EVALUATION
    # ======================================

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for inputs, labels in test_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            predictions = torch.argmax(outputs, dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    test_accuracy = 100 * correct / total

    print("\nEvaluation Results")
    print("Test Accuracy:", f"{test_accuracy:.2f}%")
    print("Training Time:", f"{training_time:.2f} seconds")

    return {
        "model": model_name,
        "accuracy": round(test_accuracy, 2),
        "training_time": round(training_time, 2)
    }


# ==========================================
# RUN BOTH MODELS
# ==========================================

def run_experiments():

    train_loader, test_loader = prepare_data()

    results = []

    # Train LSTM
    lstm_model = LSTMClassifier()

    lstm_results = train_model(
        lstm_model,
        train_loader,
        test_loader,
        "LSTM"
    )

    results.append(lstm_results)

    # Reset seed for reproducible model initialization
    torch.manual_seed(RANDOM_SEED)

    # Train Transformer
    transformer_model = TransformerClassifier()

    transformer_results = train_model(
        transformer_model,
        train_loader,
        test_loader,
        "Transformer"
    )

    results.append(transformer_results)

    return results


if __name__ == "__main__":

    print("=" * 50)
    print("TRANSFORMERS VS RNNs")
    print("=" * 50)

    print("Device:", device)
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)

    results = run_experiments()

    print("\nTraining experiments completed!")
