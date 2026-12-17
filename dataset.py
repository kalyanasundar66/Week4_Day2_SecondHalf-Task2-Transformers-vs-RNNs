
import random
import torch


def create_dataset(num_samples=2000, seq_length=8, seed=42):
    """
    Generate a balanced toy dataset of digit sequences.

    Label:
        1 = Sorted sequence
        0 = Unsorted sequence
    """

    rng = random.Random(seed)

    sequences = []
    labels = []

    positive_samples = num_samples // 2
    negative_samples = num_samples - positive_samples

    # Generate sorted sequences
    for _ in range(positive_samples):
        sequence = sorted(
            [rng.randint(0, 9) for _ in range(seq_length)]
        )

        sequences.append(sequence)
        labels.append(1)

    # Generate unsorted sequences
    for _ in range(negative_samples):
        while True:
            sequence = [
                rng.randint(0, 9) for _ in range(seq_length)
            ]

            if sequence != sorted(sequence):
                break

        sequences.append(sequence)
        labels.append(0)

    # Shuffle the dataset
    combined = list(zip(sequences, labels))
    rng.shuffle(combined)

    sequences, labels = zip(*combined)

    X = torch.tensor(sequences, dtype=torch.long)
    y = torch.tensor(labels, dtype=torch.long)

    return X, y


if __name__ == "__main__":

    X, y = create_dataset()

    print("Dataset created successfully!")
    print("Input shape:", X.shape)
    print("Label shape:", y.shape)

    print("\nSample sequences:")

    for i in range(5):
        print(
            f"Sequence: {X[i].tolist()} | Label: {y[i].item()}"
        )

    print("\nClass distribution:")
    print("Sorted:", (y == 1).sum().item())
    print("Unsorted:", (y == 0).sum().item())
