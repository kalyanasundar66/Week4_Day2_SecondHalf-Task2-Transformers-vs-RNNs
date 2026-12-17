
import random
import torch


def create_dataset(num_samples=2000, seq_length=8, seed=42):
    """
    Generate a balanced toy dataset of digit sequences.

    Label:
        1 = Sorted sequence
        0 = Unsorted sequence

    Negative samples:
        Half are near-sorted (one adjacent pair swapped).
        Half are randomly generated unsorted sequences.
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

    # Generate challenging unsorted sequences
    for i in range(negative_samples):
        while True:
            sequence = [
                rng.randint(0, 9) for _ in range(seq_length)
            ]

            # Half the negative samples will be near-sorted
            if i % 2 == 0:
                sequence.sort()

                # Swap two adjacent elements
                j = rng.randrange(seq_length - 1)

                sequence[j], sequence[j + 1] = (
                    sequence[j + 1],
                    sequence[j]
                )

            # Ensure the sequence is actually unsorted
            if sequence != sorted(sequence):
                break

        sequences.append(sequence)
        labels.append(0)

    # Shuffle the complete dataset
    combined = list(zip(sequences, labels))
    rng.shuffle(combined)

    sequences, labels = zip(*combined)

    # Convert to PyTorch tensors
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
