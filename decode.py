"""CCPD2019 license plate decoder and character vocabularies.

Handles converting integer class IDs from dataset.py (or raw model logits)
into human-readable 7-character Chinese license plate strings, e.g.:
    [0, 0, 6, 26, 17, 29, 30] -> 皖AG2T56

Shared by both models (cnn/ + cnn_mlp/) and the GUI

Eeli Remes
"""

# # Official CCPD2019 character lookup tables.
# Letters 'I' and 'O' are omitted from Chinese license plates to avoid confusion
# with '1' and '0'; each table ends with 'O' as CCPD's fallback/placeholder token.

# Position 0: Chinese province abbreviations (34 classes)
PROVINCES = [
    "皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑",
    "苏", "浙", "京", "闽", "赣", "鲁", "豫", "鄂", "湘", "粤",
    "桂", "琼", "川", "贵", "云", "藏", "陕", "甘", "青", "宁",
    "新", "警", "学", "O",
]
# Position 1: City letter A-Z excluding I and O, plus fallback 'O' (25 classes)
ALPHABETS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z", "O",
]
# Positions 2-6: ALphanumeric A-Z (excl. I, O) + 0-9, plus fallback 'O' (35 classes)
ADS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "J", "K",
    "L", "M", "N", "P", "Q", "R", "S", "T", "U", "V",
    "W", "X", "Y", "Z",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "O",
]

# Map each of the 7 plate positions to its vocabulary
POSITION_VOCABS = (PROVINCES, ALPHABETS, ADS, ADS, ADS, ADS, ADS)

# Single source of truth for sizing the 7 classification heads in cnn/ and cnn_mlp/
NUM_CLASSES = [len(vocab) for vocab in POSITION_VOCABS] #[34, 25, 35, 35, 35, 35, 35]

def decode_plate(indices):
    """Decode a single 7-element sequence (Tensor/list) into a plate string that is human readable
    
    Args:
        indices: 1D PyTorch Tensor or Python sequence of 7 integer class IDs.

    Returns:
        str: Decoded 7-character license plate string (e.g "皖AG2T56").
    """
    if hasattr(indices, "tolist"):
        indices = indices.tolist() # Convert PyTorch Tensor into list
    if len(indices) != len(POSITION_VOCABS):
        raise ValueError(
            f"Expected {len(POSITION_VOCABS)} character indices, got {len(indices)}"
        )
    chars = []
    for pos, (vocab, raw_idx) in enumerate(zip(POSITION_VOCABS, indices)):
        idx = int(raw_idx)
        # Guard against negative or out-of-range indices (Python allows negative indexing)
        if not (0 <= idx < len(vocab)):
            raise ValueError(
                f"Index {idx} out of range for position {pos} expected 0..{len(vocab) - 1}"
            )
        chars.append(vocab[int(idx)])
    return "".join(chars)

def decode_batch(batch_indices):
    """Decode a batch of shape (B, 7) (Tensor or list of lists) into plate strings.
    
     Args:
        batch_indices: 2D Tensor of shape (B, 7) or list of 7-element sequences.

    Returns:
        list[str]: Decoded license plate strings of length B.
    """
    return [decode_plate(row) for row in batch_indices]

# Placeholder function - To-Do: decide model output format, change accordingly
def decode_logits(char_logits):
    """Decode model output logits from the 7 character heads into plate strings.

    Args:
        char_logits: Sequence of 7 tensors with shapes (B, NUM_CLASSES[i]).

    Returns:
        list[str]: Predicted license plate strings of length B.
    """
    # Each head has shape (B, C_i) -> argmax gives (B,) predicted class IDs
    preds_per_pos = [head.argmax(dim=-1).tolist() for head in char_logits]
    # Transpose from 7 lists of length B to B tuples of length 7
    return [decode_plate(row) for row in zip(*preds_per_pos)]

# Test the decoding
if __name__ == "__main__":
    from dataset import get_dataloaders # Import dataset.py

    train_loader, _, _ = get_dataloaders(
        max_train=16, max_val=8, max_test=8, batch_size=8
    )
    _, _, chars = next(iter(train_loader))

    print("NUM_CLASSES:", NUM_CLASSES)
    for row, plate in zip(chars.tolist(), decode_batch(chars)):
        print(f"{row} -> {plate}")
        