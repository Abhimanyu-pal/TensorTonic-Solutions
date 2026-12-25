import numpy as np

def positional_encoding(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """
    Returns a NumPy array of shape (seq_len, d_model).
    """
    # Write code here
    pos = np.arange(seq_len, dtype=float)[:, None]
    i = np.arange(0, d_model, 2, dtype=float)

    angles = pos * np.exp(-i * (np.log(base) / d_model))
    z = 1j * np.exp(-1j * angles)  # real = sin(angles), imag = cos(angles)
    return z.view(np.float64)[:, :d_model]