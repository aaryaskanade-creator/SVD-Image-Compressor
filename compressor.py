
import numpy as np
from PIL import Image


# STEP 1: Load the image
def load_image(path):
    image = Image.open(path).convert("L")
    image_matrix = np.array(image, dtype=float)
    return image_matrix


# STEP 2: Apply Singular Value Decomposition
def apply_svd(image_matrix):
    U, S, VT = np.linalg.svd(
        image_matrix,
        full_matrices=False
    )
    return U, S, VT


# STEP 3: Reconstruct the image using k values
def reconstruct_image(U, S, VT, k):
    U_k = U[:, :k]
    S_k = np.diag(S[:k])
    VT_k = VT[:k, :]

    reconstructed = U_k @ S_k @ VT_k

    reconstructed = np.clip(reconstructed, 0, 255)

    return reconstructed


# STEP 4: Calculate storage requirements
def calculate_storage(image_matrix, k):
    m, n = image_matrix.shape

    original_values = m * n
    compressed_values = k * (m + n + 1)

    return original_values, compressed_values


# STEP 5: Calculate reconstruction error
def calculate_error(original, reconstructed):
    error = np.sqrt(np.mean((original - reconstructed) ** 2))
    return error
