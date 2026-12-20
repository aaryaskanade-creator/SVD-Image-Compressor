
import matplotlib.pyplot as plt

from compressor import (
    load_image,
    apply_svd,
    reconstruct_image,
    calculate_storage,
    calculate_error
)

# Load original image
A = load_image("assets/sample.jpg")

print("Image loaded:", A.shape)

# Perform SVD only once
U, S, VT = apply_svd(A)

print("SVD completed successfully!")

# Test different compression ranks
ranks = [10, 25, 50, 100, 350]

# Avoid ranks larger than the available matrix dimensions
ranks = [k for k in ranks if k <= min(A.shape)]

# Display original image
plt.figure(figsize=(12, 8))

plt.subplot(2, 3, 1)
plt.imshow(A, cmap="gray")
plt.title("Original Image")
plt.axis("off")

# Test each rank
for i, k in enumerate(ranks):

    compressed = reconstruct_image(U, S, VT, k)

    original, reduced = calculate_storage(A, k)

    error = calculate_error(A, compressed)

    print("\nRank:", k)
    print("Stored values:", reduced)
    print("Reconstruction error:", error)

    plt.subplot(2, 3, i + 2)
    plt.imshow(compressed, cmap="gray")
    plt.title(f"Rank = {k}")
    plt.axis("off")

plt.tight_layout()
plt.show()
