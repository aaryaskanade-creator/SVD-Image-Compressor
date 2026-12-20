
import matplotlib.pyplot as plt

from compressor import (
    load_image,
    apply_svd,
    reconstruct_image,
    calculate_storage,
    calculate_error
)

# STEP 1: Load the image
A = load_image("assets/sample.jpg")

print("Image loaded successfully!")
print("Image dimensions:", A.shape)

# STEP 2: Apply SVD
U, S, VT = apply_svd(A)

print("SVD decomposition completed!")

# STEP 3: Select compression rank
k = 50

# STEP 4: Reconstruct image
compressed = reconstruct_image(U, S, VT, k)

# STEP 5: Calculate storage
original, reduced = calculate_storage(A, k)

# STEP 6: Calculate error
error = calculate_error(A, compressed)

print("\n--- COMPRESSION RESULTS ---")
print("Selected rank:", k)
print("Original values:", original)
print("Reduced representation values:", reduced)
print("Reconstruction error:", error)

# STEP 7: Display images
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(A, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(compressed, cmap="gray")
plt.title("SVD Compressed Image")
plt.axis("off")

plt.tight_layout()
plt.show()
