import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
image = cv2.imread("flower1.jpg", 0)
rng = np.random.default_rng(1)

# Add Salt and Pepper noise
sp_noise = image.copy()
prob = 0.02
n = int(prob * image.size / 2)

# Salt
y = rng.integers(0, image.shape[0], n)
x = rng.integers(0, image.shape[1], n)
sp_noise[y, x] = 255

# Pepper
y = rng.integers(0, image.shape[0])
x = rng.integers(0, image.shape[1])
sp_noise[y, x] = 0

# Remove Salt and Pepper noise
median = cv2.medianBlur(sp_noise, 5)

# Add Gaussian noise
noise = rng.normal(0, 20, image.shape)
gaussian_noise = np.clip(image.astype(float) + noise, 0, 255).astype(np.uint8)

# Reduce Gaussian noise
restored = cv2.GaussianBlur(gaussian_noise, (5, 5), 0)

# Display
results = [image, sp_noise, median, gaussian_noise, restored]
titles = ["Original", "Salt & Pepper Noise", "Median Filter", "Gaussian Noise", "Gaussian Blur"]

plt.figure(figsize = (11,7))
for i in range(5):
    plt.subplot(2, 3, i+1)
    plt.imshow(results[i], cmap = "gray")
    plt.title(titles[i])
    plt.axis("off")
plt.tight_layout()
plt.show()
