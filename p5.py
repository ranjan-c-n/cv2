import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
img = cv2.imread("flower1.jpg", 0)

# a. Histogram using standard equalization
hist = cv2.calcHist([img], [0], None, [256], [0, 256])

# Histogram eqyualization
equalized = cv2.equalizeHist(img)

# b. Histogram without using histogram function
manual_hist = np.zeros(256, dtype=int)

for pixel in img.ravel():
    manual_hist[pixel] += 1

# Display
plt.figure(figsize=(10, 7))
plt.subplot(2, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')

plt.subplot(2, 2, 2)
plt.plot(hist)
plt.title("Histogram - Standard Function")

plt.subplot(2, 2, 3)
plt.imshow(equalized, cmap='gray')
plt.title("Equalized Image")
plt.axis('off')

plt.subplot(2, 2, 4)
plt.plot(manual_hist)
plt.title("Histogram - Manual Calculation")

plt.tight_layout()
plt.show()
