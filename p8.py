import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
image = cv2.imread("flower1.jpg", 0)

# Low-pass filter: avarage filter
low_pass = cv2.blur(image, (5,5))

# High-pass filter
kernel = np.array([
    [-1, -1, -1],
    [-1, 8, -1],
    [-1, -1, -1]
])

high_pass = cv2.filter2D(image, -1, kernel)

# Display
plt.figure(figsize = (11, 4))
plt.subplot(1, 3, 1)
plt.imshow(image, cmap = "gray")
plt.title("Original")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(low_pass, cmap="gray")
plt.title("Low Pass")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(high_pass, cmap="gray")
plt.title("High Pass")
plt.axis("off")

plt.tight_layout()
plt.show()
