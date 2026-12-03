import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read two images
img1 = cv2.imread("flower1.jpg")
img2 = cv2.imread("flower2.jpg")

# Convert BGR to RGB
img1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)
img2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)

# Make both images the same size
img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

# a. Addition
addition = cv2.add(img1, img2)

# b. Subtraction
subtraction = cv2.subtract(img1, img2)

# c. Mean value
mean_value = np.mean(img1)
print("Mean value of Image 1 =", mean_value)

# Display
plt.figure(figsize = (10,7))
plt.subplot(2,2,1); plt.imshow(img1); plt.title("Image 1"); plt.axis("off")
plt.subplot(2,2,2); plt.imshow(img2); plt.title("Image 2"); plt.axis("off")
plt.subplot(2,2,3); plt.imshow(addition); plt.title("Addition"); plt.axis("off")
plt.subplot(2,2,4); plt.imshow(subtraction); plt.title("Subtraction"); plt.axis("off")
plt.tight_layout()
plt.show()
