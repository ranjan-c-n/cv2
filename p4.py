import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read two images as grayscale
img1 = cv2.imread("flower1.jpg", 0)
img2 = cv2.imread("flower2.jpg", 0)

# Make the images the same size
img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))

# Convert both images to binary
_, image1 = cv2.threshold(img1, 127, 255, cv2.THRESH_BINARY)
_, image2 = cv2.threshold(img2, 127, 255, cv2.THRESH_BINARY)

# a. AND operation
and_result = cv2.bitwise_and(image1, image2)

# b. OR operation
or_result = cv2.bitwise_or(image1, image2)

# c. Intersection operation
intersection = cv2.bitwise_and(image1, image2)

# d. NOT operation
not_result = cv2.bitwise_not(image1)

# Display
images = [image1, image2, and_result, or_result, intersection, not_result]
titles = ["Image 1", "Image 2", "AND Result", "OR Result", "Intersection", "NOT Result"]

plt.figure(figsize=(10,7))
for i in range(6):
    plt.subplot(2, 3, i + 1)
    plt.imshow(images[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()
