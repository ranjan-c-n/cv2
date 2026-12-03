import cv2
import numpy as np
import matplotlib.pyplot as plt

#Read the image
img = cv2.imread("flower1.jpg")
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#a. Negative
negative = 255 - gray

#b. Horizontal flip
flip = cv2.flip(rgb, 1)

#c. Thresholding
_, threshold = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

#d. Contrast Stretching
contrast = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)

#Display
plt.figure(figsize = (10,6))
plt.subplot(2,3,1); plt.imshow(rgb); plt.title("Original Image"); plt.axis("off")
plt.subplot(2,3,2); plt.imshow(negative, cmap = "gray"); plt.title("Negative Image"); plt.axis("off")
plt.subplot(2,3,3); plt.imshow(flip); plt.title("Flipped Image"); plt.axis('off')
plt.subplot(2,3,4); plt.imshow(threshold, cmap = "gray"); plt.title("Threshold Image"); plt.axis("off")
plt.subplot(2,3,5); plt.imshow(contrast, cmap = "gray"); plt.title("Contrast Stretching"); plt.axis('off')
plt.tight_layout()
plt.show()