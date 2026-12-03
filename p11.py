import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
image = cv2.imread("flower1.jpg", 0)

# Convert to binary
_, binary_image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

# Create structuring element
kernel = np.ones((5, 5), np.uint8)

# Erosion
erosion = cv2.erode(binary_image, kernel, iterations=1)

# Dilation
dilation = cv2.dilate (binary_image, kernel, iterations=1)

# Display
plt.figure(figsize=(11,4))
plt.subplot(1,3,1)
plt.imshow(binary_image, cmap='gray')
plt.title('Original Binary Image')
plt.axis('off')

plt.subplot(1,3,2)
plt.imshow(erosion, cmap='gray')
plt.title('Erosion')
plt.axis('off')

plt.subplot(1,3,3)
plt.imshow(dilation, cmap='gray')
plt.title('Dilation')
plt.axis('off')

plt.tight_layout()
plt.show()
