import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image in grayscale
image = cv2.imread("flower1.jpg", 0)

# a. FFI
f = np.fft.fft2(image)
fshift = np.fft.fftshift(f)

# Magnitude spectrum
magnitude = 20 * np.log(np.abs(fshift)+1)

rows, cols = image.shape
crow, ccol = rows // 2, cols // 2
radius = 30

# b. Low-pass mask
low_mask = np.zeros((rows, cols), np.uint8)
cv2.circle(low_mask, (ccol, crow), radius, 1, -1)
low_freq = fshift * low_mask

# c. IFFT for low-pass output
low_image = np.abs(np.fft.ifft2(np.fft.ifftshift(low_freq)))
low_image = cv2.normalize(low_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# High-pass mask
high_mask = np.ones((rows, cols), np.uint8)
cv2.circle(high_mask, (ccol, crow), radius, 0, -1)

high_freq = fshift * high_mask

# IFFT for high-pass output
high_image = np.abs(np.fft.ifft2(np.fft.ifftshift(high_freq)))
high_image = cv2.normalize(high_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

# Display
results = [image, magnitude, low_mask, low_image, high_mask, high_image]
titles = ['Original Image', 'FFT Spectrum', 'Low-pass Mask', 'Low-pass Output', 'High-pass Mask', 'High-pass Output']

plt.figure(figsize = (12, 8))
for i in range(6):
    plt.subplot(2, 3, i+1)
    plt.imshow(results[i], cmap='gray')
    plt.title(titles[i])
    plt.axis('off')
plt.tight_layout()
plt.show()