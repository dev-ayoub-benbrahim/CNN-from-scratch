import numpy as np
import matplotlib.pyplot as plt

def convolve2d(image, kernel, padding=0, stride=1):
    
    #get dimension
    H, W = image.shape
    KH, KW = kernel.shape

    if padding > 0:
        image = np.pad(image, pad_width = padding, mode ="constant")

    #output dimensions
    out_H = (H + 2*padding - KH) // stride + 1
    out_W = (W + 2*padding - KW) // stride + 1

    #Initialize output feature map
    output = np.zeros((out_H, out_W))

    #Slide Kernel across image
    #Nested loops: for each valid position compute dot product 
    for i in range(out_H):
        for j in range(out_W):
            #Calulate starting position in image
            start_i = i * stride
            start_j = j * stride

            #Extract the image path 
            image_patch = image[start_i:start_i+KH, start_j: start_j+KW]

            #Element-wise multiply and sum
            output[i, j] = np.sum(image_patch * kernel)
    
    return output

def visualize_convolution(image, kernel,title="Convolution"):
    #Apply convolution
    feature_map = convolve2d(image, kernel, padding=1)

    #Plot
    fig, axes = plt.subplots(1, 3, figsize=(15,5))

    #original image
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title('Input Image')
    axes[0].axis("off")

    #kernel
    axes[1].imshow(kernel, cmap='gray')
    axes[1].set_title(f'kernel/Filter\n{kernel}')
    axes[1].axis("off")

    #feature map
    axes[2].imshow(feature_map, cmap='gray')
    axes[2].set_title('Feature Map (Output)')
    axes[2].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(f'{title.replace(" ", "_").lower()}.png')
    print(f"Saved visualization: {title.replace(' ', '_').lower()}.png")

if __name__ == "__main__":
    print("Testing 2D Convolution\n" + "="*50)
    
    # Create a simple test image (7×7)
    image = np.array([
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 255, 0, 0, 0],
        [0, 0, 0, 255, 0, 0, 0],
        [0, 0, 0, 255, 0, 0, 0],
        [0, 0, 0, 255, 0, 0, 0],
        [0, 0, 0, 255, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0],
    ])
    
    print("Input image (vertical line):")
    print(image)
    print()
    
    # Vertical edge detector
    vertical_kernel = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]
    ])
    
    # Horizontal edge detector
    horizontal_kernel = np.array([
        [-1, -1, -1],
        [ 0,  0,  0],
        [ 1,  1,  1]
    ])
    
    # Test vertical detector
    print("Applying vertical edge detector:")
    vertical_output = convolve2d(image, vertical_kernel, padding=1)
    print(vertical_output)
    print()
    
    # Test horizontal detector
    print("Applying horizontal edge detector:")
    horizontal_output = convolve2d(image, horizontal_kernel, padding=1)
    print(horizontal_output)
    print()
    
    # Visualize
    visualize_convolution(image, vertical_kernel, "Vertical Edge Detection")
    visualize_convolution(image, horizontal_kernel, "Horizontal Edge Detection")
    
    print("\n Convolution working!")
    print("Check the saved images to see the filters in action!")