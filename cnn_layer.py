import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv2D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        # Args:
        #     in_channels: Number of input channels (e.g., 1 for grayscale, 3 for RGB)
        #     out_channels: Number of filters (how many patterns to detect)
        #     kernel_size: Size of filter (e.g., 3 for 3×3)
        #     stride: Step size
        #     padding: Padding size
        super().__init__ ()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, kernel_size, kernel_size)
        )

        self.bias = nn.Parameter(torch.randn(out_channels))

    def forward(self, x):
        # input shape: (batch, in_channels, H, W)
        return F.conv2d(x, self.weight, self.bias,
                        stride=self.stride, padding=self.padding)
    
class MaxPool2D(nn.Module):
    def __init__(self, kernel_size=2, stride=2):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        return F.max_pool2d(x, kernel_size=self.kernel_size,stride=self.stride )
    
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = Conv2D(in_channels=1, out_channels=32, kernel_size=3, padding=1)

        self.conv2 = Conv2D(in_channels=32, out_channels=64, kernel_size=3, padding=1)

        self.pool = MaxPool2D(kernel_size=2, stride=2)

        self.fc1 =nn.Linear(64*7*7, 128)
        self.fc2 = nn.Linear(128, 10)

        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.conv1(x)
        x= F.relu(x)
        x = self.pool(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool(x)

        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        
        x= self.fc1(x)
        x= F.relu(x)
        x= self.dropout(x)
        x = self.fc2(x)

        return x

if __name__ == "__main__":
    print("Testing CNN Architecture\n" + "="*60)
    
    # Create model
    model = SimpleCNN()
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}\n")
    
    # Test with random input 
    batch_size = 4
    x = torch.randn(batch_size, 1, 28, 28)  # (batch, channels, height, width)
    
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    output = model(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected: ({batch_size}, 10)\n")
    
    # Check shape
    assert output.shape == (batch_size, 10), "Output shape incorrect!"
    
    print("Architecture breakdown:")
    print("-" * 60)
    
    # Trace shapes through network
    x_test = torch.randn(1, 1, 28, 28)
    print(f"Input:         {x_test.shape}")
    
    x_test = model.conv1(x_test)
    print(f"After conv1:   {x_test.shape}")
    x_test = F.relu(x_test)
    x_test = model.pool(x_test)
    print(f"After pool1:   {x_test.shape}")
    
    x_test = model.conv2(x_test)
    print(f"After conv2:   {x_test.shape}")
    x_test = F.relu(x_test)
    x_test = model.pool(x_test)
    print(f"After pool2:   {x_test.shape}")
    
    x_test = x_test.view(1, -1)
    print(f"After flatten: {x_test.shape}")
    
    x_test = model.fc1(x_test)
    print(f"After fc1:     {x_test.shape}")
    
    x_test = model.fc2(x_test)
    print(f"Final output:  {x_test.shape}")
    
    print("\n CNN Architecture working!")
