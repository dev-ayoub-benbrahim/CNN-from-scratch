import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
import matplotlib.pyplot as plt
from cnn_layer import SimpleCNN

def train_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        #track accuracy
        _,predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct+= (predicted == labels).sum().item()
        total_loss+= loss.item()

        if batch_idx % 100 == 0:
            print(f"  Batch {batch_idx}/{len(dataloader)}, "
                  f"Loss: {loss.item():.4f}, "
                  f"Acc: {100.*correct/total:.2f}%")

    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total

    return avg_loss, accuracy

def test(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy




def visualize_predictions(model, dataloader, device, num_images=10):
    model.eval()
    
    images, labels = next(iter(dataloader))
    images, labels = images[:num_images], labels[:num_images]
    
    with torch.no_grad():
        outputs = model(images.to(device))
        _, predicted = torch.max(outputs, 1)
    
    # Plot
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()
    
    for i in range(num_images):
        ax = axes[i]
        img = images[i].squeeze().cpu().numpy()
        
        ax.imshow(img, cmap='gray')
        ax.set_title(f'True: {labels[i]}\nPred: {predicted[i].item()}',
                    color='green' if labels[i]==predicted[i] else 'red')
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig('predictions.png')
    print("Saved predictions visualization: predictions.png")


def plot_training_history(train_losses, train_accs, test_losses, test_accs):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    ax1.plot(train_losses, label='Train Loss')
    ax1.plot(test_losses, label='Test Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Test Loss')
    ax1.legend()
    ax1.grid(True)
    
    # Accuracy
    ax2.plot(train_accs, label='Train Accuracy')
    ax2.plot(test_accs, label='Test Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_title('Training and Test Accuracy')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    print("Saved training history: training_history.png")


if __name__ == "__main__":
    print("="*60)
    print("TRAINING CNN ON MNIST")
    print("="*60 + "\n")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Hyperparameters
    batch_size = 128
    learning_rate = 0.001
    num_epochs = 5
    
    # Data transforms
    transform = transforms.Compose([
        transforms.ToTensor(),  # Convert to tensor (0-1 range)
        transforms.Normalize((0.1307,), (0.3081,))  # Normalize (MNIST mean/std)
    ])
    
    # Load MNIST dataset
    print("Loading MNIST dataset...")
    train_dataset = datasets.MNIST(
        root='./data',
        train=True,
        transform=transform,
        download=True
    )
    
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,
        transform=transform,
        download=True
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}\n")
    
    # Create model
    print("Creating CNN model...")
    model = SimpleCNN().to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}\n")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training history
    train_losses = []
    train_accs = []
    test_losses = []
    test_accs = []
    
    # Training loop
    print(f"Training for {num_epochs} epochs...\n")
    
    best_test_acc = 0
    
    for epoch in range(num_epochs):
        print(f"Epoch {epoch+1}/{num_epochs}")
        print("-" * 60)
        
        start_time = time.time()
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Test
        test_loss, test_acc = test(model, test_loader, criterion, device)
        
        epoch_time = time.time() - start_time
        
        # Store history
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)
        
        print(f"\nEpoch Summary:")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"  Test Loss:  {test_loss:.4f}, Test Acc:  {test_acc:.2f}%")
        print(f"  Time: {epoch_time:.1f}s\n")
        
        # Save best model
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), 'cnn_mnist.pt')
            print(f"  Saved new best model! (Acc: {test_acc:.2f}%)\n")
    
    print("="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"\nBest Test Accuracy: {best_test_acc:.2f}%\n")
    
    # Visualizations
    print("Creating visualizations...")
    visualize_predictions(model, test_loader, device)
    plot_training_history(train_losses, train_accs, test_losses, test_accs)
    
    print("\n All done! Check the saved images and model.")