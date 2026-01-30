import numpy as np
import torch
import torch.nn as nn
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, ToTensor, Resize
import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.tensorboard import SummaryWriter
import shutil
import matplotlib.pylab as plt
from torchvision.transforms.v2 import RandomAffine, ColorJitter
import os

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = self.create_conv(in_channels = 3, out_channels = 16)
        self.conv2 = self.create_conv(in_channels = 16, out_channels = 32)
        self.conv3 = self.create_conv(in_channels = 32, out_channels = 64)
 
        self.fc1 = nn.Sequential(
            nn.Dropout(p = 0.25),
            nn.Linear(64*4*4, 512),
            nn.ReLU()
        )
        self.fc2 = nn.Linear(512, num_classes)
    
    def create_conv(self, in_channels, out_channels, kernel_size = 3):
        return nn.Sequential(
            nn.Conv2d(in_channels = in_channels, out_channels = out_channels, kernel_size = kernel_size, padding= 1),
            nn.BatchNorm2d(num_features = out_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2)
        )
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.shape[0], -1)
        x = self.fc1(x)
        x = self.fc2(x)
        return x

def plot_confusion_matrix(writer, cm, class_names):
    figure = plt.figure(figsize=(20, 20))
    plt.imshow(cm, interpolation='nearest', cmap="PiYG")
    plt.title("Confusion matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)
    cm = np.around(cm.astype('float') / cm.sum(axis=1)[:, np.newaxis], decimals=2)

    threshold = cm.max() / 2.

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            plt.text(j, i, cm[i, j], horizontalalignment="center", color=color)

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    writer.add_figure('confusion_matrix', figure)

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transformer = Compose([
        Resize((32, 32)),
        RandomAffine(
            degrees=(-5,5),
            translate=(0.1, 0.1),
            scale=(0.9, 1.1),
            shear=5
        ),
        ColorJitter(
            brightness=0.1,
            contrast=0.2,
            saturation=0.2,
            hue=0.02
        ),
        ToTensor(),
    ])
    val_transformer = Compose([
        ToTensor(),
        Resize((32, 32)),
    ])

    train_dataset = CIFAR10(
        root = "./cifar",
        train = True,
        download = True,
        transform = train_transformer)
    
    val_dataset = CIFAR10(root = "./cifar",
                          train = False,
                          download = True,
                          transform = val_transformer)

    train_dataloader = DataLoader(
        dataset = train_dataset,
        batch_size = 128,
        shuffle = True,
        num_workers = 4,
        drop_last = True
    )
    val_dataloader = DataLoader(
        dataset = val_dataset,
        batch_size = 128,
        shuffle = False,
        num_workers = 4,
        drop_last = False
    )

    model = SimpleCNN()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)
    num_iter_per_epoch = len(train_dataloader)
    tb = "tensorboard"
    if os.path.isdir(tb):
        shutil.rmtree(tb)
    writer = SummaryWriter(tb)
    best_acc = 0.0
    final_acc = 0.0
    for epoch in range(50):
        model.train()
        progress_bar = tqdm.tqdm(train_dataloader, colour = "cyan")
        losses = []
        for iter, (images, labels) in enumerate(progress_bar):
            images = images.to(device)
            labels = labels.to(device)

            predict = model(images)
            loss_value = criterion(predict, labels)
            losses.append(loss_value.cpu().item())
            loss_avg = np.mean(losses)
            progress_bar.set_description("Epoch: {}/{}. Loss: {:0.4f}".format(
                epoch + 1,
                50,
                loss_avg
            ))
            writer.add_scalar(tag="Train/Loss", scalar_value=loss_avg,
                              global_step = num_iter_per_epoch * epoch + iter)

            optimizer.zero_grad()
            loss_value.backward()
            optimizer.step()

        model.eval()
        progress_bar = tqdm.tqdm(val_dataloader, colour="yellow")
        loss_list = []
        all_predictions = []
        all_labels = []

        for iter, (images, labels) in enumerate(progress_bar):
            images = images.to(device) 
            all_labels.extend(labels)
            labels = labels.to(device)  
            with torch.no_grad():  
                output = model(images)
            loss_value = criterion(output, labels)
            loss_list.append(loss_value.item())
            prediction = torch.argmax(output, dim=1)
            all_predictions.extend(prediction.cpu().numpy())
        accuracy = accuracy_score(all_labels, all_predictions)
        final_acc = accuracy
        loss_avg = np.mean(loss_list)
        print("Epoch: {}/{}. Average loss: {:0.4f}. Accuracy: {}".format(
            epoch+1,
            50,
            loss_avg,
            accuracy
        ))
        writer.add_scalar(tag="Val/Loss", scalar_value=loss_avg,
                          global_step=epoch)
        writer.add_scalar(tag="Val/Accuracy", scalar_value=accuracy,
                          global_step=epoch)

        checkpoint = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        }
        scheduler.step(accuracy)
        if accuracy > best_acc:
            best_acc = accuracy
            torch.save(checkpoint, "best_model.pth")
    
    model.eval()
    all_predictions = []
    all_labels = []
    for iter, (images, labels) in enumerate(val_dataloader):
        images = images.to(device) 
        all_labels.extend(labels)
        labels = labels.to(device)  
        with torch.no_grad():  
            output = model(images)
        prediction = torch.argmax(output, dim=1)
        all_predictions.extend(prediction.cpu().numpy())
    
    plot_confusion_matrix(
        writer=writer,
        cm=confusion_matrix(all_labels, all_predictions),
        class_names=val_dataset.classes
    )
    
    print("Best Accuracy: {}".format(best_acc))

if __name__ == '__main__':
    train()