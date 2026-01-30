# 🧠 CIFAR-10 Image Classification System 🧠

## 🚀 VERSION EN FRANÇAIS 🚀:

Ce projet implémente un système de classification d’images en Python utilisant un réseau de neurones convolutionnel (CNN) simple entraîné sur le dataset CIFAR-10.

### Approche technique :

 - Réseau CNN avec Convolution, Batch Normalization, ReLU et MaxPooling
 - Data augmentation avec RandomAffine et ColorJitter
 - Optimisation avec Adam et CrossEntropyLoss
 - Scheduler du learning rate (ReduceLROnPlateau)
 - Sauvegarde automatique du meilleur modèle

### Principales bibliothèques utilisées :

PyTorch, Torchvision, NumPy, Scikit-learn, TensorBoard, Matplotlib

### Résultat :

 - Accuracy de validation : 82.5%
 - Graphiques Loss et Accuracy pendant l’entraînement et la validation
 - Matrice de confusion pour analyser les classes les plus souvent confondues
 - Un modèle CNN capable de classifier efficacement les images CIFAR-10

## 🚀 ENGLISH VERSION 🚀:

This project implements an image classification system in Python using a simple Convolutional Neural Network (CNN) trained on the CIFAR-10 dataset.

### Technical approach:

 - CNN architecture with Convolution, Batch Normalization, ReLU and MaxPooling
 - Data augmentation using RandomAffine and ColorJitter
 - Optimization with Adam and CrossEntropyLoss
 - Learning rate scheduling using ReduceLROnPlateau
 - Automatic best model checkpoint saving

### Main libraries used:

PyTorch, Torchvision, NumPy, Scikit-learn, TensorBoard, Matplotlib

### Result:

 - Validation Accuracy: 82.5%
 - Loss and Accuracy graphs during training and validation
 - Confusion Matrix visualization to analyze commonly misclassified classes
 - A CNN model capable of accurately classifying CIFAR-10 images
