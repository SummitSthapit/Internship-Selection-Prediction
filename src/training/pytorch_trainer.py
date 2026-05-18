import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import (DataLoader, TensorDataset)

from configs.config import (batch_size, num_epochs, learning_rate)

def train_neural_model(model, X_train_scaled, y_train):

    X_tensor = torch.FloatTensor(X_train_scaled)
    y_tensor = torch.FloatTensor(y_train.values).unsqueeze(1)

    dataset = TensorDataset(X_tensor, y_tensor)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    criterion = nn.BCELoss()

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    losses = []

    for epoch in range(num_epochs):
        epoch_loss = 0.0

        for X_batch, y_batch in loader:
            predictions = model(X_batch)

            loss = criterion(predictions, y_batch)

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            epoch_loss += loss.item()

        losses.append(epoch_loss / len(loader))

        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")

    return model, losses


