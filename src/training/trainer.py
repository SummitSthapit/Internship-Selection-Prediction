def train_model(model,X_train_scaled, y_train):
    model.fit(X_train_scaled, y_train)
    return model