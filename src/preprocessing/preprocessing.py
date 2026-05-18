from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (LabelEncoder, StandardScaler)
from configs.config import (test_size, random_state)


def preprocess_data(df):
    
    df= df.drop("student_id", axis=1)

    encoder = LabelEncoder()

    for column in df.select_dtypes(include=["object"]):
        df[column] = encoder.fit_transform(df[column])

    X = df.drop("selected", axis=1)
    y = df["selected"]

    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return(
        X_train_scaled, 
        X_test_scaled, 
        y_train, 
        y_test,
        X.columns,
        scaler
    )