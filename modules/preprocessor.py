import json
import pandas as pd
import pickle
import torch

from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from torch.utils.data import random_split, DataLoader


class PreProcessor:
    """Data preprocessing.
    """
    def __init__(self, file_path: str, used_columns: list[str]):
        self._file_path = file_path
        self._used_columns = used_columns
    
    def _load(self) -> pd.DataFrame:
        """Load raw data from file.

        Returns:
            pd.DataFrame: Filtered data.
        """
        data = pd.read_csv(self._file_path)

        data.dropna()

        data = data[self._used_columns]

        return data
    
    def _standardize(self, data: pd.DataFrame) -> pd.DataFrame:
        """Standardize data using LabelEncoder and MinMaxScaler.

        Args:
            data (pd.DataFrame): Input data frame.
        
        Returns:
            pd.DataFrame: Standardized data frame.
        """
        label_encoders = {}
        for column in data.select_dtypes(include=["object"]).columns:
            le = LabelEncoder()
            data[column] = le.fit_transform(data[column])
            label_encoders[column] = le
        
        encoders_dict = {col: le.classes_.tolist() for col, le in label_encoders.items()}
        with open('label_encoders.json', 'w') as f:
            json.dump(encoders_dict, f)

        scaler = MinMaxScaler(feature_range=(-1, 1))
        with open('scaler.pkl', 'wb') as f:
            pickle.dump(scaler, f)

        data = scaler.fit_transform(data)
    
        return data

    def pre_processing(self) -> tuple[DataLoader, DataLoader]:
        """Pre-processing the data and return as a list.
        
        Returns:
            tuple[DataLoader, DataLoader]: Pre-processed data loaders for training and validation.
        """
        filtered_data = self._load()

        normalized_data = self._standardize(filtered_data)

        X_tensor = torch.FloatTensor(normalized_data)

        train_size = int(0.7 * len(X_tensor))
        val_size = len(X_tensor) - train_size
        train_dataset, val_dataset = random_split(X_tensor, [train_size, val_size])

        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

        return train_loader, val_loader