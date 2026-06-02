"""
Sequence Model - LSTM for predicting expected next action
If actual != predicted -> inaction signal
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Tuple, Dict, List
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class ActionSequenceDataset(Dataset):
    """PyTorch Dataset for action sequences"""
    
    def __init__(self, sequences: np.ndarray, labels: np.ndarray):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels)
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


class SequencePredictorLSTM(nn.Module):
    """
    LSTM model for predicting next action in user sequence
    """
    
    def __init__(self, input_size: int, hidden_size: int = 128, 
                 num_layers: int = 2, output_size: int = 10, 
                 dropout: float = 0.3):
        super(SequencePredictorLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers, 
            batch_first=True, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        
    def forward(self, x):
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        
        # LSTM forward pass
        out, _ = self.lstm(x, (h0, c0))
        
        # Take last timestep output
        out = out[:, -1, :]
        out = self.dropout(out)
        out = self.fc(out)
        
        return out


class SequenceModelTrainer:
    """
    Trainer for sequence prediction model
    """
    
    def __init__(self, model: nn.Module, learning_rate: float = 0.001):
        self.model = model
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        self.train_losses = []
        self.val_losses = []
        self.val_accuracies = []
        
    def train_epoch(self, dataloader: DataLoader) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        for sequences, labels in dataloader:
            sequences = sequences.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            outputs = self.model(sequences)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def evaluate(self, dataloader: DataLoader) -> Tuple[float, float]:
        """Evaluate model performance"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for sequences, labels in dataloader:
                sequences = sequences.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(sequences)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        accuracy = 100 * correct / total
        return total_loss / len(dataloader), accuracy
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              epochs: int = 30, verbose: bool = True):
        """Train the model for multiple epochs"""
        
        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            val_loss, val_acc = self.evaluate(val_loader)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)
            
            if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch:2d}/{epochs}: Train Loss={train_loss:.4f}, "
                      f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%")
        
        return self.val_accuracies[-1] if self.val_accuracies else 0


class ActionSequencePreprocessor:
    """
    Preprocesses action sequences for LSTM model
    """
    
    def __init__(self, max_sequence_length: int = 8):
        self.max_sequence_length = max_sequence_length
        self.action_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.is_fitted = False
        
    def prepare_sequences(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequences and labels from session data
        
        Returns:
            X: Sequences of actions with features
            y: Next action labels
        """
        sequences = []
        labels = []
        
        # Encode actions
        df['action_encoded'] = self.action_encoder.fit_transform(df['action'])
        self.is_fitted = True
        
        # Group by session
        for session_id, group in df.groupby('session_id'):
            actions = group['action_encoded'].values
            time_spent = group['time_spent'].values
            hesitation = group['hesitation_score'].values if 'hesitation_score' in group.columns else np.zeros(len(actions))
            
            # Create sliding windows
            for i in range(len(actions) - 1):
                # Sequence of past actions
                start_idx = max(0, i - self.max_sequence_length + 1)
                seq_actions = actions[start_idx:i+1]
                seq_times = time_spent[start_idx:i+1]
                seq_hesitation = hesitation[start_idx:i+1]
                
                # Pad sequence if needed
                if len(seq_actions) < self.max_sequence_length:
                    pad_len = self.max_sequence_length - len(seq_actions)
                    seq_actions = np.pad(seq_actions, (pad_len, 0), mode='constant', constant_values=-1)
                    seq_times = np.pad(seq_times, (pad_len, 0), mode='constant', constant_values=0)
                    seq_hesitation = np.pad(seq_hesitation, (pad_len, 0), mode='constant', constant_values=0)
                
                # Create feature vectors: [action_norm, time_norm, hesitation]
                seq_features = []
                for act, t, h in zip(seq_actions, seq_times, seq_hesitation):
                    if act == -1:  # Padding
                        seq_features.append([-1, 0, 0])
                    else:
                        seq_features.append([
                            act / len(self.action_encoder.classes_),
                            min(t / 60, 1.0),  # Normalize time to [0,1]
                            h
                        ])
                
                sequences.append(seq_features)
                labels.append(actions[i+1])
        
        return np.array(sequences), np.array(labels)
    
    def get_feature_dim(self) -> int:
        """Return feature dimension (3: action, time, hesitation)"""
        return 3
    
    def get_num_classes(self) -> int:
        """Return number of action classes"""
        return len(self.action_encoder.classes_) if self.is_fitted else 0


def train_sequence_model():
    """Train and save the sequence prediction model"""
    print("\n" + "="*60)
    print("SEQUENCE MODEL TRAINING (LSTM)")
    print("="*60)
    
    # Load processed data
    df = pd.read_csv("./data/processed/processed_sessions.csv")
    print(f"\n📂 Loaded {len(df):,} rows from {df['session_id'].nunique():,} sessions")
    
    # Preprocess sequences
    print("\n🔧 Preparing sequences...")
    preprocessor = ActionSequencePreprocessor(max_sequence_length=8)
    X, y = preprocessor.prepare_sequences(df)
    print(f"   Created {len(X):,} sequences")
    print(f"   Feature dimension: {preprocessor.get_feature_dim()}")
    print(f"   Number of action classes: {preprocessor.get_num_classes()}")
    
    # Create dataset and dataloader
    dataset = ActionSequenceDataset(X, y)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64)
    
    print(f"\n📊 Training split: {train_size:,} sequences")
    print(f"   Validation split: {val_size:,} sequences")
    
    # Initialize model
    input_size = preprocessor.get_feature_dim()
    output_size = preprocessor.get_num_classes()
    model = SequencePredictorLSTM(
        input_size=input_size, 
        hidden_size=64, 
        num_layers=2, 
        output_size=output_size,
        dropout=0.3
    )
    
    print(f"\n🧠 Model Architecture:")
    print(f"   Input size: {input_size}")
    print(f"   Hidden size: 64")
    print(f"   LSTM layers: 2")
    print(f"   Output classes: {output_size}")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Train
    print("\n🚀 Training started...")
    trainer = SequenceModelTrainer(model, learning_rate=0.001)
    final_accuracy = trainer.train(train_loader, val_loader, epochs=30, verbose=True)
    
    # Save model and preprocessor
    os.makedirs("./models/saved_models", exist_ok=True)
    torch.save(model.state_dict(), "./models/saved_models/sequence_model.pth")
    joblib.dump(preprocessor.action_encoder, "./models/saved_models/action_encoder.pkl")
    joblib.dump(preprocessor, "./models/saved_models/sequence_preprocessor.pkl")
    
    print(f"\n✅ Sequence model saved!")
    print(f"   Final validation accuracy: {final_accuracy:.2f}%")
    print(f"   Model path: ./models/saved_models/sequence_model.pth")
    
    return model, preprocessor


if __name__ == "__main__":
    train_sequence_model()