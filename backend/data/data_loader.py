"""
Data Loader - Handles loading and basic validation of datasets
"""

import pandas as pd
import numpy as np
import os
from typing import Optional, Tuple, Dict, List

class DataLoader:
    """
    Load and validate data for the Action-Inaction Intelligence System
    """
    
    def __init__(self, data_dir: str = "./data"):
        self.data_dir = data_dir
        self.raw_dir = os.path.join(data_dir, "raw")
        self.processed_dir = os.path.join(data_dir, "processed")
        
        # Create directories if they don't exist
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
        
        self.required_columns = [
            'user_id', 'session_id', 'timestamp', 'action', 
            'page', 'step_number', 'time_spent', 'outcome'
        ]
        
    def load_raw_data(self, filename: str = "user_sessions.csv") -> pd.DataFrame:
        """Load raw data from CSV"""
        filepath = os.path.join(self.raw_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Raw data not found at {filepath}. Run synthetic_data_generator.py first.")
        
        df = pd.read_csv(filepath, parse_dates=['timestamp'])
        print(f"✅ Loaded raw data: {len(df):,} rows, {df['session_id'].nunique():,} sessions")
        
        return df
    
    def load_processed_data(self, filename: str = "processed_sessions.csv") -> pd.DataFrame:
        """Load processed data from CSV"""
        filepath = os.path.join(self.processed_dir, filename)
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Processed data not found at {filepath}")
        
        df = pd.read_csv(filepath)
        print(f"✅ Loaded processed data: {len(df):,} rows")
        
        return df
    
    def validate_data(self, df: pd.DataFrame) -> Dict[str, bool]:
        """
        Validate that data meets required format
        
        Returns:
            Dictionary with validation results
        """
        validation_results = {}
        
        # Check required columns
        missing_cols = set(self.required_columns) - set(df.columns)
        validation_results['has_required_columns'] = len(missing_cols) == 0
        if missing_cols:
            print(f"⚠️ Missing columns: {missing_cols}")
        
        # Check for null values
        null_counts = df[self.required_columns].isnull().sum()
        validation_results['no_null_values'] = (null_counts == 0).all()
        if null_counts.sum() > 0:
            print(f"⚠️ Null values found: {null_counts[null_counts > 0].to_dict()}")
        
        # Check data types
        validation_results['timestamp_is_datetime'] = pd.api.types.is_datetime64_any_dtype(df['timestamp'])
        
        # Check outcome values
        valid_outcomes = ['completed', 'inactive']
        validation_results['valid_outcomes'] = df['outcome'].isin(valid_outcomes).all()
        
        # Check for duplicate sessions
        validation_results['no_duplicate_sessions'] = df['session_id'].nunique() == len(df.groupby('session_id'))
        
        # Check session continuity (step numbers should be sequential)
        session_issues = 0
        for session_id, group in df.groupby('session_id'):
            steps = group['step_number'].values
            if len(steps) > 1 and not all(steps[i] <= steps[i+1] for i in range(len(steps)-1)):
                session_issues += 1
        
        validation_results['sequential_steps'] = session_issues == 0
        if session_issues > 0:
            print(f"⚠️ {session_issues} sessions have non-sequential steps")
        
        return validation_results
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """Generate comprehensive data summary"""
        summary = {
            'total_rows': len(df),
            'total_sessions': df['session_id'].nunique(),
            'total_users': df['user_id'].nunique(),
            'completion_rate': (df['outcome'] == 'completed').mean(),
            'avg_session_duration': None,
            'avg_steps_per_session': None,
            'inaction_reasons': None,
            'device_distribution': None,
            'browser_distribution': None
        }
        
        # Session-level aggregates
        session_agg = df.groupby('session_id').agg({
            'timestamp': ['min', 'max'],
            'step_number': 'max',
            'outcome': 'first'
        }).reset_index()
        
        session_agg['duration'] = (session_agg[('timestamp', 'max')] - session_agg[('timestamp', 'min')]).dt.total_seconds()
        summary['avg_session_duration'] = session_agg['duration'].mean()
        summary['avg_steps_per_session'] = session_agg[('step_number', 'max')].mean()
        
        # Inaction reasons
        if 'inaction_reason' in df.columns:
            inactive_df = df[df['outcome'] == 'inactive'].drop_duplicates('session_id')
            summary['inaction_reasons'] = inactive_df['inaction_reason'].value_counts().to_dict()
        
        # Device distribution
        if 'device_type' in df.columns:
            summary['device_distribution'] = df['device_type'].value_counts().to_dict()
        
        # Browser distribution
        if 'browser' in df.columns:
            summary['browser_distribution'] = df['browser'].value_counts().to_dict()
        
        return summary
    
    def split_by_time(self, df: pd.DataFrame, train_ratio: float = 0.7, 
                      val_ratio: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data chronologically (time-based split for time series)
        """
        # Sort by timestamp
        df_sorted = df.sort_values('timestamp')
        
        # Get unique timestamps
        unique_times = df_sorted['timestamp'].unique()
        n = len(unique_times)
        
        train_idx = int(n * train_ratio)
        val_idx = int(n * (train_ratio + val_ratio))
        
        train_times = unique_times[:train_idx]
        val_times = unique_times[train_idx:val_idx]
        test_times = unique_times[val_idx:]
        
        train_df = df_sorted[df_sorted['timestamp'].isin(train_times)]
        val_df = df_sorted[df_sorted['timestamp'].isin(val_times)]
        test_df = df_sorted[df_sorted['timestamp'].isin(test_times)]
        
        print(f"📊 Time-based split:")
        print(f"   Train: {len(train_df):,} rows ({train_df['session_id'].nunique():,} sessions)")
        print(f"   Validation: {len(val_df):,} rows ({val_df['session_id'].nunique():,} sessions)")
        print(f"   Test: {len(test_df):,} rows ({test_df['session_id'].nunique():,} sessions)")
        
        return train_df, val_df, test_df


# Test the DataLoader
if __name__ == "__main__":
    loader = DataLoader()
    
    # Try to load data
    try:
        df = loader.load_raw_data()
        
        # Validate
        validation = loader.validate_data(df)
        print("\n📋 Validation Results:")
        for key, value in validation.items():
            status = "✅" if value else "❌"
            print(f"   {status} {key}: {value}")
        
        # Get summary
        summary = loader.get_data_summary(df)
        print("\n📊 Data Summary:")
        for key, value in summary.items():
            if value is not None:
                print(f"   {key}: {value}")
        
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("Run synthetic_data_generator.py first to generate data.")