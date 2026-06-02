"""
Session Builder - Converts raw event logs into structured sessions
with engineered features for ML models
"""

import pandas as pd
import numpy as np
import os
import sys
from datetime import timedelta
from typing import Dict, List, Tuple

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class SessionBuilder:
    """
    Builds structured sessions from raw event logs
    Handles incomplete sessions, timeouts, and session boundaries
    """
    
    def __init__(self, session_timeout_seconds: int = 1800):
        """
        Args:
            session_timeout_seconds: Inactivity threshold for new session (default 30 min)
        """
        self.session_timeout = session_timeout_seconds
        
    def build_sessions(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Build sessions from raw event logs
        
        Args:
            df: Raw events DataFrame with columns:
                user_id, timestamp, action, page, ...
        
        Returns:
            DataFrame with session_id assigned to each event
        """
        # Make a copy to avoid modifying original
        df = df.copy()
        
        # Sort by user and timestamp
        df = df.sort_values(['user_id', 'timestamp']).reset_index(drop=True)
        
        # Initialize session tracking
        session_ids = []
        current_session = 0
        last_timestamp = None
        last_user = None
        
        for idx, row in df.iterrows():
            user = row['user_id']
            timestamp = row['timestamp']
            
            # Check if new session needed
            if (last_user != user or 
                last_timestamp is None or 
                (timestamp - last_timestamp).total_seconds() > self.session_timeout):
                current_session += 1
                session_id = f"{user}_{current_session}"
            
            session_ids.append(session_id)
            last_timestamp = timestamp
            last_user = user
        
        df['session_id'] = session_ids
        
        print(f"✅ Built {df['session_id'].nunique()} sessions from {df['user_id'].nunique()} users")
        
        return df
    
    def add_session_metadata(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add session-level metadata"""
        df = df.copy()
        
        # Session start and end times
        session_stats = df.groupby('session_id').agg({
            'timestamp': ['min', 'max'],
            'step_number': 'max',
            'outcome': 'first'
        }).reset_index()
        
        session_stats.columns = ['session_id', 'session_start', 'session_end', 
                                 'max_step', 'session_outcome']
        
        # Calculate session duration
        session_stats['session_duration'] = (
            session_stats['session_end'] - session_stats['session_start']
        ).dt.total_seconds()
        
        # Merge back
        df = df.merge(session_stats, on='session_id', how='left')
        
        return df


class FeatureExtractor:
    """
    Extracts behavioral features from sessions
    """
    
    def __init__(self):
        self.feature_columns = []
        
    def extract_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract all behavioral features"""
        
        features_df = df.copy()
        
        # 1. Time-based features
        features_df = self._extract_time_features(features_df)
        
        # 2. Navigation features
        features_df = self._extract_navigation_features(features_df)
        
        # 3. Engagement features
        features_df = self._extract_engagement_features(features_df)
        
        # 4. Inaction indicators
        features_df = self._extract_inaction_indicators(features_df)
        
        # 5. Session-level aggregates
        features_df = self._add_session_aggregates(features_df)
        
        print(f"✅ Extracted {len([c for c in features_df.columns if c not in df.columns])} new features")
        
        return features_df
    
    def _extract_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract time-based behavioral features"""
        df = df.copy()
        
        # Time between actions (already calculated by generator, but recalc to be safe)
        df['time_gap'] = df.groupby('session_id')['timestamp'].diff().dt.total_seconds().fillna(0)
        
        # Average time per step in session
        df['avg_step_time'] = df.groupby('session_id')['time_spent'].transform('mean')
        
        # Time variance (inconsistency in pacing)
        df['time_variance'] = df.groupby('session_id')['time_spent'].transform('var').fillna(0)
        
        # Time since session start
        df['time_since_start'] = df.groupby('session_id')['timestamp'].transform(
            lambda x: (x - x.min()).dt.total_seconds()
        )
        
        # Time to next action (forward fill)
        df['time_to_next'] = df.groupby('session_id')['timestamp'].transform(
            lambda x: x.shift(-1) - x
        ).dt.total_seconds().fillna(0)
        
        # Cumulative time spent
        df['cumulative_time'] = df.groupby('session_id')['time_spent'].transform('cumsum')
        
        return df
    
    def _extract_navigation_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract navigation pattern features"""
        df = df.copy()
        
        # Step progression (normalized)
        df['step_progress'] = df.groupby('session_id')['step_number'].transform(
            lambda x: x / x.max()
        )
        
        # Backtracking count (how many times user went back)
        df['backtrack_count'] = df.groupby('session_id')['is_repeated_step'].transform('cumsum')
        
        # Forward progress (1 if step increased, 0 otherwise)
        df['forward_progress'] = (
            df.groupby('session_id')['step_number'].diff().fillna(1) > 0
        ).astype(int)
        
        # Path complexity (unique steps / total steps)
        df['path_complexity'] = df.groupby('session_id')['step_number'].transform(
            lambda x: x.nunique() / len(x)
        )
        
        # Step repetition rate
        df['repetition_rate'] = df.groupby('session_id')['is_repeated_step'].transform('mean')
        
        return df
    
    def _extract_engagement_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract user engagement features"""
        df = df.copy()
        
        # Action diversity (number of unique action types)
        df['action_diversity'] = df.groupby('session_id')['action'].transform('nunique')
        
        # Scroll engagement (normalized)
        if 'scroll_depth' in df.columns:
            df['scroll_engagement'] = df['scroll_depth'] / 100
        else:
            df['scroll_engagement'] = 0.5
        
        # Form interaction (if user typed anything)
        df['has_form_interaction'] = (df['action'] == 'input').astype(int)
        
        # Click through rate
        df['is_click'] = (df['action'] == 'click').astype(int)
        df['click_rate'] = df.groupby('session_id')['is_click'].transform('mean')
        
        # Cumulative engagement score
        df['engagement_score'] = (
            df['scroll_engagement'] * 0.3 +
            df['has_form_interaction'] * 0.4 +
            (df['time_spent'] / (df['time_spent'].max() + 1)) * 0.3
        )
        
        return df
    
    def _extract_inaction_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract indicators of potential inaction"""
        df = df.copy()
        
        # Long hesitation flag (time gap > 30 seconds)
        df['long_hesitation'] = (df['time_gap'] > 30).astype(int)
        
        # Very long hesitation (> 2 minutes)
        df['very_long_hesitation'] = (df['time_gap'] > 120).astype(int)
        
        # Drop-off risk score (higher = more likely to drop)
        df['drop_risk'] = (
            df['long_hesitation'] * 0.4 +
            (1 - df['step_progress']) * 0.3 +
            (1 - df['engagement_score']) * 0.3
        )
        
        # Stalled flag (no progress for > 2 steps)
        df['stalled'] = (
            df.groupby('session_id')['forward_progress'].transform(
                lambda x: (x == 0).rolling(3, min_periods=1).sum() >= 2
            ).astype(int)
        )
        
        # Exit intent (high time spent on last action)
        df['is_last_action'] = df.groupby('session_id').cumcount(ascending=False) == 0
        df['exit_intent'] = ((df['is_last_action']) & (df['time_spent'] > 60)).astype(int)
        
        return df
    
    def _add_session_aggregates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add session-level aggregate features"""
        df = df.copy()
        
        # Session-level aggregates (these will be the same for all rows in a session)
        session_agg = df.groupby('session_id').agg({
            'time_spent': ['sum', 'mean', 'std'],
            'time_gap': ['mean', 'max'],
            'step_number': 'max',
            'hesitation_score': 'sum',
            'long_hesitation': 'sum',
            'backtrack_count': 'max',
            'engagement_score': 'mean',
            'drop_risk': 'max'
        }).reset_index()
        
        # Flatten column names
        session_agg.columns = ['session_id'] + [f'session_{col[0]}_{col[1]}' if col[1] else col[0] 
                                                   for col in session_agg.columns[1:]]
        
        # Merge back
        df = df.merge(session_agg, on='session_id', how='left')
        
        return df


def preprocess_pipeline():
    """
    Complete preprocessing pipeline
    """
    print("="*60)
    print("PREPROCESSING PIPELINE")
    print("="*60)
    
    # Create processed directory
    os.makedirs("./data/processed", exist_ok=True)
    
    # Step 1: Load raw data
    print("\n📂 Step 1: Loading raw data...")
    raw_df = pd.read_csv("./data/raw/user_sessions.csv", parse_dates=['timestamp'])
    print(f"   Loaded {len(raw_df):,} rows")
    
    # Step 2: Build sessions
    print("\n🔧 Step 2: Building sessions...")
    session_builder = SessionBuilder()
    session_df = session_builder.build_sessions(raw_df)
    session_df = session_builder.add_session_metadata(session_df)
    
    # Step 3: Extract features
    print("\n📊 Step 3: Extracting features...")
    feature_extractor = FeatureExtractor()
    final_df = feature_extractor.extract_all_features(session_df)
    
    # Step 4: Handle missing values
    print("\n🧹 Step 4: Cleaning data...")
    initial_rows = len(final_df)
    final_df = final_df.fillna(0)
    final_df = final_df.replace([np.inf, -np.inf], 0)
    print(f"   Cleaned {initial_rows} rows")
    
    # Step 5: Save processed data
    print("\n💾 Step 5: Saving processed data...")
    output_path = "./data/processed/processed_sessions.csv"
    final_df.to_csv(output_path, index=False)
    print(f"   Saved to {output_path}")
    
    # Step 6: Display summary
    print("\n" + "="*60)
    print("PROCESSING SUMMARY")
    print("="*60)
    print(f"   Total rows: {len(final_df):,}")
    print(f"   Total sessions: {final_df['session_id'].nunique():,}")
    print(f"   Total users: {final_df['user_id'].nunique():,}")
    print(f"   Total features: {len(final_df.columns)}")
    print(f"   Completion rate: {(final_df['outcome'] == 'completed').mean():.2%}")
    
    # Show feature list
    print("\n📋 Available Features:")
    feature_cols = [c for c in final_df.columns if c not in ['user_id', 'session_id', 'timestamp', 'outcome', 'inaction_reason']]
    for i, col in enumerate(feature_cols[:15]):  # Show first 15
        print(f"   {i+1}. {col}")
    if len(feature_cols) > 15:
        print(f"   ... and {len(feature_cols) - 15} more")
    
    return final_df


if __name__ == "__main__":
    processed_df = preprocess_pipeline()
    
    print("\n✅ Preprocessing complete! Ready for model training.")
    print("\n📁 Next step: Run 'python -m models.train' to train the models")