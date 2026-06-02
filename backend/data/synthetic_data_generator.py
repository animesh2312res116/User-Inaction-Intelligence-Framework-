"""
Synthetic Dataset Generator for Action-Inaction Intelligence System
Creates realistic user session data with inaction patterns
"""

import pandas as pd
import numpy as np
import random
import os
from datetime import datetime, timedelta
from typing import List, Dict, Tuple, Optional

class UserSessionGenerator:
    """
    Generates synthetic user sessions with:
    - Successful completions
    - Drop-offs at various stages
    - Different inaction reasons
    """
    
    def __init__(self):
        # Define funnel stages for a typical SaaS onboarding
        self.funnel_stages = [
            "landing_page",
            "signup_form", 
            "email_verification",
            "profile_setup",
            "feature_tour",
            "dashboard"
        ]
        
        # Action types
        self.actions = ["view", "click", "scroll", "input", "submit", "timeout"]
        
        # Inaction reasons (target labels)
        self.inaction_reasons = {
            "none": "completed_successfully",
            "ui_friction": "UI elements confusing or hard to use",
            "cognitive_overload": "Too many options or information",
            "confusion": "Unclear next steps or instructions",
            "trust_issue": "Privacy or security concerns",
            "low_intent": "User was just browsing, not committed",
            "technical_glitch": "Page loading or error issues"
        }
        
        # Drop-off probabilities per stage
        self.dropoff_probs = {
            "landing_page": 0.05,
            "signup_form": 0.15,
            "email_verification": 0.25,
            "profile_setup": 0.20,
            "feature_tour": 0.15,
            "dashboard": 0.20
        }
        
        # Device types
        self.device_types = ["desktop", "mobile", "tablet"]
        
        # Browsers
        self.browsers = ["chrome", "firefox", "safari", "edge"]
        
    def generate_time_sequence(self, start_time: datetime, num_events: int, 
                               hesitation_pattern: str = "normal") -> List[datetime]:
        """Generate realistic timestamps with hesitation patterns"""
        timestamps = []
        current_time = start_time
        
        for i in range(num_events):
            if hesitation_pattern == "anxious":
                # Short, rapid actions then long pause
                if i < num_events - 1:
                    gap = random.uniform(1, 3)  # Quick actions
                else:
                    gap = random.uniform(30, 120)  # Long hesitation before drop
            elif hesitation_pattern == "confused":
                # Irregular patterns with back-and-forth
                gap = random.uniform(5, 45)
            elif hesitation_pattern == "distracted":
                # Long initial gap, then normal
                gap = random.uniform(20, 60) if i == 0 else random.uniform(2, 10)
            else:
                # Normal behavior
                gap = random.uniform(2, 15)
            
            current_time += timedelta(seconds=gap)
            timestamps.append(current_time)
        
        return timestamps
    
    def generate_session(self, user_id: int, session_id: str, 
                        completion_rate: float = 0.6) -> pd.DataFrame:
        """
        Generate a single user session
        
        Args:
            user_id: Unique user identifier
            session_id: Session identifier
            completion_rate: Probability of session completion
        
        Returns:
            DataFrame with session events
        """
        session_rows = []
        
        # Determine if session will complete or drop off
        will_complete = random.random() < completion_rate
        
        if will_complete:
            # Successful session - go through all stages
            max_stage = len(self.funnel_stages)
            inaction_reason = "none"
            outcome = "completed"
            hesitation_pattern = random.choice(["normal", "distracted"])
        else:
            # Drop-off session - stop at random stage
            drop_stage_idx = np.random.choice(
                len(self.funnel_stages),
                p=list(self.dropoff_probs.values())
            )
            max_stage = drop_stage_idx + 1  # +1 because we want to include the drop stage
            # Assign inaction reason based on stage
            inaction_reason = self._assign_inaction_reason(drop_stage_idx)
            outcome = "inactive"
            hesitation_pattern = random.choice(["normal", "confused", "anxious"])
        
        # Generate timestamps
        start_time = datetime.now() - timedelta(days=random.randint(0, 30), 
                                                 hours=random.randint(0, 23),
                                                 minutes=random.randint(0, 59))
        timestamps = self.generate_time_sequence(start_time, max_stage, hesitation_pattern)
        
        # Create events for each stage
        for stage_idx in range(max_stage):
            stage = self.funnel_stages[stage_idx]
            
            # Determine action type based on stage
            if stage_idx == 0:
                action = "view"
            elif stage in ["signup_form", "profile_setup"]:
                action = random.choice(["input", "click", "scroll"])
            elif stage == "email_verification":
                action = random.choice(["click", "submit"])
            else:
                action = random.choice(self.actions[:-1])  # Exclude timeout
            
            # Time spent on this stage
            if not will_complete and stage_idx == max_stage - 1:
                # Last action before drop-off takes longer
                time_spent = random.uniform(30, 180)
            else:
                time_spent = random.uniform(2, 30)
            
            # Add hesitation for confused users
            if hesitation_pattern == "confused" and stage_idx > 0:
                time_spent *= random.uniform(1.5, 3)
            elif hesitation_pattern == "anxious" and stage_idx == max_stage - 1:
                time_spent *= random.uniform(2, 4)
            
            # Generate scroll depth (increases with each step)
            scroll_depth = min(100, int((stage_idx + 1) / len(self.funnel_stages) * 100 + random.uniform(-10, 10)))
            scroll_depth = max(0, min(100, scroll_depth))
            
            session_rows.append({
                "user_id": user_id,
                "session_id": session_id,
                "timestamp": timestamps[stage_idx],
                "action": action,
                "page": stage,
                "step_number": stage_idx + 1,
                "time_spent": round(time_spent, 2),
                "scroll_depth": scroll_depth,
                "device_type": random.choice(self.device_types),
                "browser": random.choice(self.browsers),
                "outcome": outcome,
                "inaction_reason": inaction_reason
            })
        
        return pd.DataFrame(session_rows)
    
    def _assign_inaction_reason(self, drop_stage_idx: int) -> str:
        """Assign realistic inaction reason based on drop-off stage"""
        reason_mapping = {
            0: "low_intent",          # Drop at landing
            1: "ui_friction",         # Drop at signup
            2: "trust_issue",         # Drop at email verification
            3: "confusion",           # Drop at profile setup
            4: "cognitive_overload",  # Drop at feature tour
            5: "technical_glitch"     # Drop at dashboard
        }
        
        if drop_stage_idx in reason_mapping:
            base_reason = reason_mapping[drop_stage_idx]
        else:
            base_reason = random.choice(list(self.inaction_reasons.keys())[1:])
        
        # Add some randomness (20% chance of different reason)
        if random.random() < 0.2:
            base_reason = random.choice(list(self.inaction_reasons.keys())[1:])
        
        return base_reason
    
    def generate_dataset(self, num_users: int = 1000, 
                        sessions_per_user: int = 3,
                        completion_rate: float = 0.6,
                        seed: Optional[int] = 42) -> pd.DataFrame:
        """
        Generate complete dataset
        
        Args:
            num_users: Number of unique users
            sessions_per_user: Average sessions per user
            completion_rate: Base completion probability
            seed: Random seed for reproducibility
        
        Returns:
            Complete DataFrame with all sessions
        """
        if seed:
            random.seed(seed)
            np.random.seed(seed)
        
        all_sessions = []
        
        for user_id in range(num_users):
            # Vary completion rate per user (some users are more likely to drop)
            user_completion_rate = completion_rate + random.uniform(-0.3, 0.3)
            user_completion_rate = max(0.2, min(0.9, user_completion_rate))
            
            # Some users are "problem users" with higher drop rates
            if random.random() < 0.2:  # 20% are problem users
                user_completion_rate *= 0.5
            
            num_sessions = random.randint(1, sessions_per_user + 2)
            
            for session_num in range(num_sessions):
                session_id = f"{user_id}_{session_num}_{int(datetime.now().timestamp())}"
                session_df = self.generate_session(user_id, session_id, user_completion_rate)
                all_sessions.append(session_df)
        
        # Combine all sessions
        final_df = pd.concat(all_sessions, ignore_index=True)
        
        # Add derived features
        final_df = self._add_derived_features(final_df)
        
        return final_df
    
    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features for ML models"""
        # Sort by user and timestamp
        df = df.sort_values(["user_id", "timestamp"])
        
        # Calculate time gap between consecutive actions in same session
        df["time_gap"] = df.groupby("session_id")["timestamp"].diff().dt.total_seconds().fillna(0)
        
        # Check if step is repeated (user went back)
        df["is_repeated_step"] = df.duplicated(["session_id", "step_number"]).astype(int)
        
        # Calculate hesitation score (unusually long time gaps)
        df["hesitation_score"] = np.where(
            df["time_gap"] > df.groupby("session_id")["time_gap"].transform(lambda x: x.mean() + 2*x.std()),
            1, 0
        )
        
        # Interaction decay (time spent changing over session)
        df["interaction_decay"] = df.groupby("session_id")["time_spent"].pct_change().fillna(0)
        
        # Session progress percentage
        df["session_progress"] = df.groupby("session_id")["step_number"].transform(
            lambda x: x / x.max()
        )
        
        return df
    
    def save_dataset(self, df: pd.DataFrame, filepath: str = "./data/raw/user_sessions.csv"):
        """Save dataset to CSV"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False)
        print(f"✅ Dataset saved to {filepath}")
        print(f"   Total rows: {len(df):,}")
        print(f"   Unique users: {df['user_id'].nunique():,}")
        print(f"   Unique sessions: {df['session_id'].nunique():,}")
        print(f"   Completion rate: {(df['outcome'] == 'completed').mean():.2%}")
        
        # Print inaction reason distribution
        print("\n📊 Inaction Reason Distribution:")
        inactive_df = df[df['outcome'] == 'inactive']
        if len(inactive_df) > 0:
            reasons = inactive_df['inaction_reason'].value_counts()
            for reason, count in reasons.items():
                print(f"   {reason}: {count/len(inactive_df)*100:.1f}%")


def generate_full_dataset(num_users: int = 2000, 
                          sessions_per_user: int = 3,
                          output_path: str = "./data/raw/user_sessions.csv") -> pd.DataFrame:
    """
    Convenience function to generate complete dataset
    
    Args:
        num_users: Number of users to generate
        sessions_per_user: Average sessions per user
        output_path: Path to save the dataset
    
    Returns:
        Generated DataFrame
    """
    print("🚀 Generating Synthetic User Session Data...")
    print("="*50)
    print(f"   Users: {num_users:,}")
    print(f"   Avg Sessions/User: {sessions_per_user}")
    print("="*50)
    
    generator = UserSessionGenerator()
    dataset = generator.generate_dataset(
        num_users=num_users, 
        sessions_per_user=sessions_per_user,
        completion_rate=0.55  # Slightly more drops for better model training
    )
    generator.save_dataset(dataset, output_path)
    
    return dataset


# Run generator
if __name__ == "__main__":
    df = generate_full_dataset(num_users=2000)
    
    print("\n📋 Dataset Sample:")
    print(df.head(10))
    
    print("\n📈 Column Info:")
    print(df.dtypes)
    
    print("\n📊 Basic Statistics:")
    print(df.describe())