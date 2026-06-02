"""
Data Validator - Advanced validation and quality checks for session data
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from datetime import timedelta

@dataclass
class QualityMetrics:
    """Container for data quality metrics"""
    completeness_score: float
    consistency_score: float
    validity_score: float
    overall_quality: float
    issues: List[str]
    warnings: List[str]

class DataValidator:
    """
    Advanced data validation and quality assessment
    """
    
    def __init__(self):
        self.issues = []
        self.warnings = []
        
    def validate_session_integrity(self, df: pd.DataFrame) -> QualityMetrics:
        """
        Comprehensive validation of session data integrity
        """
        self.issues = []
        self.warnings = []
        
        # 1. Check for session completeness
        completeness = self._check_completeness(df)
        
        # 2. Check for consistency
        consistency = self._check_consistency(df)
        
        # 3. Check for validity
        validity = self._check_validity(df)
        
        # Calculate overall quality score (0-100)
        overall = (completeness + consistency + validity) / 3
        
        return QualityMetrics(
            completeness_score=completeness,
            consistency_score=consistency,
            validity_score=validity,
            overall_quality=overall,
            issues=self.issues.copy(),
            warnings=self.warnings.copy()
        )
    
    def _check_completeness(self, df: pd.DataFrame) -> float:
        """Check data completeness"""
        required_cols = ['user_id', 'session_id', 'timestamp', 'action', 'step_number', 'outcome']
        
        # Check for missing values in required columns
        missing_ratio = df[required_cols].isnull().sum().sum() / (len(df) * len(required_cols))
        
        completeness = 100 * (1 - missing_ratio)
        
        if missing_ratio > 0.05:
            self.issues.append(f"High missing data ratio: {missing_ratio:.2%}")
        elif missing_ratio > 0.01:
            self.warnings.append(f"Moderate missing data ratio: {missing_ratio:.2%}")
        
        # Check session completion
        sessions_with_outcome = df['outcome'].notna().sum()
        if sessions_with_outcome < len(df):
            self.warnings.append(f"{len(df) - sessions_with_outcome} rows missing outcome")
        
        return completeness
    
    def _check_consistency(self, df: pd.DataFrame) -> float:
        """Check data consistency"""
        consistency_score = 100
        issues_found = 0
        
        # Check step numbers are sequential within sessions
        for session_id, group in df.groupby('session_id'):
            steps = group['step_number'].values
            if len(steps) > 1:
                # Check for decreasing steps (backwards navigation)
                decreases = sum(1 for i in range(len(steps)-1) if steps[i] > steps[i+1])
                if decreases > len(steps) * 0.3:  # More than 30% backwards moves
                    self.warnings.append(f"Session {session_id} has high backtracking ({decreases}/{len(steps)-1})")
                    issues_found += 1
        
        # Check for unrealistic time gaps
        if 'time_gap' in df.columns:
            unrealistic_gaps = df[df['time_gap'] > 3600]  # Gaps > 1 hour
            if len(unrealistic_gaps) > len(df) * 0.05:
                self.issues.append(f"Too many unrealistic time gaps: {len(unrealistic_gaps)}")
                issues_found += 1
        
        # Check for duplicate sessions
        duplicate_sessions = df[df.duplicated(['session_id', 'step_number'], keep=False)]
        if len(duplicate_sessions) > len(df) * 0.1:
            self.warnings.append(f"High number of duplicate step entries: {len(duplicate_sessions)}")
            issues_found += 1
        
        consistency_score -= (issues_found / max(1, df['session_id'].nunique())) * 20
        return max(0, consistency_score)
    
    def _check_validity(self, df: pd.DataFrame) -> float:
        """Check data validity"""
        validity_score = 100
        issues_found = 0
        
        # Check outcome values
        valid_outcomes = ['completed', 'inactive']
        invalid_outcomes = df[~df['outcome'].isin(valid_outcomes)]
        if len(invalid_outcomes) > 0:
            self.issues.append(f"Invalid outcome values: {invalid_outcomes['outcome'].unique()}")
            issues_found += 1
        
        # Check action types
        valid_actions = ['view', 'click', 'scroll', 'input', 'submit', 'timeout']
        invalid_actions = df[~df['action'].isin(valid_actions)]
        if len(invalid_actions) > 0:
            self.warnings.append(f"Unknown action types: {invalid_actions['action'].unique()}")
            issues_found += 1
        
        # Check step numbers
        if df['step_number'].min() < 1:
            self.issues.append("Step numbers should start at 1")
            issues_found += 1
        
        # Check timestamps are chronological within sessions
        for session_id, group in df.groupby('session_id'):
            timestamps = group['timestamp'].values
            if len(timestamps) > 1 and not all(timestamps[i] <= timestamps[i+1] for i in range(len(timestamps)-1)):
                self.issues.append(f"Session {session_id} has non-chronological timestamps")
                issues_found += 1
                break
        
        validity_score -= (issues_found / max(1, df['session_id'].nunique())) * 25
        return max(0, validity_score)
    
    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect anomalous sessions using statistical methods
        """
        anomalies = []
        
        # Session-level aggregates
        session_stats = df.groupby('session_id').agg({
            'time_spent': ['mean', 'std', 'sum'],
            'step_number': 'max',
            'time_gap': ['mean', 'max'] if 'time_gap' in df.columns else []
        }).reset_index()
        
        # Flatten columns
        session_stats.columns = ['session_id'] + [f"{col[0]}_{col[1]}" if col[1] else col[0] 
                                                   for col in session_stats.columns[1:]]
        
        # Detect outliers using IQR
        for col in ['time_spent_sum', 'step_number_max']:
            if col in session_stats.columns:
                Q1 = session_stats[col].quantile(0.25)
                Q3 = session_stats[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = session_stats[(session_stats[col] < lower_bound) | 
                                         (session_stats[col] > upper_bound)]
                
                for _, row in outliers.iterrows():
                    anomalies.append({
                        'session_id': row['session_id'],
                        'anomaly_type': f'outlier_{col}',
                        'value': row[col],
                        'severity': 'high' if row[col] > upper_bound * 2 else 'medium'
                    })
        
        return pd.DataFrame(anomalies) if anomalies else pd.DataFrame()
    
    def generate_quality_report(self, df: pd.DataFrame) -> Dict:
        """
        Generate comprehensive data quality report
        """
        quality = self.validate_session_integrity(df)
        anomalies = self.detect_anomalies(df)
        
        report = {
            'quality_metrics': {
                'completeness': f"{quality.completeness_score:.1f}%",
                'consistency': f"{quality.consistency_score:.1f}%",
                'validity': f"{quality.validity_score:.1f}%",
                'overall': f"{quality.overall_quality:.1f}%"
            },
            'issues': quality.issues,
            'warnings': quality.warnings,
            'anomaly_count': len(anomalies),
            'anomalies': anomalies.to_dict('records') if len(anomalies) > 0 else [],
            'recommendations': self._generate_recommendations(quality, anomalies)
        }
        
        return report
    
    def _generate_recommendations(self, quality: QualityMetrics, anomalies: pd.DataFrame) -> List[str]:
        """Generate recommendations based on quality assessment"""
        recommendations = []
        
        if quality.completeness_score < 90:
            recommendations.append("Increase data completeness by fixing missing values")
        
        if quality.consistency_score < 80:
            recommendations.append("Review session building logic for consistency issues")
        
        if len(anomalies) > 10:
            recommendations.append("Investigate anomalous sessions for potential data collection issues")
        
        if quality.validity_score < 85:
            recommendations.append("Implement stricter data validation at collection point")
        
        if not recommendations:
            recommendations.append("Data quality is good. Continue monitoring.")
        
        return recommendations


# Test the validator
if __name__ == "__main__":
    from data.data_loader import DataLoader
    
    loader = DataLoader()
    validator = DataValidator()
    
    try:
        df = loader.load_raw_data()
        
        print("🔍 Running Data Quality Validation...")
        print("="*50)
        
        report = validator.generate_quality_report(df)
        
        print("\n📊 Quality Metrics:")
        for metric, score in report['quality_metrics'].items():
            print(f"   {metric}: {score}")
        
        if report['issues']:
            print("\n❌ Issues Found:")
            for issue in report['issues']:
                print(f"   - {issue}")
        
        if report['warnings']:
            print("\n⚠️ Warnings:")
            for warning in report['warnings']:
                print(f"   - {warning}")
        
        print(f"\n🔍 Anomalies Detected: {report['anomaly_count']}")
        
        print("\n💡 Recommendations:")
        for rec in report['recommendations']:
            print(f"   - {rec}")
        
    except FileNotFoundError as e:
        print(f"❌ {e}")