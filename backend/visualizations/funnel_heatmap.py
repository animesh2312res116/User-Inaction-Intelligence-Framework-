"""
Funnel Heatmap Visualization
Shows user drop-off rates and inaction patterns across funnel stages
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

class FunnelVisualizer:
    """
    Visualizes user funnel drop-offs and inaction patterns
    """
    
    def __init__(self, style: str = 'seaborn-v0_8-darkgrid'):
        """Initialize funnel visualizer with style settings"""
        plt.style.use(style)
        sns.set_palette("husl")
        self.colors = {
            'completed': '#4CAF50',
            'inactive': '#F44336',
            'hesitation': '#FF9800',
            'background': '#F5F5F5',
            'text': '#333333'
        }
    
    def calculate_funnel_stats(self, df: pd.DataFrame) -> dict:
        """
        Calculate funnel statistics from session data
        
        Args:
            df: DataFrame with session data (must have 'step_number' and 'outcome' columns)
        
        Returns:
            Dictionary with funnel statistics
        """
        # Define funnel stages
        stages = ['Landing Page', 'Signup Form', 'Email Verification', 
                  'Profile Setup', 'Feature Tour', 'Dashboard']
        
        # Calculate unique users per step
        users_per_step = []
        drop_offs = []
        
        for step in range(1, 7):
            users = df[df['step_number'] >= step]['user_id'].nunique()
            users_per_step.append(users)
            
            if step > 1:
                drop = users_per_step[step-2] - users
                drop_offs.append(drop)
            else:
                drop_offs.append(0)
        
        # Calculate completion rate
        total_users = users_per_step[0] if users_per_step else 0
        completed_users = df[df['outcome'] == 'completed']['user_id'].nunique()
        completion_rate = (completed_users / total_users * 100) if total_users > 0 else 0
        
        # Calculate inaction reasons per stage
        inaction_by_stage = {}
        for step in range(1, 7):
            stage_name = stages[step-1]
            stage_inactive = df[(df['step_number'] == step) & (df['outcome'] == 'inactive')]
            reasons = stage_inactive['inaction_reason'].value_counts().to_dict() if 'inaction_reason' in stage_inactive.columns else {}
            inaction_by_stage[stage_name] = reasons
        
        stats = {
            'stages': stages,
            'users_per_step': users_per_step,
            'drop_offs': drop_offs,
            'completion_rate': completion_rate,
            'total_users': total_users,
            'completed_users': completed_users,
            'inaction_by_stage': inaction_by_stage,
            'conversion_rates': [u/total_users*100 for u in users_per_step] if total_users > 0 else [0]*6
        }
        
        return stats
    
    def plot_funnel_chart(self, df: pd.DataFrame, save_path: str = None, 
                          show_percentages: bool = True):
        """
        Create a funnel chart showing user progression
        
        Args:
            df: DataFrame with session data
            save_path: Path to save the figure (optional)
            show_percentages: Whether to show percentage labels
        """
        stats = self.calculate_funnel_stats(df)
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Define funnel parameters
        stages = stats['stages']
        users = stats['users_per_step']
        max_users = max(users)
        
        # Calculate bar widths (proportional to user count)
        bar_widths = [u / max_users * 0.8 for u in users]
        bar_height = 0.6
        start_y = len(stages) - 1
        
        # Plot each funnel stage
        for i, (stage, width, users_count) in enumerate(zip(stages, bar_widths, users)):
            y_pos = start_y - i
            left = (1 - width) / 2
            
            # Create fancy rounded rectangle
            rect = FancyBboxPatch((left, y_pos - bar_height/2), width, bar_height,
                                  boxstyle="round,pad=0.02", 
                                  facecolor=self.colors['completed'] if i < 5 else self.colors['inactive'],
                                  edgecolor='white', linewidth=2, alpha=0.8)
            ax.add_patch(rect)
            
            # Add text labels
            ax.text(0.5, y_pos, stage, ha='center', va='center', 
                   fontsize=11, fontweight='bold', color='white')
            
            # Add user count on the right
            percentage = (users_count / stats['total_users'] * 100) if stats['total_users'] > 0 else 0
            label = f"{users_count:,} users ({percentage:.1f}%)" if show_percentages else f"{users_count:,} users"
            ax.text(0.92, y_pos, label, ha='right', va='center', 
                   fontsize=10, color=self.colors['text'], fontweight='bold')
            
            # Add drop-off indicator
            if i < len(stages) - 1:
                drop = users_count - users[i+1]
                if drop > 0:
                    drop_percentage = (drop / users_count * 100) if users_count > 0 else 0
                    ax.text(0.08, y_pos - 0.25, f"▼ {drop} ({drop_percentage:.1f}%)", 
                           ha='left', va='center', fontsize=9, color=self.colors['inactive'])
        
        # Customize chart
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, len(stages))
        ax.set_aspect('auto')
        ax.axis('off')
        
        # Add title
        completion_color = self.colors['completed']
        plt.title(f'User Funnel Analysis\nCompletion Rate: {stats["completion_rate"]:.1f}%', 
                 fontsize=16, fontweight='bold', pad=20, color=self.colors['text'])
        
        # Add subtitle
        fig.text(0.5, 0.02, f'Total Users: {stats["total_users"]:,} | Completed: {stats["completed_users"]:,}',
                ha='center', fontsize=10, color=self.colors['text'])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Funnel chart saved to {save_path}")
        
        plt.show()
        return fig
    
    def plot_inaction_heatmap(self, df: pd.DataFrame, save_path: str = None):
        """
        Create a heatmap showing inaction patterns across stages and reasons
        
        Args:
            df: DataFrame with session data
            save_path: Path to save the figure (optional)
        """
        # Filter inactive sessions
        inactive_df = df[df['outcome'] == 'inactive']
        
        if len(inactive_df) == 0:
            print("No inactive sessions found!")
            return None
        
        # Create pivot table for heatmap
        stages = ['Landing Page', 'Signup Form', 'Email Verification', 
                  'Profile Setup', 'Feature Tour', 'Dashboard']
        
        # Map step numbers to stage names
        step_to_stage = {i+1: stage for i, stage in enumerate(stages)}
        inactive_df['stage'] = inactive_df['step_number'].map(step_to_stage)
        
        # Create contingency table
        heatmap_data = pd.crosstab(inactive_df['inaction_reason'], 
                                   inactive_df['stage'], 
                                   normalize='columns') * 100
        
        # Create heatmap
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot heatmap
        im = ax.imshow(heatmap_data.values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=100)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Percentage (%)', rotation=270, labelpad=20)
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(heatmap_data.columns)))
        ax.set_yticks(np.arange(len(heatmap_data.index)))
        ax.set_xticklabels(heatmap_data.columns, rotation=45, ha='right')
        ax.set_yticklabels(heatmap_data.index)
        
        # Add text annotations
        for i in range(len(heatmap_data.index)):
            for j in range(len(heatmap_data.columns)):
                text = ax.text(j, i, f'{heatmap_data.values[i, j]:.1f}%',
                             ha="center", va="center", color="white" if heatmap_data.values[i, j] > 50 else "black",
                             fontsize=9)
        
        # Add labels and title
        ax.set_xlabel('Funnel Stage', fontsize=12, fontweight='bold')
        ax.set_ylabel('Inaction Reason', fontsize=12, fontweight='bold')
        ax.set_title('Inaction Reasons by Funnel Stage\nPercentage Distribution', 
                    fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Inaction heatmap saved to {save_path}")
        
        plt.show()
        return fig
    
    def plot_dropoff_by_stage(self, df: pd.DataFrame, save_path: str = None):
        """
        Create a bar chart showing drop-off rates by stage
        
        Args:
            df: DataFrame with session data
            save_path: Path to save the figure (optional)
        """
        stats = self.calculate_funnel_stats(df)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot 1: Users per stage
        stages = stats['stages']
        users = stats['users_per_step']
        
        bars1 = ax1.bar(stages, users, color='#4CAF50', alpha=0.7, edgecolor='darkgreen', linewidth=1)
        ax1.set_ylabel('Number of Users', fontsize=11, fontweight='bold')
        ax1.set_xlabel('Funnel Stage', fontsize=11, fontweight='bold')
        ax1.set_title('Users Reaching Each Stage', fontsize=12, fontweight='bold')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, val in zip(bars1, users):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 10,
                    f'{val:,}', ha='center', va='bottom', fontsize=9)
        
        # Plot 2: Conversion rates
        conversion_rates = stats['conversion_rates']
        bars2 = ax2.bar(stages, conversion_rates, color='#2196F3', alpha=0.7, edgecolor='navy', linewidth=1)
        ax2.set_ylabel('Conversion Rate (%)', fontsize=11, fontweight='bold')
        ax2.set_xlabel('Funnel Stage', fontsize=11, fontweight='bold')
        ax2.set_title('Conversion Rate by Stage\n(relative to landing page)', fontsize=12, fontweight='bold')
        ax2.tick_params(axis='x', rotation=45)
        ax2.set_ylim(0, 110)
        
        # Add value labels on bars
        for bar, val in zip(bars2, conversion_rates):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=9)
        
        # Add horizontal line at 100%
        ax2.axhline(y=100, color='red', linestyle='--', alpha=0.5)
        
        plt.suptitle('Funnel Drop-off Analysis', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"✅ Drop-off chart saved to {save_path}")
        
        plt.show()
        return fig
    
    def create_complete_report(self, df: pd.DataFrame, output_dir: str = "./visualizations/output"):
        """
        Create all funnel visualizations and save them
        
        Args:
            df: DataFrame with session data
            output_dir: Directory to save visualizations
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print("="*60)
        print("FUNNEL VISUALIZATION REPORT")
        print("="*60)
        
        # Generate all plots
        self.plot_funnel_chart(df, save_path=f"{output_dir}/funnel_chart.png")
        self.plot_inaction_heatmap(df, save_path=f"{output_dir}/inaction_heatmap.png")
        self.plot_dropoff_by_stage(df, save_path=f"{output_dir}/dropoff_analysis.png")
        
        # Print statistics
        stats = self.calculate_funnel_stats(df)
        print("\n📊 Funnel Statistics:")
        print(f"   Total Users: {stats['total_users']:,}")
        print(f"   Completed: {stats['completed_users']:,}")
        print(f"   Completion Rate: {stats['completion_rate']:.1f}%")
        print(f"   Biggest Drop-off: {max(stats['drop_offs'])} users at stage {stats['stages'][stats['drop_offs'].index(max(stats['drop_offs']))]}")
        
        print(f"\n✅ All funnel visualizations saved to {output_dir}/")


def create_funnel_heatmap(data_path: str = "./data/processed/processed_sessions.csv", 
                          output_dir: str = "./visualizations/output"):
    """
    Convenience function to create funnel heatmap from saved data
    
    Args:
        data_path: Path to processed CSV file
        output_dir: Directory to save outputs
    """
    df = pd.read_csv(data_path)
    visualizer = FunnelVisualizer()
    visualizer.create_complete_report(df, output_dir)
    return visualizer


if __name__ == "__main__":
    # Example usage
    try:
        df = pd.read_csv("./data/processed/processed_sessions.csv")
        visualizer = FunnelVisualizer()
        visualizer.create_complete_report(df)
    except FileNotFoundError:
        print("Please run preprocessing first to generate data")