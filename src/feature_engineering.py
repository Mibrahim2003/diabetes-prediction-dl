"""
Feature engineering module for synthetic feature generation.
Adds family history and granular activity level features based on medical research.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Tuple


# Medical research: 35-40% of diabetics have family history
FAMILY_HISTORY_PROB_DIABETIC = 0.375
FAMILY_HISTORY_PROB_NON_DIABETIC = 0.15

# Distribution of family member types (if family history exists)
FAMILY_MEMBER_DISTRIBUTION = {
    "None": 0.0,
    "Mother": 0.25,
    "Father": 0.20,
    "Sibling(s)": 0.15,
    "Both Parents": 0.15,
    "Parent + Sibling": 0.15,
    "Multiple Generations": 0.10,
}


def generate_family_history_features(
    df: pd.DataFrame, target_col: str = "Diabetes_binary", random_state: int = 42
) -> pd.DataFrame:
    """
    Generate synthetic family history features based on medical statistics.
    
    Args:
        df: Input dataframe with diabetes target
        target_col: Name of target column
        random_state: Random seed for reproducibility
        
    Returns:
        DataFrame with added family_history_binary and family_member_category columns
    """
    np.random.seed(random_state)
    df_aug = df.copy()
    n_samples = len(df_aug)
    
    # Generate binary family history based on diabetes status
    family_history_binary = np.zeros(n_samples, dtype=int)
    
    diabetic_mask = df_aug[target_col] == 1
    non_diabetic_mask = ~diabetic_mask
    
    # Diabetics: 37.5% have family history
    n_diabetic = diabetic_mask.sum()
    family_history_binary[diabetic_mask] = np.random.binomial(
        1, FAMILY_HISTORY_PROB_DIABETIC, size=n_diabetic
    )
    
    # Non-diabetics: 15% have family history
    n_non_diabetic = non_diabetic_mask.sum()
    family_history_binary[non_diabetic_mask] = np.random.binomial(
        1, FAMILY_HISTORY_PROB_NON_DIABETIC, size=n_non_diabetic
    )
    
    df_aug["family_history_binary"] = family_history_binary
    
    # Generate family member categories for those with family history
    family_member_names = list(FAMILY_MEMBER_DISTRIBUTION.keys())
    family_member_probs = list(FAMILY_MEMBER_DISTRIBUTION.values())
    
    family_member_category = ["None"] * n_samples
    
    for idx in np.where(family_history_binary == 1)[0]:
        # Exclude "None" for those with family history
        member = np.random.choice(family_member_names[1:], p=np.array(family_member_probs[1:]) / sum(family_member_probs[1:]))
        family_member_category[idx] = member
    
    df_aug["family_member_category"] = family_member_category
    
    # Create numeric encoding for family member category
    category_mapping = {name: i for i, name in enumerate(family_member_names)}
    df_aug["family_member_encoded"] = df_aug["family_member_category"].map(category_mapping)
    
    return df_aug


def generate_granular_activity_level(
    df: pd.DataFrame, phys_activity_col: str = "PhysActivity", random_state: int = 42
) -> pd.DataFrame:
    """
    Convert binary PhysActivity to granular 0-4 ordinal scale.
    
    Activity Levels:
        0: Sedentary (no exercise)
        1: Light (1-2 days/week)
        2: Moderate (3-4 days/week)
        3: Active (5-6 days/week)
        4: Very Active (daily intense exercise)
    
    Args:
        df: Input dataframe
        phys_activity_col: Name of binary physical activity column
        random_state: Random seed
        
    Returns:
        DataFrame with activity_level_granular column
    """
    np.random.seed(random_state)
    df_aug = df.copy()
    
    activity_level = np.zeros(len(df_aug), dtype=int)
    
    # For those with PhysActivity=0 (inactive): assign 0 or occasionally 1
    inactive_mask = df_aug[phys_activity_col] == 0
    n_inactive = inactive_mask.sum()
    activity_level[inactive_mask] = np.random.choice([0, 1], size=n_inactive, p=[0.8, 0.2])
    
    # For those with PhysActivity=1 (active): assign 1-4 with distribution
    active_mask = df_aug[phys_activity_col] == 1
    n_active = active_mask.sum()
    activity_level[active_mask] = np.random.choice(
        [1, 2, 3, 4], size=n_active, p=[0.15, 0.35, 0.35, 0.15]
    )
    
    df_aug["activity_level_granular"] = activity_level
    
    return df_aug


def augment_dataset(
    df: pd.DataFrame,
    target_col: str = "Diabetes_binary",
    phys_activity_col: str = "PhysActivity",
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Apply all feature engineering steps to the dataset.
    
    Args:
        df: Input dataframe
        target_col: Name of target column
        phys_activity_col: Name of physical activity column
        random_state: Random seed
        
    Returns:
        Augmented dataframe with synthetic features
    """
    df_aug = df.copy()
    
    # Add family history features
    df_aug = generate_family_history_features(df_aug, target_col, random_state)
    
    # Add granular activity level
    df_aug = generate_granular_activity_level(df_aug, phys_activity_col, random_state)
    
    return df_aug


def main() -> None:
    """Demonstration of feature engineering on a sample."""
    from pathlib import Path
    import sys
    
    # Add parent directory to path to import preprocessing
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from preprocessing import load_raw_data, basic_clean
    
    # Load and augment data
    df = basic_clean(load_raw_data())
    print(f"Original dataset shape: {df.shape}")
    print(f"Original columns: {df.columns.tolist()}\n")
    
    df_augmented = augment_dataset(df)
    print(f"Augmented dataset shape: {df_augmented.shape}")
    print(f"New columns added: {set(df_augmented.columns) - set(df.columns)}\n")
    
    # Summary statistics
    print("=== Family History Distribution ===")
    print(df_augmented.groupby("Diabetes_binary")["family_history_binary"].value_counts(normalize=True).unstack().round(3))
    print("\n=== Family Member Category Distribution ===")
    print(df_augmented["family_member_category"].value_counts())
    print("\n=== Activity Level Distribution ===")
    print(df_augmented["activity_level_granular"].value_counts().sort_index())


if __name__ == "__main__":
    main()
