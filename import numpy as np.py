import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, chisquare
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split


# ==========================================
# 1. Synthetic Supermarket Data Generator
# ==========================================
def generate_supermarket_data(
    n_samples=1000,
    seed=42,
    data_drift=False,
    concept_drift=False,
):
    """Generates weekly product demand data with optional drift scenarios."""
    rng = np.random.default_rng(seed)

    # Features
    price = rng.normal(loc=5.0 if not data_drift else 7.5, scale=1.2, size=n_samples).clip(1.0, 20.0)
    temperature = rng.normal(loc=28.0 if not data_drift else 34.0, scale=2.5, size=n_samples)
    promo = rng.binomial(1, 0.25 if not data_drift else 0.55, size=n_samples)
    is_holiday = rng.binomial(1, 0.1, size=n_samples)

    categories = ["Dairy", "Produce", "Beverages", "Snacks"]
    cat_probs = [0.25, 0.25, 0.25, 0.25] if not data_drift else [0.10, 0.20, 0.50, 0.20]
    category = rng.choice(categories, size=n_samples, p=cat_probs)

    # Underlying demand relationship: P(Y | X)
    cat_effect = pd.Series(category).map(
        {"Dairy": 20, "Produce": 35, "Beverages": 50, "Snacks": 30}
    ).values

    if not concept_drift:
        # Normal consumer behavior
        demand = (
            100
            - 6.0 * price
            + 2.5 * temperature
            + 30.0 * promo
            + 40.0 * is_holiday
            + cat_effect
            + rng.normal(0, 8, size=n_samples)
        )
    else:
        # Concept drift: e.g., a new competitor opens nearby, reducing baseline demand
        # and making shoppers much more price-sensitive
        demand = (
            65
            - 10.0 * price
            + 2.0 * temperature
            + 15.0 * promo
            + 25.0 * is_holiday
            + cat_effect
            + rng.normal(0, 8, size=n_samples)
        )

    df = pd.DataFrame({
        "price": price,
        "temperature": temperature,
        "promo": promo,
        "is_holiday": is_holiday,
        "category": category,
        "demand": np.maximum(demand, 0).round(0),
    })
    return df


def preprocess(df):
    """One-hot encodes categorical features for model training/inference."""
    X = pd.get_dummies(df.drop(columns=["demand"]), columns=["category"], dtype=float)
    # Ensure consistent columns across batches
    for col in ["category_Beverages", "category_Dairy", "category_Produce", "category_Snacks"]:
        if col not in X.columns:
            X[col] = 0.0
    X = X.reindex(sorted(X.columns), axis=1)
    y = df["demand"].values
    return X, y


# ==========================================
# 2. Drift & Performance Monitoring Pipeline
# ==========================================
class SupermarketMonitor:
    def __init__(self, ref_df, ref_preds, p_threshold=0.05, mape_threshold=0.15):
        self.ref_df = ref_df
        self.ref_preds = ref_preds
        self.p_threshold = p_threshold
        self.mape_threshold = mape_threshold

    def check_data_drift(self, prod_df):
        """Unsupervised drift detection (runs immediately, no labels needed)."""
        alerts = []

        # 1. Continuous features -> Kolmogorov-Smirnov (KS) test
        for col in ["price", "temperature"]:
            stat, p_val = ks_2samp(self.ref_df[col], prod_df[col])
            if p_val < self.p_threshold:
                alerts.append(f"DATA DRIFT in '{col}' (KS stat={stat:.3f}, p={p_val:.4f})")

        # 2. Categorical features -> Pearson Chi-Square test
        ref_counts = self.ref_df["category"].value_counts(normalize=True).sort_index()
        prod_counts = prod_df["category"].value_counts().reindex(ref_counts.index, fill_value=0)
        expected_counts = ref_counts * len(prod_df)

        stat, p_val = chisquare(f_obs=prod_counts, f_exp=expected_counts)
        if p_val < self.p_threshold:
            alerts.append(f"DATA DRIFT in 'category' (Chi2={stat:.2f}, p={p_val:.4f})")

        return alerts

    def check_prediction_drift(self, prod_preds):
        """Checks if forecasted demand distribution shifted (target/prediction drift)."""
        stat, p_val = ks_2samp(self.ref_preds, prod_preds)
        if p_val < self.p_threshold:
            return [f"PREDICTION DRIFT in forecasted demand (KS stat={stat:.3f}, p={p_val:.4f})"]
        return []

    def evaluate_delayed_ground_truth(self, y_true, y_pred):
        """Runs 1 week later when actual sales arrive to catch concept drift."""
        mae = mean_absolute_error(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true, y_pred)
        degraded = mape > self.mape_threshold
        return mae, mape, degraded


# ==========================================
# 3. Training & Conditional Retraining
# ==========================================
def train_model(df):
    X, y = preprocess(df)
    model = HistGradientBoostingRegressor(max_depth=5, learning_rate=0.1, random_state=42)
    model.fit(X, y)
    return model


def conditional_retrain(current_model, recent_df):
    """Retrains on recent data and only deploys if the new model beats the current one."""
    train_df, val_df = train_test_split(recent_df, test_size=0.2, random_state=42)
    X_val, y_val = preprocess(val_df)

    # Candidate model trained on recent rolling window
    candidate_model = train_model(train_df)

    old_mape = mean_absolute_percentage_error(y_val, current_model.predict(X_val))
    new_mape = mean_absolute_percentage_error(y_val, candidate_model.predict(X_val))

    print(f"  [Validation] Current Model MAPE: {old_mape:.2%} | Candidate Model MAPE: {new_mape:.2%}")

    if new_mape < old_mape:
        print("  [Deploy] Candidate outperformed current model -> Promoted to Production.")
        return candidate_model
    else:
        print("  [Keep] Current model remains better -> Deployment skipped.")
        return current_model


# ==========================================
# 4. End-to-End Simulation
# ==========================================
if __name__ == "__main__":
    print("--- STEP 1: Initial Baseline Training ---")
    train_df = generate_supermarket_data(n_samples=2000, seed=1)
    prod_model = train_model(train_df)

    X_ref, _ = preprocess(train_df)
    ref_preds = prod_model.predict(X_ref)
    monitor = SupermarketMonitor(ref_df=train_df, ref_preds=ref_preds, mape_threshold=0.12)
    print("Baseline model trained and monitor initialized.\n")

    # Simulate 2 production weeks: Week 1 (Normal), Week 2 (Data + Concept Drift)
    weeks = [
        ("Week 1 (Normal Operations)", False, False, 10),
        ("Week 2 (Heatwave + New Competitor)", True, True, 20),
    ]

    for week_name, has_data_drift, has_concept_drift, seed in weeks:
        print(f"=== {week_name} ===")
        week_df = generate_supermarket_data(
            n_samples=500,
            seed=seed,
            data_drift=has_data_drift,
            concept_drift=has_concept_drift,
        )
        X_week, y_actual = preprocess(week_df)

        # Day 0: Generate week-ahead demand forecast
        week_preds = prod_model.predict(X_week)

        # Day 0: Run unsupervised drift checks (no labels needed)
        alerts = monitor.check_data_drift(week_df) + monitor.check_prediction_drift(week_preds)
        if alerts:
            for alert in alerts:
                print(f"  [ALERT] {alert}")
        else:
            print("  [OK] No input or prediction drift detected.")

        # Day 7: Actual sales arrive -> Evaluate ground-truth performance
        mae, mape, degraded = monitor.evaluate_delayed_ground_truth(y_actual, week_preds)
        print(f"  [Day 7 Ground Truth] MAE: {mae:.2f} units | MAPE: {mape:.2%}")

        # Trigger automated retraining if performance degraded
        if degraded:
            print("  [TRIGGER] Performance threshold breached! Starting retraining pipeline...")
            prod_model = conditional_retrain(prod_model, week_df)
            # Update reference baseline after deploying new model
            monitor = SupermarketMonitor(
                ref_df=week_df,
                ref_preds=prod_model.predict(X_week),
                mape_threshold=0.12,
            )
        print()