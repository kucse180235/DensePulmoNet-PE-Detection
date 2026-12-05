import pandas as pd
from sklearn.model_selection import train_test_split

# Load balanced RSNA PE slice metadata (124,006 slices across 7,101 unique examinations)
df = pd.read_csv("trainBalanceado.csv")
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

SEED = 42

# Step 1: Sample 20,000 balanced primary development slices (10,000 PE+, 10,000 PE-)
primary_20k, remaining_df = train_test_split(
    df,
    train_size=20000,
    stratify=df["pe_present_on_image"],
    random_state=SEED
)

# Step 2: Stratified 80%-10%-10% split -> 16,000 Train / 2,000 Val / 2,000 Primary Test
train_df, temp_df = train_test_split(
    primary_20k,
    train_size=0.80,
    stratify=primary_20k["pe_present_on_image"],
    random_state=SEED
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["pe_present_on_image"],
    random_state=SEED
)

# Save primary development split CSVs
train_df.assign(split="train").to_csv("train_16000.csv", index=False)
val_df.assign(split="validation").to_csv("val_2000.csv", index=False)
test_df.assign(split="primary_test").to_csv("test_2000.csv", index=False)

combined_20k = pd.concat([
    train_df.assign(split="train"),
    val_df.assign(split="validation"),
    test_df.assign(split="primary_test")
], ignore_index=True)
combined_20k.to_csv("primary_20000_splits_seed42.csv", index=False)

# Step 3: Sample disjoint external evaluation subsets (1,500; 4,000; 20,000; 42,000)
rem_pool = remaining_df.copy()
for n_samples in [1500, 4000, 20000, 42000]:
    ext_sub, rem_pool = train_test_split(
        rem_pool,
        train_size=n_samples,
        stratify=rem_pool["pe_present_on_image"],
        random_state=SEED
    )
    ext_sub.to_csv(f"external_test_{n_samples}.csv", index=False)

# Print verification summary
print("Primary 20,000 Partition Summary (random_state = 42):")
for name, part in [("Train", train_df), ("Validation", val_df), ("Primary Test", test_df)]:
    n_pos = int((part["pe_present_on_image"] == 1).sum())
    n_neg = int((part["pe_present_on_image"] == 0).sum())
    n_studies = part["StudyInstanceUID"].nunique()
    print(f"  {name:12s}: {len(part):5d} slices ({n_pos} PE+, {n_neg} PE-) | {n_studies} unique StudyInstanceUIDs")
