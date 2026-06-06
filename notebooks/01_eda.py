import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# ── Config ──────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted")
DATA_PATH = "../data/raw_data.csv"

# ── Load ─────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(" Dataset loaded:", df.shape)

# ═══════════════════════════════════════════════════════════════════════
# CHART 1 — Class Balance
# ═══════════════════════════════════════════════════════════════════════
counts = df["Default"].value_counts()
labels = ["No Default (0)", "Default (1)"]
colors = ["#1D9E75", "#D85A30"]

plt.figure(figsize=(6, 4))
bars = plt.bar(labels, counts.values, color=colors, edgecolor="white", width=0.5)
for bar, val in zip(bars, counts.values):
    plt.text(bar.get_x() + bar.get_width() / 2,
             bar.get_height() + 1500,
             f"{val:,}\n({val/len(df)*100:.1f}%)",
             ha="center", fontsize=11, fontweight="bold")
plt.title("Class Balance — Default vs Non-Default", fontsize=13, fontweight="bold")
plt.ylabel("Count")
plt.ylim(0, max(counts.values) * 1.2)
plt.tight_layout()
plt.savefig("../data/chart1_class_balance.png", dpi=150)
plt.show()
print(" Chart 1 saved")

# ═══════════════════════════════════════════════════════════════════════
# CHART 2 — Numeric Feature Distributions by Default
# ═══════════════════════════════════════════════════════════════════════
num_cols = ["Age", "Income", "LoanAmount", "CreditScore",
            "MonthsEmployed", "InterestRate", "LoanTerm", "DTIRatio"]

fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    for val, color, label in [(0, "#1D9E75", "No Default"), (1, "#D85A30", "Default")]:
        axes[i].hist(df[df["Default"] == val][col],
                     bins=30, alpha=0.6, color=color, label=label, edgecolor="none")
    axes[i].set_title(col, fontsize=11, fontweight="bold")
    axes[i].set_xlabel("")
    axes[i].legend(fontsize=8)

fig.suptitle("Numeric Feature Distributions — Default vs Non-Default",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("../data/chart2_distributions.png", dpi=150, bbox_inches="tight")
plt.show()
print(" Chart 2 saved")

# ═══════════════════════════════════════════════════════════════════════
# CHART 3 — Default Rate by Categorical Features
# ═══════════════════════════════════════════════════════════════════════
cat_cols = ["Education", "EmploymentType", "LoanPurpose",
            "HasMortgage", "HasDependents", "HasCoSigner"]

fig, axes = plt.subplots(2, 3, figsize=(16, 8))
axes = axes.flatten()

for i, col in enumerate(cat_cols):
    rate = df.groupby(col)["Default"].mean().sort_values(ascending=False) * 100
    bars = axes[i].bar(rate.index, rate.values,
                       color="#534AB7", edgecolor="white", alpha=0.85)
    for bar, val in zip(bars, rate.values):
        axes[i].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.3,
                     f"{val:.1f}%", ha="center", fontsize=9)
    axes[i].set_title(f"Default Rate by {col}", fontsize=11, fontweight="bold")
    axes[i].set_ylabel("Default Rate (%)")
    axes[i].tick_params(axis="x", rotation=20)
    axes[i].set_ylim(0, rate.max() * 1.3)

fig.suptitle("Default Rate by Categorical Features",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/chart3_categorical.png", dpi=150)
plt.show()
print(" Chart 3 saved")

# ═══════════════════════════════════════════════════════════════════════
# CHART 4 — Correlation Heatmap
# ═══════════════════════════════════════════════════════════════════════
corr = df[num_cols + ["Default"]].corr()

plt.figure(figsize=(10, 7))
mask = pd.DataFrame(False, index=corr.index, columns=corr.columns)
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, square=True,
            cbar_kws={"shrink": 0.8})
plt.title("Correlation Heatmap — Numeric Features vs Default",
          fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("../data/chart4_correlation.png", dpi=150)
plt.show()
print(" Chart 4 saved")

# ═══════════════════════════════════════════════════════════════════════
# CHART 5 — Credit Score vs Income (scatter coloured by Default)
# ═══════════════════════════════════════════════════════════════════════
sample = df.sample(3000, random_state=42)

plt.figure(figsize=(8, 5))
for val, color, label in [(0, "#1D9E75", "No Default"), (1, "#D85A30", "Default")]:
    sub = sample[sample["Default"] == val]
    plt.scatter(sub["CreditScore"], sub["Income"],
                alpha=0.4, c=color, label=label, s=15, edgecolors="none")
plt.xlabel("Credit Score", fontsize=11)
plt.ylabel("Income", fontsize=11)
plt.title("Credit Score vs Income — coloured by Default",
          fontsize=13, fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig("../data/chart5_scatter.png", dpi=150)
plt.show()
print(" Chart 5 saved")

# ═══════════════════════════════════════════════════════════════════════
# SUMMARY STATS
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print(" EDA SUMMARY")
print("="*50)
print(f"Total records      : {len(df):,}")
print(f"Features           : {df.shape[1] - 1}")
print(f"Missing values     : {df.isnull().sum().sum()}")
print(f"Default rate       : {df['Default'].mean()*100:.1f}%")
print(f"Avg Credit Score   : {df['CreditScore'].mean():.0f}")
print(f"Avg Loan Amount    : {df['LoanAmount'].mean():,.0f}")
print(f"Avg Income         : {df['Income'].mean():,.0f}")
print(f"Avg Interest Rate  : {df['InterestRate'].mean():.1f}%")
print(f"Avg DTI Ratio      : {df['DTIRatio'].mean():.2f}")
print("="*50)
print("EDA complete — all 5 charts saved to data/")