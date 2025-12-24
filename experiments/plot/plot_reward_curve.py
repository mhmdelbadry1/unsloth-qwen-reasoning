import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

# Data extracted from training logs (Step 846)
data = {
    "Step": range(20),
    "Reward": [
        0.95, 0.45, 0.45, 2.45, 0.90, 
        0.20, 1.95, 1.70, 1.95, 1.67, 
        3.20, 0.70, 2.45, 0.42, 0.95, 
        3.20, 0.62, 1.70, 1.20, 0.12
    ]
}

df = pd.DataFrame(data)

# Set style
sns.set_theme(style="darkgrid")
plt.figure(figsize=(10, 6))

# Plot line
sns.lineplot(data=df, x="Step", y="Reward", marker="o", color="#4e79a7", linewidth=2.5)

# Add trend line
z = np.polyfit(df["Step"], df["Reward"], 1)
p = np.poly1d(z)
plt.plot(df["Step"], p(df["Step"]), "r--", alpha=0.6, label="Trend")

# formatting
plt.title("GRPO Training: Reward Acquisition Over Time", fontsize=16, pad=20)
plt.xlabel("Training Step", fontsize=12)
plt.ylabel("Total Reward Score (Max 3.2)", fontsize=12)
plt.axhline(y=3.2, color='g', linestyle=':', label="Max Possible Reward (Perfect)")
plt.axhline(y=0, color='r', linestyle=':', label="No Reward")
plt.legend()

# Annotate peaks
max_reward = df["Reward"].max()
for i, row in df.iterrows():
    if row["Reward"] == max_reward:
        plt.annotate('Perfect Solution!', xy=(row["Step"], row["Reward"]), 
                    xytext=(row["Step"]-2, row["Reward"]+0.2),
                    arrowprops=dict(facecolor='black', shrink=0.05))

plt.tight_layout()
plt.savefig("plot/plots/grpo_reward_curve.png")
print("Reward curve saved to plot/plots/grpo_reward_curve.png")
