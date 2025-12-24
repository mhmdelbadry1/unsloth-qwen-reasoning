import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import numpy as np

# Load results
def load_data(path):
    with open(path, 'r') as f:
        return json.load(f)

sft_data = load_data('sft_results.json')
grpo_data = load_data('grpo_v3_results.json')

# Metrics to compare
comparison = {
    "Model": [],
    "Task": [],
    "Reasoning Used?": [],
    "Correct XML Format?": [],
    "Response Length": []
}

# Sort data by ID to ensure alignment
sft_data.sort(key=lambda x: x['id'])
grpo_data.sort(key=lambda x: x['id'])

# Metrics to compare
comparison = {
    "Model": [],
    "Task": [],
    "Reasoning Used?": [],
    "Correct XML Format?": [],
    "Response Length": []
}

for dataset, model_name in [(sft_data, "SFT (Base)"), (grpo_data, "GRPO (Refined)")]:
    for entry in dataset:
        tid = entry['id']
        full_text = entry.get('full_response', '')
        
        # 1. Check Reasoning
        has_reasoning = "<reasoning>" in full_text
        
        # 2. Check XML Structure
        has_xml = "<reasoning>" in full_text and "</reasoning>" in full_text and "<answer>" in full_text and "</answer>" in full_text
        
        # 3. Length
        length = len(full_text)
        
        comparison["Model"].append(model_name)
        comparison["Task"].append(f"Task {tid}")
        comparison["Reasoning Used?"].append(1 if has_reasoning else 0)
        comparison["Correct XML Format?"].append(1 if has_xml else 0)
        comparison["Response Length"].append(length)

df = pd.DataFrame(comparison)

# Set style
sns.set_theme(style="whitegrid")
fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Plot 1: Reasoning Usage
sns.barplot(data=df, x="Task", y="Reasoning Used?", hue="Model", ax=axes[0], palette="viridis")
axes[0].set_title("Reasoning Tag Usage (<reasoning>)")
axes[0].set_ylim(0, 1.2)
axes[0].set_ylabel("Presence (0 or 1)")

# Plot 2: XML Structure
sns.barplot(data=df, x="Task", y="Correct XML Format?", hue="Model", ax=axes[1], palette="magma")
axes[1].set_title("Result Structure (<answer>)")
axes[1].set_ylim(0, 1.2)
axes[1].set_ylabel("Valid XML (0 or 1)")

# Plot 3: Response Length
sns.barplot(data=df, x="Task", y="Response Length", hue="Model", ax=axes[2], palette="rocket")
axes[2].set_title("Verdict Length (Characters)")
axes[2].set_ylabel("Char Count")

plt.tight_layout()

# Ensure output directory exists
import os
os.makedirs("plot/plots", exist_ok=True)
plt.savefig("plot/plots/grpo_improvement_analysis.png")
print("Comparison plot saved to plot/plots/grpo_improvement_analysis.png")

# Text Analysis Output
print("\n=== Direct Comparison Analysis ===")
for i in range(len(sft_data)):
    sft = sft_data[i]
    grpo = grpo_data[i]
    print(f"\nTask {sft['id']}: {sft['prompt'][:50]}...")
    print(f"SFT Length: {len(sft.get('full_response', ''))} | GRPO Length: {len(grpo.get('full_response', ''))}")
    
    # Specific Check for Sheep Problem (Task 3)
    if sft['id'] == 3:
        print(f"🐑 SFT Answer: {sft.get('answer', 'N/A')}")
        print(f"🐑 GRPO Answer: {grpo.get('answer', 'N/A')}")
