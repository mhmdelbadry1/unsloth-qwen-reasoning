import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import re

# Parse the log file to extract loss data
log_file = "logs/multi_gpu_torchrun.log"
train_data = []
eval_data = []

with open(log_file, 'r') as f:
    for line in f:
        # Check for Training Loss
        if "{'loss':" in line and "'epoch':" in line:
            try:
                dict_str = line.strip()
                loss_match = re.search(r"'loss':\s*([\d\.]+)", dict_str)
                epoch_match = re.search(r"'epoch':\s*([\d\.]+)", dict_str)
                if loss_match and epoch_match:
                    loss = float(loss_match.group(1))
                    epoch = float(epoch_match.group(1))
                    train_data.append({"Epoch": epoch, "Loss": loss, "Type": "Training"})
            except: pass

        # Check for Evaluation Loss
        if "'eval_loss':" in line and "'epoch':" in line:
            try:
                dict_str = line.strip()
                loss_match = re.search(r"'eval_loss':\s*([\d\.]+)", dict_str)
                epoch_match = re.search(r"'epoch':\s*([\d\.]+)", dict_str)
                if loss_match and epoch_match:
                    loss = float(loss_match.group(1))
                    epoch = float(epoch_match.group(1))
                    eval_data.append({"Epoch": epoch, "Loss": loss, "Type": "Validation"})
            except: pass

# Combine Data
df = pd.DataFrame(train_data + eval_data)

# Set style
sns.set_theme(style="darkgrid")
plt.figure(figsize=(10, 6))

# Plot loss
sns.lineplot(data=df, x="Epoch", y="Loss", hue="Type", style="Type", 
             markers=True, dashes=False, palette=["#e15759", "#4e79a7"], linewidth=2.5)

# Formatting
plt.title("SFT Training vs Validation Loss", fontsize=16, pad=20)
plt.xlabel("Training Epochs", fontsize=12)
plt.ylabel("Loss Value (Lower is Better)", fontsize=12)
plt.legend(title="Metric")
plt.tight_layout()

# Save
plt.savefig("plot/plots/sft_train_vs_val_loss.png")
print("SFT Train vs Val Loss plot saved to plot/plots/sft_train_vs_val_loss.png")
