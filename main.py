import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Setup plot style
sns.set(style="whitegrid")

# Step 1: Load CSV files
trader_df = pd.read_csv("trader_data.csv")
fear_greed_df = pd.read_csv("fear_greed_index.csv")

print(" Trader Data Columns:", trader_df.columns.tolist())
print(" Fear & Greed Index Columns:", fear_greed_df.columns.tolist())

# Step 2: Parse and align date columns
# Convert trader timestamp (milliseconds)
if 'Timestamp' in trader_df.columns:
    trader_df['Timestamp'] = pd.to_datetime(trader_df['Timestamp'], unit='ms', errors='coerce')
    trader_df['date'] = trader_df['Timestamp'].dt.date
else:
    raise KeyError("Missing 'Timestamp' column in trader_data.csv")

# Convert fear/greed timestamp (seconds)
if 'timestamp' in fear_greed_df.columns:
    fear_greed_df['timestamp'] = pd.to_datetime(fear_greed_df['timestamp'], unit='s', errors='coerce')
    fear_greed_df['date'] = fear_greed_df['timestamp'].dt.date
else:
    raise KeyError("Missing 'timestamp' column in fear_greed_index.csv")

# Format classification
if 'classification' in fear_greed_df.columns:
    fear_greed_df['Classification'] = fear_greed_df['classification'].str.strip().str.capitalize()
elif 'Classification' in fear_greed_df.columns:
    fear_greed_df['Classification'] = fear_greed_df['Classification'].str.strip().str.capitalize()
else:
    raise KeyError("Missing 'classification' or 'Classification' column in fear_greed_index.csv")

# Step 3: Aggregate trader metrics by date
required_cols = ['Closed PnL', 'Account', 'Coin', 'Execution Price']
missing_cols = [col for col in required_cols if col not in trader_df.columns]
if missing_cols:
    raise KeyError(f"Missing columns in trader_data.csv: {missing_cols}")

daily_stats = trader_df.groupby('date').agg({
    'Closed PnL': ['mean', 'sum'],
    'Account': 'nunique',
    'Execution Price': 'mean',
    'Coin': 'count'
}).reset_index()

# Flatten column names
daily_stats.columns = ['date', 'avg_PnL', 'total_PnL', 'unique_accounts', 'avg_exec_price', 'trade_count']

# Step 4: Merge datasets on date
merged_df = pd.merge(daily_stats, fear_greed_df[['date', 'Classification']], on='date', how='outer')
merged_df = merged_df.sort_values(by='date')
merged_df.to_csv("final_merged_output.csv", index=False)
print("✅ Merged data saved to 'final_merged_output.csv'")

# Step 5: Visualizations
# Drop rows with NaNs only for visualization
viz_df = merged_df.dropna(subset=['avg_PnL', 'trade_count', 'unique_accounts', 'Classification'])

# Avg PnL by Sentiment
plt.figure(figsize=(8, 5))
sns.boxplot(data=viz_df, x='Classification', y='avg_PnL', palette='coolwarm')
plt.title("Avg Daily PnL by Sentiment")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("avg_pnl_comparison_fixed.png")
plt.close()

# Trade Count and Unique Accounts by Sentiment
fig, axs = plt.subplots(1, 2, figsize=(14, 5))
sns.boxplot(data=viz_df, x='Classification', y='trade_count', ax=axs[0], palette='Blues')
axs[0].set_title('Trade Count by Sentiment')
axs[0].tick_params(axis='x', rotation=45)

sns.boxplot(data=viz_df, x='Classification', y='unique_accounts', ax=axs[1], palette='Greens')
axs[1].set_title('Unique Traders by Sentiment')
axs[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig("trade_and_traders_comparison_fixed.png")
plt.close()

# Correlation Heatmap
plt.figure(figsize=(8, 6))
corr = viz_df[['avg_PnL', 'total_PnL', 'unique_accounts', 'avg_exec_price', 'trade_count']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Matrix of Trader Metrics")
plt.tight_layout()
plt.savefig("correlation_matrix_fixed.png")
plt.close()

print(" Charts generated:")
print("- avg_pnl_comparison_fixed.png")
print("- trade_and_traders_comparison_fixed.png")
print("- correlation_matrix_fixed.png")
