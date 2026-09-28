import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_parquet("data/processed/AAPL.parquet")

plt.figure(figsize=(14, 6))

plt.plot(
    df.index,
    df["Close"],
    label="Close Price"
)

plt.plot(
    df.index,
    df["SMA_20"],
    label="SMA_20"
)

# TODO: Plot SMA_20 on the same chart

plt.title("AAPL - Price Analysis")
plt.xlabel("Date")
plt.ylabel("Price ($)")

plt.legend()
plt.grid(True)

plt.show()