import numpy as np
from matplotlib import pyplot as plt

# Data setup
np.random.seed(0)
base_temp = 15 + 10 * np.sin(np.linspace(0, 2 * np.pi, 365))
noise = np.random.normal(0, 2, (10, 365))
temperatures = base_temp + noise
labels = [f"Year {y}" for y in range(1, 11)]

# Analysis computations
avg_per_year = temperatures.mean(axis=1)
std_per_year = temperatures.std(axis=1)
overall_avg, overall_std = temperatures.mean(), temperatures.std()

# find flat indices for max/min
flat_max = temperatures.argmax()
flat_min = temperatures.argmin()

# translate to (year, day)
days_per_year = temperatures.shape[1]
hottest_year = flat_max // days_per_year + 1
hottest_day  = flat_max %  days_per_year + 1
coldest_year = flat_min // days_per_year + 1
coldest_day  = flat_min %  days_per_year + 1

# hottest/coldest temps
hottest_temp = temperatures.max()
coldest_temp = temperatures.min()

# Day with highest variance
var_per_day = temperatures.var(axis=0)
high_var_day = var_per_day.argmax() + 1

# Year-over-year change
yearly_change = np.diff(avg_per_year)

# 7-day moving average
moving_avg = np.array([
    np.convolve(year, np.ones(7)/7, mode='valid')
    for year in temperatures
])

# days above 30°C and heat waves
days_above_30 = (temperatures > 30).sum(axis=1)
heat_waves = [
    "Yes" if (np.convolve((year > 30).astype(int), np.ones(3, dtype=int), mode='valid') >= 3).any()
    else "No"
    for year in temperatures
]

# output
print("=== Yearly Summary ===")
for i in range(10):
    print(
        f"Year {i+1}: "
        f"Avg {avg_per_year[i]:.2f}°C, "
        f"Std {std_per_year[i]:.2f}°C, "
        f"Days>30: {days_above_30[i]}, "
        f"HeatWave: {heat_waves[i]}"
    )

print("\n=== Year-over-Year Change ===")
for year_idx, change in enumerate(yearly_change, start=2):
    print(f"Year {year_idx} vs {year_idx-1}: {change:+.2f}°C")

print("\n=== Overall Statistics ===")
print(f"Overall Avg: {overall_avg:.2f}°C, Std Dev: {overall_std:.2f}°C")
print(
    f"Hottest Day: Year {hottest_year}, Day {hottest_day}, "
    f"{hottest_temp:.2f}°C"
)
print(
    f"Coldest Day: Year {coldest_year}, Day {coldest_day}, "
    f"{coldest_temp:.2f}°C"
)
print(f"Highest Variance Day: Day {high_var_day}")

# Plot average temperature curve per year
plt.figure(figsize=(10, 6))
for i in range(10):
    plt.plot(temperatures[i], label=labels[i], alpha=0.6)
plt.title("Average Temperature Curve Per Year")
plt.xlabel("Day of Year")
plt.ylabel("Temperature (°C)")
plt.legend(loc="upper right", ncol=2, fontsize="small")
plt.tight_layout()
plt.show()

# Plot ten-year trend of hottest days
hottest_days = temperatures.max(axis=1)
plt.figure(figsize=(8, 4))
plt.plot(range(1, 11), hottest_days, marker='o')
plt.title("Ten-Year Trend of Hottest Days")
plt.xlabel("Year")
plt.ylabel("Max Temperature (°C)")
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot 7-day moving averages
plt.figure(figsize=(10, 6))
days = np.arange(1, 365 - 7 + 2)  # valid “day” positions for the 7-day window, makes sure doesnt run off end of array
for i in range(10):
    plt.plot(days, moving_avg[i], label=labels[i])
plt.title("7-Day Moving Average Temperature")
plt.xlabel("Day of Year")
plt.ylabel("Temperature (°C)")
plt.legend(loc="upper right", ncol=2, fontsize="small")
plt.tight_layout()
plt.show()