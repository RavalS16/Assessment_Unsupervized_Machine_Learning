
import statistics

delivery_times = [
    22, 25, 28, 30, 24, 26, 27, 29, 31,
    25, 28, 32, 35, 30, 26, 85, 95, 110
]

mean_value = statistics.mean(delivery_times)
median_value = statistics.median(delivery_times)
mode_value = statistics.mode(delivery_times)
variance_value = statistics.variance(delivery_times)
std_value = statistics.stdev(delivery_times)

print("=" * 45)
print("       DELIVERY TIME STATISTICAL REPORT")
print("=" * 45)

print(f"{'Mean:':25} {mean_value:.2f} minutes")
print(f"{'Median:':25} {median_value:.2f} minutes")
print(f"{'Mode:':25} {mode_value} minutes")
print(f"{'Variance:':25} {variance_value:.2f}")
print(f"{'Standard Deviation:':25} {std_value:.2f}")

print("-" * 45)

if mean_value > median_value:
    print("Conclusion: Right-skewed distribution.")
elif mean_value < median_value:
    print("Conclusion: Left-skewed distribution.")
else:
    print("Conclusion: Approximately symmetrical distribution.")

print("=" * 45)
