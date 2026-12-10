
import pandas as pd

df = pd.read_csv("results/test_predictions.csv")

df["confidence_group"] = pd.cut(
    df["confidence"],
    bins=[0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    include_lowest=True
)

print("\n========== CONFIDENCE ANALYSIS ==========")

for group, data in df.groupby("confidence_group", observed=False):
    if len(data) > 0:
        print(
            f"{group}: Images = {len(data)}, "
            f"Accuracy = {data['correct'].mean()*100:.2f}%, "
            f"Average confidence = {data['confidence'].mean()*100:.2f}%"
        )

print("\n========== THRESHOLD ANALYSIS ==========")

for threshold in [0.5, 0.6, 0.7, 0.8, 0.9]:
    selected = df[df["confidence"] >= threshold]

    if len(selected) > 0:
        print(
            f"Threshold {threshold*100:.0f}%: "
            f"{len(selected)}/{len(df)} images, "
            f"Accuracy = {selected['correct'].mean()*100:.2f}%"
        )

print("\n========== EXPECTED CALIBRATION ERROR ==========")

ece = 0

for group, data in df.groupby("confidence_group", observed=False):
    if len(data) > 0:
        ece += (len(data) / len(df)) * abs(
            data["confidence"].mean() - data["correct"].mean()
        )

print(f"ECE: {ece*100:.2f}%")
