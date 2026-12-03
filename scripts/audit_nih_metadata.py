from pathlib import Path
import pandas as pd

CSV_PATH = Path(
    r"E:\AI-Research\datasets\NIH_ChestXray14\Data_Entry_2017_v2020.csv"
)


def main():
    print("=" * 80)
    print("NIH CHESTX-RAY14 METADATA AUDIT")
    print("=" * 80)

    df = pd.read_csv(CSV_PATH)

    print("\n=== BASIC SHAPE ===")
    print(f"Rows/images: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print("\n=== COLUMNS ===")
    for col in df.columns:
        print(f"- {col}")

    print("\n=== UNIQUE IDENTIFIERS ===")
    print(f"Unique Image Index: {df['Image Index'].nunique():,}")
    print(f"Unique Patient ID:  {df['Patient ID'].nunique():,}")

    print("\n=== VIEW POSITION ===")
    print(df["View Position"].value_counts(dropna=False).to_string())
    print("\nPercent:")
    print(
        (df["View Position"].value_counts(normalize=True, dropna=False) * 100)
        .round(2)
        .to_string()
    )

    print("\n=== SEX ===")
    print(df["Patient Sex"].value_counts(dropna=False).to_string())
    print("\nPercent:")
    print(
        (df["Patient Sex"].value_counts(normalize=True, dropna=False) * 100)
        .round(2)
        .to_string()
    )

    print("\n=== AGE ===")
    age = pd.to_numeric(df["Patient Age"], errors="coerce")

    print(age.describe().to_string())

    print(f"\nMissing age: {age.isna().sum():,}")
    print(f"Age < 0: {(age < 0).sum():,}")
    print(f"Age > 120: {(age > 120).sum():,}")

    print("\n=== MISSING VALUES ===")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if len(missing):
        print(missing.to_string())
    else:
        print("No pandas-detected missing values.")

    print("\n=== DUPLICATE IMAGE IDS ===")
    duplicate_images = df["Image Index"].duplicated().sum()
    print(f"Duplicate Image Index rows: {duplicate_images:,}")

    print("\n=== PATIENT IMAGE COUNTS ===")
    images_per_patient = df.groupby("Patient ID").size()

    print(images_per_patient.describe().to_string())
    print(f"Patients with >1 image: {(images_per_patient > 1).sum():,}")

    print("\n=== FINDING LABELS ===")
    labels = df["Finding Labels"].fillna("")

    label_counts = {}

    for label_string in labels:
        for label in label_string.split("|"):
            if label:
                label_counts[label] = label_counts.get(label, 0) + 1

    label_series = pd.Series(label_counts).sort_values(ascending=False)

    print(label_series.to_string())

    print("\n=== NUMBER OF LABELS PER IMAGE ===")
    label_count_per_image = labels.apply(
        lambda x: len([v for v in x.split("|") if v])
    )

    print(label_count_per_image.value_counts().sort_index().to_string())

    print("\n=== AP/PA × SEX ===")
    print(
        pd.crosstab(
            df["View Position"],
            df["Patient Sex"],
            margins=True,
        ).to_string()
    )

    print("\n=== AP/PA × AGE ===")
    age_by_view = (
        df.assign(_age=age)
        .groupby("View Position")["_age"]
        .agg(["count", "mean", "median", "std", "min", "max"])
    )

    print(age_by_view.to_string())

    print("\n=== AP/PA × COMMON DISEASE LABELS ===")

    common_labels = label_series.head(14).index.tolist()

    for label in common_labels:
        mask = labels.str.contains(
            rf"(^|\|){label}(\||$)",
            regex=True,
            na=False,
        )

        table = pd.crosstab(
            df["View Position"],
            mask,
        )

        print(f"\n{label}")
        print(table.to_string())

    print("\n=== PATIENT ID / VIEW POSITION OVERLAP ===")

    view_per_patient = (
        df.groupby("Patient ID")["View Position"]
        .nunique()
    )

    multi_view_patients = view_per_patient[view_per_patient > 1]

    print(
        f"Patients appearing in multiple View Positions: "
        f"{len(multi_view_patients):,}"
    )

    if len(multi_view_patients):
        print(
            "This is important: patient-level splitting is required "
            "before constructing AP/PA reference and shifted groups."
        )

    print("\n" + "=" * 80)
    print("AUDIT COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()