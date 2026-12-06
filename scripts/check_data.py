from src.data.data_loader import load_data


def main():

    df = load_data()

    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isna().sum())


if __name__ == "__main__":
    main()