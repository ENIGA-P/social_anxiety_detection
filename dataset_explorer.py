import os
import pandas as pd

def explore_dataset():
    dataset_path = "./dataset"
    
    print(f"Current working directory: {os.getcwd()}")
    print(f"Looking for dataset at: {dataset_path}")
    
    if not os.path.exists(dataset_path):
        print("Dataset folder not found!")
        return None
    
    files = os.listdir(dataset_path)
    print(f"Files in dataset folder: {files}")
    
    # only text files
    data_files = [f for f in files if f.endswith('.txt')]
    print(f"Data files found: {data_files}")
    
    for file_name in data_files:
        file_path = os.path.join(dataset_path, file_name)
        try:
            # Read as whitespace-separated, no header
            df = pd.read_csv(file_path, sep=r"\s+", header=None, engine="python", nrows=5)
            print(f"\nPreview of {file_name}:")
            print(df)
        except Exception as e:
            print(f"Error reading {file_name}: {e}")
            with open(file_path, "r", encoding="utf-8") as f:
                print("\nRaw lines:")
                for i, line in enumerate(f):
                    print(line.strip())
                    if i >= 4:
                        break
    
    return dataset_path

if __name__ == "__main__":
    explore_dataset()
