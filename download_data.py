import os
import urllib.request

DATASETS = {
    "delaney-processed.csv": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv",
    "SAMPL.csv": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/SAMPL.csv",
    "Lipophilicity.csv": "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/Lipophilicity.csv"
}

def download_datasets(save_dir="data"):
    os.makedirs(save_dir, exist_ok=True)
    for filename, url in DATASETS.items():
        filepath = os.path.join(save_dir, filename)
        if not os.path.exists(filepath):
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(url, filepath)
            print(f" Saved to {filepath}")
        else:
            print(f"ℹ{filename} already exists in {save_dir}/, skipping.")

if __name__ == "__main__":
    download_datasets()