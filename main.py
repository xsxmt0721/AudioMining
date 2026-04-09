import os
from dotenv import load_dotenv

load_dotenv()

if __name__ == "__main__":
    data_dir = os.getenv("DATA_DIR")
    print(f"Data directory: {data_dir}")
