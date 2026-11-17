import os
import pandas as pd
import io

def split_file(filepath):
    file_size = os.path.getsize(filepath)
    half_size = file_size // 2
    
    with open(filepath, 'rb') as f:
        with open(f"{filepath}.part1", 'wb') as f1:
            f1.write(f.read(half_size))
        with open(f"{filepath}.part2", 'wb') as f2:
            f2.write(f.read())
            
    print(f"split '{filepath}' into {filepath}.part1 and {filepath}.part2")

def merge_file(part1_path, part2_path, **kwargs):
    with open(part1_path, 'rb') as f1, open(part2_path, 'rb') as f2:
        combined_bytes = f1.read() + f2.read()
        
    return pd.read_csv(io.BytesIO(combined_bytes), **kwargs)

if __name__ == "__main__":
    # to split file
    split_file("all_inspections.csv")
    
    # to merge file
    # df = merge_file("inspected_restaurants.csv.part1", "inspected_restaurants.csv.part2")
    # print(df.head())
    pass