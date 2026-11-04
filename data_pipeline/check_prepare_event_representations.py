import h5py
import os
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

def check_h5(path):
    """Check if a single HDF5 file can be opened normally."""
    try:
        with h5py.File(path, 'r') as f:
            # Try to read key information of the file
            keys = list(f.keys())
            for key in keys:
                _ = f[key].shape  # Trigger actual reading
        return (str(path), True, None)
    except Exception as e:
        return (str(path), False, str(e))

def scan_directory(data_root, pattern="*.h5", num_workers=8):
    """Recursively scan all HDF5 files under the directory."""
    data_root = Path(data_root)
    h5_files = sorted(data_root.rglob(pattern))
    
    print(f"Found {len(h5_files)} HDF5 files under {data_root}")
    
    corrupted = []
    valid = 0
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(check_h5, f): f for f in h5_files}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Checking"):
            path, ok, err = future.result()
            if ok:
                valid += 1
            else:
                corrupted.append((path, err))
                print(f"[CORRUPTED] {path}: {err}")
    
    print(f"\n===== Summary =====")
    print(f"Total:   {len(h5_files)}")
    print(f"Valid:   {valid}")
    print(f"Corrupt: {len(corrupted)}")
    
    if corrupted:
        # Save list of corrupted files
        with open("corrupted_files.txt", "w") as fout:
            for path, err in corrupted:
                fout.write(f"{path}\t{err}\n")
        print(f"\nCorrupted file list saved to: corrupted_files.txt")
        print("You can remove or re-generate these files.")
    
    return corrupted

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python check_h5.py <data_root> [num_workers]")
        sys.exit(1)
    
    data_root = sys.argv[1]
    num_workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    corrupted = scan_directory(data_root, num_workers=num_workers)
    
    if corrupted:
        print(f"\nTo remove corrupted files:")
        print("  while read line; do f=$(echo $line | cut -f1); rm -f $f; done < corrupted_files.txt")
