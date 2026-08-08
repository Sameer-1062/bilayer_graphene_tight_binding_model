import json
import numpy as np
from pathlib import Path



def convert_npy_to_json(npy_filename, json_filename):
    """Loads a binary .npy file and saves it as a beautifully indented JSON file."""
    # 1. Load the binary data back into a numpy array
    numpy_array = np.load(npy_filename)

    # 2. Convert it back into a standard Python nested list
    nested_list = numpy_array.tolist()

    # 3. Save as human-readable JSON
    with open(json_filename, "w", encoding="utf-8") as file:
        json.dump(nested_list, file, indent=4)

    print(f"Successfully converted {npy_filename} to {json_filename}!")


def check_path(path_str):
    """
    Checks if the given path exists and is writable. Raises an error if not.
    """

    # Define paths safely
    output_dir = Path(path_str).resolve()  # Resolve to absolute path for clarity
    output_file = output_dir / "test_write_permission.tmp"  # Temporary file for write test

    # --- PRE-FLIGHT CHECK (Run before the loop) ---
    try:
        # 1. Ensure the directory exists (creates it automatically if it's missing)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 2. Test write permissions by creating and instantly deleting a dummy file
        test_file = output_dir / ".write_test"
        test_file.write_text("permission check")
        test_file.unlink()
        
        print(f"Pre-flight check passed: '{output_dir}' is verified and writable.")
    except Exception as e:
        raise RuntimeError(f"Storage Error: Cannot write to '{output_dir}'. Check permissions or path. Details: {e}")