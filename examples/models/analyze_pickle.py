import pickle
import numpy as np
import sys
import os
import gzip
import datetime # To add timestamp to output file

# --- Helper function for logging output ---
def log_output(text, file_handle=None):
    """Prints text to console and optionally writes to a file."""
    print(text)
    if file_handle:
        try:
            file_handle.write(text + '\n')
        except Exception as e:
            # Print error related to file writing to console but continue
            print(f"[File Write Error] Could not write to log file: {e}", file=sys.stderr)


def analyze_pickle(file_path, output_filename=None): # <-- Added output_filename argument
    """
    Reads a potentially gzipped pickle file, prints/logs summary statistics,
    array shapes, and specific indices.

    Args:
        file_path (str): The path to the .pkl or .pkl.gz file.
        output_filename (str, optional): Path to the output text file.
                                         If None, output is only printed to console.
    """
    # --- Determine opener based on file extension ---
    if not os.path.exists(file_path):
        print(f"Error: File not found at {file_path}") # Use direct print for initial errors
        return

    opener = gzip.open if file_path.endswith('.gz') else open
    data = None # Initialize data to None

    # --- 1. Load the pickle file ---
    try:
        with opener(file_path, 'rb') as f:
            print(f"Attempting to load data from: {file_path} using {opener.__name__}...")
            data = pickle.load(f)
            print("Data loaded successfully.")
    except pickle.UnpicklingError as e:
        print(f"Error: Could not unpickle file {file_path}. Details: {e}")
        return
    except gzip.BadGzipFile as e:
        print(f"Error: File {file_path} could not be decompressed. Details: {e}")
        return
    except MemoryError:
         print(f"Error: Not enough memory to load the object from {file_path}.")
         return
    except EOFError as e:
         print(f"Error: Reached end of file unexpectedly while unpickling {file_path}. Details: {e}")
         return
    except Exception as e:
        print(f"An unexpected error occurred while reading {file_path}: {type(e).__name__} - {e}")
        return

    # --- Prepare output file handle ---
    outfile_handle = None
    if output_filename:
        try:
            # Open file in write mode with UTF-8 encoding
            outfile_handle = open(output_filename, 'w', encoding='utf-8')
            print(f"Logging analysis output to: {output_filename}")
            # Write a header to the log file
            now = datetime.datetime.now(datetime.timezone.utc).astimezone()
            log_output(f"Analysis Report for: {os.path.basename(file_path)}", outfile_handle)
            log_output(f"Generated on: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}", outfile_handle)
            log_output("=" * 30, outfile_handle)

        except IOError as e:
            print(f"Error: Could not open output file {output_filename} for writing: {e}")
            print("Output will only be printed to the console.")
            outfile_handle = None # Ensure handle is None if opening failed

    # --- Use 'finally' block to ensure file closure if opened ---
    try:
        # --- 2. Analyze the root object ---
        log_output("\n===== Summary of the Content =====", outfile_handle)
        obj_type = type(data)
        try:
            obj_size_mb = sys.getsizeof(data) / (1024 * 1024)
        except TypeError:
            obj_size_mb = -1
            log_output(f"Warning: Could not determine memory size for type {obj_type}", outfile_handle)

        log_output(f"Type of the root object: {obj_type}", outfile_handle)
        if obj_size_mb >= 0:
            log_output(f"Size of the object in memory: {obj_size_mb:.2f} MB", outfile_handle)

        # --- 3. Handle Dictionary Type ---
        if isinstance(data, dict):
            log_output(f"Number of keys: {len(data)}", outfile_handle)
            log_output("\n------------------------------------\n", outfile_handle)
            for key, value in data.items():
                analyze_value(key, value, outfile_handle) # Pass file handle
                log_output("\n------------------------------------\n", outfile_handle)

        # --- 4. Handle NumPy Array Type (if root is an array) ---
        elif isinstance(data, np.ndarray):
             log_output("\n------------------------------------\n", outfile_handle)
             analyze_value("Root Object (NumPy Array)", data, outfile_handle) # Pass file handle
             log_output("\n------------------------------------\n", outfile_handle)

        # --- 5. Handle Other Types ---
        else:
            log_output(f"\nRoot object is of type {obj_type}. "
                       "Specific analysis for this type is not implemented beyond summary.", outfile_handle)

    finally:
        # --- Close the output file if it was opened ---
        if outfile_handle:
            outfile_handle.close()
            print(f"Analysis complete. Output saved to: {output_filename}")


def analyze_value(key_name, value, file_handle=None): # <-- Added file_handle argument
    """Helper function to analyze a value and log output."""
    log_output(f"===== Key: {key_name} =====", file_handle)
    value_type = type(value)
    log_output(f"Type of the value: {value_type}", file_handle)

    if isinstance(value, np.ndarray):
        array_shape = value.shape # <-- Get the shape
        n = value.size
        log_output(f"Shape: {array_shape}", file_handle) # <-- Log the shape
        log_output(f"Number of elements in array: {n}", file_handle)

        if n == 0:
            log_output("Array is empty.", file_handle)
            return

        flat_value = value.flatten()

        # --- Calculate statistics on non-zero elements ("active cells") ---
        active_cells = flat_value[flat_value != 0]
        log_output("\n=== Statistics (active cells only) ===", file_handle)
        if active_cells.size > 0:
            try:
                log_output(f"Min: {np.min(active_cells)}", file_handle)
                log_output(f"Max: {np.max(active_cells)}", file_handle)
                log_output(f"Mean: {np.mean(active_cells)}", file_handle)
                log_output(f"Std Dev: {np.std(active_cells)}", file_handle)
            except Exception as e:
                 log_output(f"Could not calculate statistics: {e}", file_handle)
        else:
            log_output("No non-zero elements found.", file_handle)

        # --- Print specific indices from the flattened array ---
        log_output("\n=== Specific Indices ===", file_handle)
        if n < 1:
             log_output("Array is empty, cannot display indices.", file_handle)
             return

        # --- First 3 elements ---
        log_output("--- First 3 ---", file_handle)
        num_to_print = min(3, n)
        for i in range(num_to_print):
            log_output(f"Index {i}: {flat_value[i]}", file_handle)
        if n < 3:
             log_output(f"(Array only has {n} element(s))", file_handle)

        # --- Middle 3 elements ---
        log_output("--- Middle 3 ---", file_handle)
        if n >= 6:
            mid_start_index = (n // 2) - 1
            for i in range(3):
                current_index = mid_start_index + i
                log_output(f"Index {current_index}: {flat_value[current_index]}", file_handle)
        elif n >= 3:
             mid_start_index = max(0, (n // 2) -1)
             log_output("(Note: Middle indices might overlap first/last)", file_handle)
             for i in range(mid_start_index, min(mid_start_index + 3, n)):
                 log_output(f"Index {i}: {flat_value[i]}", file_handle)
        else:
            log_output("(Array too small for distinct middle elements)", file_handle)

        # --- Last 3 elements ---
        log_output("--- Last 3 ---", file_handle)
        if n >= 3:
            start_index = n-3
            for i in range(3):
                 current_index = start_index + i
                 log_output(f"Index {current_index}: {flat_value[current_index]}", file_handle)
        elif n > 0 :
             log_output("(Array has less than 3 elements)", file_handle)


    else:
        # Handle other value types if necessary
        try:
            size = len(value)
            log_output(f"Size/Length: {size}", file_handle)
        except TypeError:
            try:
                 val_str = str(value)
                 if len(val_str) < 100:
                     log_output(f"Value: {val_str}", file_handle)
                 else:
                     log_output(f"Value: (Object representation too large to display)", file_handle)
            except Exception:
                 log_output("Value: (Could not get string representation)", file_handle)


# --- Example Usage ---
if __name__ == "__main__":

    # --- Create a dummy GZIPPED pickle file for demonstration ---
    def create_dummy_gzipped_pickle(filename="dummy_data.pkl.gz"):
        print(f"Creating dummy GZIPPED data file: {filename}")
        # Example with a 3D shape
        nx, ny, nz = 120, 120, 79 # Slightly different shape, still ~1.1m elements
        total_cells = nx * ny * nz
        print(f"Generating array with shape ({nx}, {ny}, {nz}) = {total_cells} elements...")

        perm_array = np.random.rand(nx, ny, nz) * 0.2 # Create as 3D array
        perm_array = np.clip(perm_array, 5e-5, 1.0)
        # Add zeros (using multi-dimensional slicing for fun)
        perm_array[0:2, :, :] = 0.0 # Zero out first two X slices
        mid_x = nx // 2
        perm_array[mid_x-1:mid_x+1, :, :] = 0.0 # Zero out middle X slices
        perm_array[-2:, :, :] = 0.0 # Zero out last two X slices

        # Add ones and minimum values (flatten temporarily for easier random indexing)
        perm_flat = perm_array.ravel() # Get a flattened view (no copy if possible)
        num_ones = total_cells // 10000
        one_indices = np.random.choice(total_cells, size=num_ones, replace=False)
        zero_indices_flat = np.where(perm_flat == 0)[0]
        one_indices = np.setdiff1d(one_indices, zero_indices_flat)
        perm_flat[one_indices] = 1.0 # Modifies the original perm_array

        num_min_vals = total_cells // 10000
        min_val_indices = np.random.choice(total_cells, size=num_min_vals, replace=False)
        min_val_indices = np.setdiff1d(min_val_indices, np.where(perm_flat == 0)[0])
        min_val_indices = np.setdiff1d(min_val_indices, np.where(perm_flat == 1)[0])
        perm_flat[min_val_indices] = np.random.uniform(4.5e-5, 1e-4, size=len(min_val_indices))

        print("Array generation complete.")

        dummy_dict = {
            'permeability': perm_array, # Store the 3D array
            'porosity': np.random.rand(1000) * 0.3 + 0.05,
            'grid_dimensions': (nx, ny, nz),
            'model_name': 'ExampleModel_v3_GZ_Shape',
            'is_active': True, 'time_steps': [0.1, 0.5, 1.0, 2.0],
            'solver_settings': {'type': 'implicit', 'tolerance': 1e-6},
            'param_a': 123.45, 'param_b': 'some_string_value', 'param_c': None,
            'param_d': np.array([[1, 1], [0, 0], [1, 0]]), # 2D array example
            'param_e': list(range(5)), 'param_f': {'nested': True, 'value': 10},
            'param_g': b'byte_string'
        }

        try:
            with gzip.open(filename, 'wb') as f:
                pickle.dump(dummy_dict, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Dummy gzipped pickle file '{filename}' created successfully.")
        except Exception as e:
            print(f"Error creating dummy gzipped pickle file: {e}")

    # --- Run the analysis ---
    pickle_file_to_analyze = "2d_x_data1_allreal_nx10ny11.pkl.gz"
#    pickle_file_to_analyze = "data_train_peaceman.pkl.gz"
#    output_log_file = "js_data_train_peaceman_analysis_log.txt" # Define the output log filename
    output_log_file = "2d_x_data1_allreal_nx10ny11_analysis.txt" # Define the output log filename

    # Generate the file first
#    create_dummy_gzipped_pickle(pickle_file_to_analyze)

    print(f"\n>>> Analyzing '{pickle_file_to_analyze}'...\n")
    # Call analyze_pickle with the input and output filenames
    analyze_pickle(pickle_file_to_analyze, output_filename=output_log_file)

    # --- Optional: Clean up dummy file ---
    # import time
    # time.sleep(1)
    # if os.path.exists(pickle_file_to_analyze):
    #      try:
    #          os.remove(pickle_file_to_analyze)
    #          print(f"\nDummy file '{pickle_file_to_analyze}' removed.")
    #      except OSError as e:
    #          print(f"\nError removing dummy file '{pickle_file_to_analyze}': {e}")
