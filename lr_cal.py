import os
import sys
import pandas as pd
import numpy as np
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from numba import njit, prange
import math
from tqdm import tqdm
import psutil
import time
from datetime import timedelta

# Genotype encoding table
def get_encoder():
    _geno_encoding = {'0|0': (0, 0), '1|1': (1, 1), '0|1': (0, 1), '1|0': (1, 0),
                 '0/0': (0, 0), '1/1': (1, 1), '0/1': (0, 1), '1/0': (1, 0)}
    def encoder(gt):
        return _geno_encoding[gt]
    return encoder



def validate_files(fileA, fileB):
    """Validate the input files."""
    if not (fileA.lower().endswith('.vcf') and os.path.isfile(fileA)):
        raise ValueError("Invalid VCF file path or extension.")
    if not (fileB.lower().endswith('.afreq') and os.path.isfile(fileB)):
        raise ValueError("Invalid AFREQ file path or extension.")


def process_chunk(chunk):
    """Process a single chunk in parallel."""
    if 'ID' not in chunk.columns:
        raise ValueError("Missing ID column. Check the file format.")
    for col in chunk.columns:
        if col != 'ID':
            chunk[col] = chunk[col].astype('category')
    return chunk


def process_vcf(fileA):
    """Read a large VCF file in chunks."""
    try:
        # Step 1: Locate the data and validate the format.
        print('Reading the VCF in chunks sized according to available memory...')
        with open(fileA, 'r', encoding='utf-8-sig') as f:
            # Count physical lines, including metadata and the #CHROM row.
            for header_lines, line in enumerate(f, start=1):
                if line.startswith('##'):
                    continue
                if line.startswith('#CHROM\t'):
                    col_names = line.rstrip('\r\n').split('\t')
                    break
                raise ValueError("Invalid VCF: expected a #CHROM header before the data.")
            else:
                raise ValueError("Invalid VCF: missing #CHROM header.")

            if len(col_names) < 9:
                raise ValueError("Incomplete VCF: at least 9 columns are required.")
            total_lines = sum(1 for line in f if not line.isspace())
            if not total_lines:
                raise ValueError("The VCF contains no variant records.")

        # Step 2: Set the chunk size based on available memory.
        mem_available = psutil.virtual_memory().available
        chunk_size = max(1000, int(mem_available / (1024 ** 2) * 0.3))

        # Define the column types and columns to read.
        dtype_dict = {'ID': 'category'}
        usecols = ['ID'] + col_names[9:] if len(col_names) > 9 else ['ID']

        # Read the file in chunks.
        chunks = []
        with pd.read_csv(
                fileA,
                sep='\t',
                header=None,
                names=col_names,
                skiprows=header_lines,
                usecols=usecols,
                dtype=dtype_dict,
                na_filter=False,
                engine='c',
                chunksize=chunk_size,
                memory_map=True
        ) as reader:

            total_chunks = math.ceil(total_lines / chunk_size)  # Estimate the total number of chunks.

            # Configure the thread pool.
            max_workers = min(4, os.cpu_count())  # Limit the number of concurrent threads.
            executor = ThreadPoolExecutor(max_workers=max_workers)
            futures = []

            pbar = tqdm(
                total=total_chunks,
                desc="Reading VCF chunks",
                unit="chunk",
                bar_format="{l_bar}{bar:40}{r_bar}"
            )

            for chunk in reader:
                # Submit the chunk for parallel processing.
                future = executor.submit(process_chunk, chunk)
                futures.append(future)
                pbar.update(1)

            # Collect the processed chunks.
            chunks = [future.result() for future in futures]

            pbar.close()
            executor.shutdown(wait=True)

        vcf_df = pd.concat(chunks, ignore_index=True)
        if len(vcf_df) != total_lines:
            raise ValueError(f"Expected {total_lines} variants, read {len(vcf_df)}.")
        print(f"Loaded {len(vcf_df)} variants from the VCF file.")
        return vcf_df
    except Exception as e:
        raise ValueError(f"Failed to process the VCF file: {str(e)}") from e


def process_afreq(fileB):
    """Read alternate allele frequencies by variant ID."""
    cols = ['ID', 'ALT_FREQS']
    return pd.read_csv(fileB, sep='\t', usecols=cols).set_index('ID')['ALT_FREQS'].to_dict()


def generate_pairs(samples, mode):
    """Generate sample pairs for the selected mode."""
    # Parse the pairing mode.
    if mode == 'all' or mode == 'pedigree':
        n_groups = 1
        group_size = len(samples)
    else:
        mode_parts = mode.split()
        if mode_parts[0] == 'stepwise':
            n = int(mode_parts[1]) if len(mode_parts) > 1 else 2
            if len(samples) % n != 0:
                raise ValueError(f"The sample count ({len(samples)}) must be divisible by {n}.")
            group_size = n
            n_groups = len(samples) // n
        else:
            raise ValueError("Enter a valid analysis mode (all, stepwise, or pedigree).")

    # Yield combinations one group at a time.
    for i in range(n_groups):
        group = samples[i * group_size: (i + 1) * group_size]
        yield from combinations(group, 2)


@njit(fastmath=True, parallel=True)
def vectorized_lr_calculation(geno_matrix, alt_freqs):
    """Calculate likelihood ratios for all sample pairs in parallel."""
    n_pairs, n_sites = geno_matrix.shape[0], geno_matrix.shape[1]
    results = np.ones((n_pairs, 6), dtype=np.float64)  # One column per relationship category.

    for p in prange(n_pairs):
        # Initialize the accumulators.
        po_clr = 1.0
        fs_clr = 1.0
        second_clr = 1.0
        third_clr = 1.0
        fourth_clr = 1.0
        fifth_clr = 1.0

        for site in range(n_sites):
            # Extract both genotypes at this site.
            a1 = geno_matrix[p, site, 0, 0]
            a2 = geno_matrix[p, site, 0, 1]
            b1 = geno_matrix[p, site, 1, 0]
            b2 = geno_matrix[p, site, 1, 1]

            # Get the allele frequencies at this site.
            alt_fq = alt_freqs[site]
            ref_fq = 1.0 - alt_fq

            # Calculate the allele match indicators.
            k1 = int(a1 == b1)
            k2 = int(a2 == b1)
            k3 = int(a1 == b2)
            k4 = int(a2 == b2)

            # Handle pairs with no shared alleles at this site.
            if (k1 + k2 + k3 + k4) == 0:
                po_lr = 0.001 / (ref_fq * alt_fq)
                fs_lr = 0.25
                second_lr = 0.5
                third_lr = 0.75
                fourth_lr = 0.875
                fifth_lr = 0.9375
            else:
                # Determine the frequencies of the two alleles.
                a_fq = ref_fq if b1 == 0 else alt_fq
                b_fq = ref_fq if b2 == 0 else alt_fq

                # Calculate the LR for each relationship category.
                sum_k12 = k1 + k2
                sum_k34 = k3 + k4
                prod_k = k1 * k4 + k2 * k3

                po_lr = sum_k12 / (4 * a_fq) + sum_k34 / (4 * b_fq)
                fs_lr = 0.25 + sum_k12 / (8 * a_fq) + sum_k34 / (8 * b_fq) + prod_k / (8 * a_fq * b_fq)
                second_lr = 0.5 + sum_k12 / (8 * a_fq) + sum_k34 / (8 * b_fq)
                third_lr = 0.75 + sum_k12 / (16 * a_fq) + sum_k34 / (16 * b_fq)
                fourth_lr = 0.875 + sum_k12 / (32 * a_fq) + sum_k34 / (32 * b_fq)
                fifth_lr = 0.9375 + sum_k12 / (64 * a_fq) + sum_k34 / (64 * b_fq)

            # Accumulate the log10 likelihood ratios.
            po_clr += math.log10(po_lr)
            fs_clr += math.log10(fs_lr)
            second_clr += math.log10(second_lr)
            third_clr += math.log10(third_lr)
            fourth_clr += math.log10(fourth_lr)
            fifth_clr += math.log10(fifth_lr)

        # Store the results for this pair.
        results[p, 0] = po_clr
        results[p, 1] = fs_clr
        results[p, 2] = second_clr
        results[p, 3] = third_clr
        results[p, 4] = fourth_clr
        results[p, 5] = fifth_clr

    return results


def parallel_calculation(vcf_df, afreq_dict, pair_chunks):
    """Process batches of sample pairs in parallel."""
    # Get the sample list.
    samples = vcf_df.columns[1:].values.tolist()

    # Convert genotypes to a numeric array.
    geno_matrix = np.zeros((len(samples), len(vcf_df), 2), dtype=np.uint8)
    print('Converting genotypes to a numeric array...')

    encoder = get_encoder()

    # Encode each genotype and check for invalid values.
    for sample_idx, sample_col in enumerate(vcf_df.columns[1:]):
        for site_idx, genotype in enumerate(vcf_df[sample_col]):
            try:
                geno_matrix[sample_idx, site_idx] = encoder(genotype)
            except KeyError:
                raise ValueError(f"Invalid genotype: {genotype} (sample: {sample_col}, site: {vcf_df['ID'].iloc[site_idx]})")

    # Prepare the allele frequency array.
    alt_freqs = np.array([afreq_dict.get(id_, 0.0) for id_ in vcf_df['ID']], dtype=np.float64)

    with ProcessPoolExecutor() as executor:
        # Initialize the progress bar.
        progress_bar = tqdm(
            total=len(pair_chunks),
            desc='Computing likelihood ratios',
            bar_format='{l_bar}{bar:40}{r_bar}'
        )

        # Submit the tasks.
        futures = []
        for chunk in pair_chunks:
            # Look up the sample indices for each pair.
            pair_indices = [(samples.index(p1), samples.index(p2)) for p1, p2 in chunk]

            # Build the paired genotype array in advance.
            pair_matrix = np.zeros((len(pair_indices), len(vcf_df), 2, 2), dtype=np.uint8)
            for pair_idx, (i, j) in enumerate(pair_indices):
                pair_matrix[pair_idx, :, 0, :] = geno_matrix[i, :, :]
                pair_matrix[pair_idx, :, 1, :] = geno_matrix[j, :, :]

            futures.append(executor.submit(vectorized_lr_calculation, pair_matrix, alt_freqs))

        # Collect the results and track progress.
        results = []
        for future in futures:
            results.append(future.result())
            progress_bar.update(1)  # Update the progress bar.
            progress_bar.refresh()  # Refresh the display.

        progress_bar.close()  # Close the progress bar.

        return np.vstack(results)


def main():
    """Run the analysis."""

    # Start the timer.
    start_time = time.perf_counter()

    # Read the input paths and analysis mode.
    fileA = input("Enter the path to the .vcf file: ").strip()
    fileB = input("Enter the path to the .afreq file: ").strip()
    mode = input("Enter the analysis mode (all/stepwise/pedigree): ").strip().lower()

    # Validate the input files.
    validate_files(fileA, fileB)

    try:
        # Read both files in parallel.
        with ProcessPoolExecutor(max_workers=2) as executor:
            vcf_future = executor.submit(process_vcf, fileA)
            afreq_future = executor.submit(process_afreq, fileB)

            vcf_df = vcf_future.result()
            afreq_dict = afreq_future.result()
            print("Validating files...")
    except Exception as e:
        print(f"Error processing input files: {str(e)}")
        sys.exit(1)

    print("File validation complete.")

    # Prepare sample pairs for batching.
    samples = vcf_df.columns[1:].tolist()
    all_pairs = list(generate_pairs(samples, mode))

    print("Pairing samples...")

    # Split the pairs into batches of 1,000.
    chunk_size = 1000
    pair_chunks = [all_pairs[i:i + chunk_size] for i in range(0, len(all_pairs), chunk_size)]

    print("Initializing parallel computation...")

    # Run the calculations in parallel.
    lr_matrix = parallel_calculation(vcf_df, afreq_dict, pair_chunks)

    # Combine the results.
    result_df = pd.DataFrame({
        'Sample1': [p[0] for p in all_pairs],
        'Sample2': [p[1] for p in all_pairs],
        'PO_CLR': lr_matrix[:, 0],
        'FS_CLR': lr_matrix[:, 1],
        '2nd_CLR': lr_matrix[:, 2],
        '3rd_CLR': lr_matrix[:, 3],
        '4th_CLR': lr_matrix[:, 4],
        '5th_CLR': lr_matrix[:, 5]
    })

    if mode == 'pedigree':
        # Extract the prefix before the first underscore.
        split_fn = lambda s: s.split('_', 1)[0]
        mask = result_df['Sample1'].apply(split_fn) == result_df['Sample2'].apply(split_fn)
        result_df = result_df[mask].reset_index(drop=True)

    # Write the output file.
    base_name = os.path.splitext(os.path.basename(fileA))[0]
    output_path = f"{base_name}.csv"
    result_df.to_csv(output_path, index=False, float_format='%.3e')
    print(f"Analysis complete. Results saved to: {os.path.abspath(output_path)}")

    total_time = time.perf_counter() - start_time
    print(f"Total runtime: {timedelta(seconds=total_time)}")

if __name__ == "__main__":
    main()