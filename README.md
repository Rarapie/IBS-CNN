# IBS-CNN Pipeline

A complete, end-to-end workflow that turns **VCF files** into **kinship predictions** using computer vision.

1. [**vcf2img.py**](#vcf2imgpy) – converts VCF + sample-pair list into chromosome-wide barcode images.  
2. [**ibscnn.py**](#ibscnnpy) – classifies the generated images with a pre-trained CNN based on Identity-by-State (IBS) theory.

A separate [likelihood ratio calculator](#lrcalpy) compares genotypes directly using allele frequencies. See [Citation](#citation) for the article and BibTeX entry.

---

## Quick Start

```bash
# 1. unzip example 7z files in ./example

# 2. generate IBS barcode images
python vcf2img.py --vcf(-v) ./example/1kg_un/un.vcf --pair(-p) ./example/1kg_un/un.csv --output(-o) demo_img

# 3. run IBS-CNN
python ibscnn.py --image(-i) ./example/1kg_simulated_pedigree --model(-m) ./model/128x512_LongBarcodeCNN.pth --output(-o) demo_pred
```

---

## <a id="vcf2imgpy"></a> `vcf2img.py`

Generate IBS barcode heatmaps from a VCF and a sample-pair list.

### Installation of dependencies

```bash
pip install allel pandas numpy matplotlib seaborn
```

### Usage

```bash
python vcf2img.py -v <vcf_path> -p <pair_path> [-o <out_dir>]
```

| Flag | Default | Description |
|------|---------|-------------|
| `-v`, `--vcf` | – | Multi-sample high-density SNP VCF (chr 1–22) |
| `-p`, `--pair` | – | CSV with columns `Sample1`, `Sample2`, `label` |
| `-o`, `--out` | `./input` | Output directory for PNG files |


### Output

One PNG per pair:  
`<Sample1>_<Sample2>-<label>.png`  
- Size: 2 × 100 inches (width × height)  
- DPI: 150  
- Color encoding:  
  - 🟡 `11` – identical at both alleles 
  - 🟢 `01` – discordant at second allele  
  - 🔵 `10` – discordant at first allele
  - 🔴 `00` – discordant at both alleles    
- :boom::boom::boom: Warning: `<label>` name must exactly match the table of **Kinship Labels** below :boom::boom::boom:
---

## <a id="ibscnnpy"></a> `ibscnn.py`

IBS-CNN: classify barcode images into seven relatedness categories.

### Installation of dependencies

```bash
pip install torch torchvision pillow
```

### Usage

```bash
python ibscnn.py -i <image_dir> -m <model.pth> [-o <output.csv>]
```

| Flag | Default | Description |
|------|---------|-------------|
| `-i`, `--image` | – | Directory containing PNG barcode images |
| `-m`, `--model` | – | Trained IBS-CNN checkpoint (`.pth`) |
| `-o`, `--output` | `predictions.csv` | CSV with predictions & probabilities |

### Kinship Labels

| Label | Meaning |
|-------|---------|
| `FS`  | Full siblings |
| `UN`  | Unrelated |
| `PO`  | Parent–offspring |
| `2nd` | 2nd-degree |
| `3rd` | 3rd-degree |
| `4th` | 4th-degree |
| `5th` | 5th-degree |
---

## Pipeline Overview

```mermaid
graph LR
  VCF[.vcf] -->|vcf2img.py| PNG[barcode.png]
  CSV[pairs.csv] -->|vcf2img.py| PNG
  PNG -->|ibscnn.py| CSV2[predictions.csv]
  Model[model.pth] -->|ibscnn.py| CSV2
```

---

## Notes

- GPU is auto-detected; falls back to CPU.  
- Images that fail to load are logged with label `ERROR`.  
- Both scripts are fully self-contained—no extra training code needed for inference.

---

## <a id="lrcalpy"></a> `lr_cal.py`

[`lr_cal.py`](./lr_cal.py) calculates pairwise likelihood ratio (LR) scores for six kinship hypotheses from SNP genotypes and alternate allele frequencies. It runs independently of image generation and CNN inference. It requires neither a trained model nor a GPU.

> [!IMPORTANT]
> **VCF reading fix.** `lr_cal.py` counts the metadata lines and the `#CHROM` line, then starts at the first variant. It reports how many records it loaded and stops if the count differs from the number of nonblank data lines. Earlier versions estimated the number of lines from the header length in bytes, which could skip variants. Rerun affected inputs and [check the variant IDs](#check-the-variant-ids) before comparing results.
>
> The per-site LR formulas and the **+1 offset** on the log10 scale are unchanged. See [Output scores](#output-scores).

### Installation of dependencies

From the repository root, use a separate Python environment for the LR script. The commands below use the same Python interpreter for installation and execution. The synthetic example was tested with 64-bit Python 3.9 on Windows.

```bash
python -m pip install -r requirements-lr.txt
python lr_cal.py
```

### Usage

At the three prompts, enter these values one at a time, without quotation marks.

```text
Enter the path to the .vcf file: example/lr/demo.vcf
Enter the path to the .afreq file: example/lr/demo.afreq
Enter the analysis mode (all/stepwise/pedigree): all
```

The [synthetic VCF](./example/lr/demo.vcf) contains eight samples and two variants. The [frequency file](./example/lr/demo.afreq) assigns an alternate allele frequency of 0.5 to each variant. You should see `Loaded 2 variants from the VCF file.` In `all` mode, the script writes 28 pairs to `demo.csv` in the current working directory. The first run may take longer while Numba compiles the calculations.

### Input files

| File | Requirements |
| --- | --- |
| `.vcf` | Uncompressed, tab-delimited VCF with a `#CHROM` header, unique variant IDs, and at least two samples. Use diploid, biallelic SNPs and genotype-only sample fields such as `0/0`, `0/1`, or `1/1`. Phased calls are accepted. Missing calls and extra fields such as `GT:DP` are unsupported. |
| `.afreq` | Tab-delimited file with columns `ID` and `ALT_FREQS`. Provide one matching ID per variant, the same ALT allele orientation as the VCF, and one numeric frequency strictly between 0 and 1. An unmatched ID defaults to 0.0 in the script and can cause division by zero. |

### Pairing modes

| Mode | Pair selection | Pairs in the example |
| --- | --- | ---: |
| `all` | Every unordered pair of distinct samples | 28 |
| `stepwise` | Adjacent, non-overlapping pairs in VCF column order | 4 |
| `stepwise 4` | All pairs within each consecutive group of four. Replace `4` with any group size of at least two that divides the sample count. | 12 |
| `pedigree` | All pairs are computed, then only pairs with the same sample ID prefix before the first underscore are retained. | 4 |

### Output scores

The script writes `<VCF_basename>.csv` in the working directory. Back up any existing file with that name before rerunning the script.

| Column | Meaning |
| --- | --- |
| `Sample1`, `Sample2` | Sample IDs from the VCF header |
| `PO_CLR` | Parent–offspring score |
| `FS_CLR` | Full-sibling score |
| `2nd_CLR`, `3rd_CLR`, `4th_CLR`, `5th_CLR` | Scores for second- through fifth-degree relatives, respectively |

Each accumulator starts at `1.0`. For a relationship hypothesis $H$ and the set of sites $S$ actually read, the reported score is

$$
\mathrm{score}_H = 1 + \sum_{i \in S} \log_{10}\!\left(\mathrm{LR}_{H,i}\right).
$$

Subtract 1 from a score to recover the sum of log10 LRs, subject to CSV rounding. The script writes four significant digits.

**Worked example.** For the first pair in `demo.vcf`, both samples have genotype `0/0` at the first site. At the second site, one has `0/0` and the other has `1/1`. The [full-sibling calculation](./lr_cal.py#L186-L212) gives site LRs of 2.25 and 0.25. The combined LR is 0.5625. The CSV reports `FS_CLR` as `7.501e-01`, from `1 + log10(0.5625)`.

### Check the variant IDs

Run this check from the repository root with the same Python environment. Replace the example path with your own VCF path. Stop if the comparison fails. A match verifies the order and count of IDs read, but does not validate allele frequencies or the statistical model.

```python
from lr_cal import process_vcf

path = "example/lr/demo.vcf"
with open(path, encoding="utf-8-sig") as vcf:
    expected = [line.split("\t")[2] for line in vcf if line.strip() and not line.startswith("#")]

observed = process_vcf(path)["ID"].astype(str).tolist()
if not expected or observed != expected:
    raise ValueError(f"Variant ID mismatch. Expected {len(expected)} sites, read {len(observed)}.")
print(f"Verified {len(observed)} variant IDs in order.")
```

---

## Citation

If you use IBS-CNN or the accompanying LR script in your research, please cite the following article.

Lei F, Liang Q, Yuan X, Liu Q, Zhang Y, Xie T, Wang L, Zhu B. [IBS-CNN: a novel computer vision-based kinship classification model for high-density SNP microarray](https://doi.org/10.1007/s00414-026-03874-2). *International Journal of Legal Medicine*. 2026;140(5):2719–2735. [PubMed](https://pubmed.ncbi.nlm.nih.gov/42319452/)

<details>
<summary>BibTeX</summary>

```bibtex
@article{Lei2026IBSCNN,
  author  = {Lei, Fanzhang and Liang, Qinglin and Yuan, Xi and Liu, Qinglin and
             Zhang, Yu and Xie, Tong and Wang, Le and Zhu, Bofeng},
  title   = {{IBS-CNN}: a novel computer vision-based kinship classification model for high-density {SNP} microarray},
  journal = {International Journal of Legal Medicine},
  year    = {2026},
  volume  = {140},
  number  = {5},
  pages   = {2719--2735},
  doi     = {10.1007/s00414-026-03874-2},
  url     = {https://doi.org/10.1007/s00414-026-03874-2}
}
```

</details>
