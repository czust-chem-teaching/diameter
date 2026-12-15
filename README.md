# Sampling-Guided Exact Diameter Computation for Large Directed Networks via SCC-DAG Reachability Certification

This repository contains the code accompanying the manuscript

**Sampling-Guided Exact Diameter Computation for Large Directed Networks via SCC-DAG Reachability Certification**.

The target quantity is the exact maximum finite directed shortest-path distance

\[
D=\max_{u\in V}\max_{v:\,d(u,v)<\infty} d(u,v).
\]

This quantity is also called the **reachability diameter** in recent directed-graph literature. The proposed RCC framework uses sampled distance information and local expansion only to guide computation; exactness comes from safe early termination, SCC-DAG reachability-consistent certification, dynamic lower-bound updates, and exact BFS verification of all remaining unresolved candidates.

## Files

| File | Purpose |
|---|---|
| `rcc_exact_diameter.py` | Standalone implementation of the exact RCC algorithm. |
| `rcc_escape_ablation.py` | Instrumented Full-RCC run and same-SCC vs Full-RCC certificate ablation. The manuscript's reported main Full-RCC and ablation values were taken from this instrumented run. |
| `rcc_exact_diameter_sampling_sensitivity.py` | Sentinel-sampling sensitivity study for \(q=100,250,500,1000\) and seeds 2022--2026. |
| `rcc_exact_diameter_sampling_sensitivity_kthreshold.py` | Sampling sensitivity plus the paired Wiki-Talk forced-\(k\) experiment. |
| `borassi_exactsum_sweep_singlecc.py` | Diameter-oriented Borassi/ExactSumSweep-style exact reference implementation. |
| `run_exactsum_reference.py` | Convenience wrapper for the eight-network ExactSumSweep-style comparison. |
| `gpu_exhaustive_diameter.py` | Graph-generic CUDA/PyTorch exhaustive BFS validator. LiveJournal is the default example because it is the largest benchmark. |
| `requirements.txt` | CPU-side Python dependencies. |

The repository intentionally does **not** include the large SNAP edge-list files or precomputed result tables. Each experiment writes its own CSV output when executed.

## Requirements

CPU experiments require Python 3 and:

```bash
pip install -r requirements.txt
```

The GPU validator additionally requires a CUDA-enabled PyTorch installation appropriate for the local CUDA environment.

## Benchmark data

All eight networks are publicly available from the Stanford Large Network Dataset Collection (SNAP):

https://snap.stanford.edu/data/

The scripts expect whitespace-separated directed edge lists. SNAP comment lines beginning with `#` are ignored.

| Manuscript name | SNAP file | Local filename expected by scripts |
|---|---|---|
| Web-NotreDame | `web-NotreDame.txt.gz` | `web-NotreDame.txt` |
| Web-Stanford | `web-Stanford.txt.gz` | `web-Stanford.txt` |
| Web-Google | `web-Google.txt.gz` | `web-Google.txt` |
| ego-Twitter | `twitter_combined.txt.gz` | `twitter.txt` |
| Soc-LiveJournal1 | `soc-LiveJournal1.txt.gz` | `livejournal.txt` |
| Soc-Pokec | `soc-pokec-relationships.txt.gz` | `pokec.txt` |
| ego-Gplus | `gplus_combined.txt.gz` | `gplus.txt` |
| Wiki-Talk | `Wiki-Talk.txt.gz` | `WikiTalk.txt` |

After downloading, decompress and rename the files as above, or edit the corresponding file lists/command-line arguments in the scripts.

The RCC CPU programs remap node identifiers internally and collapse duplicate directed edges in the CSR representation, so reported \(M\) is the number of unique directed edges processed by the algorithm.

### Important note about SNAP's displayed “Diameter”

The diameter statistic displayed on SNAP dataset pages is not the same quantity studied in the manuscript. SNAP documents that catalogue value as a maximum **undirected** shortest-path length estimated from sampled starting nodes. The manuscript instead computes the exact finite **directed** diameter defined above. Numerical differences are therefore expected.

## Reproducing the principal RCC and ablation results

The manuscript's reported Full-RCC main-table values and certificate-ablation values were obtained from the same instrumented run:

```bash
python rcc_escape_ablation.py
```

The script writes:

```text
rcc_escape_ablation_results.csv
```

The standalone exact implementation can be run with:

```bash
python rcc_exact_diameter.py
```

It writes the main eight-network summary to:

```text
rcc_exact_results.csv
```

and automatically performs the Web-Stanford largest-WCC scope check unless the script is edited.

The standalone implementation and the instrumented ablation implementation are mathematically equivalent for exactness, but small differences in traversal count or wall-clock time may occur because of implementation/bookkeeping details.

## Sampling sensitivity

Run the four-network sensitivity study with:

```bash
python rcc_exact_diameter_sampling_sensitivity.py --sensitivity
```

Default design:

- networks: Web-Stanford, Web-Google, Soc-Pokec, Wiki-Talk;
- sentinel counts: \(q\in\{100,250,500,1000\}\);
- random seeds: 2022--2026;
- 80 runs in total.

Outputs:

```text
sampling_sensitivity_raw.csv
sampling_sensitivity_summary.csv
```

A single custom run can also be made, for example:

```bash
python rcc_exact_diameter_sampling_sensitivity.py --dataset web-Google.txt --q 250 --seed 2024
```

## Paired Wiki-Talk threshold experiment

Run the paired experiment with identical sentinel samples and forced \(k=1\) and \(k=2\):

```bash
python rcc_exact_diameter_sampling_sensitivity_kthreshold.py --wikitalk-k-threshold
```

Outputs:

```text
wikitalk_k_threshold_raw.csv
wikitalk_k_threshold_pairs.csv
wikitalk_k_threshold_summary.csv
```

## ExactSumSweep-style reference comparison

Run one network directly, for example:

```bash
python borassi_exactsum_sweep_singlecc.py web-Google.txt --output web-Google_exactsum_details.csv
```

A small built-in correctness self-test is available:

```bash
python borassi_exactsum_sweep_singlecc.py --self-test
```

Run the manuscript's eight-network reference comparison with:

```bash
python run_exactsum_reference.py
```

This creates per-network detail CSVs in `exactsum_details/` and an aggregate summary:

```text
exactsum_reference_results_new.csv
```

This is a diameter-oriented reimplementation of the principal ExactSumSweep ideas, not the original authors' optimized software.

## Independent exact validation and GPU example

The reported diameters were checked independently during development. The smaller benchmarks were checked with separate parallel exact computations. The largest benchmark, Soc-LiveJournal1, was additionally validated with the included CUDA/PyTorch exhaustive BFS program.

The GPU code is **not LiveJournal-specific**. LiveJournal is retained only as the default example because it is the largest benchmark. To validate another graph, edit `NETWORK_FILES` near the end of `gpu_exhaustive_diameter.py`.

For example, the full benchmark list is:

```python
NETWORK_FILES = [
    "web-NotreDame.txt",
    "web-Stanford.txt",
    "web-Google.txt",
    "twitter.txt",
    "livejournal.txt",
    "pokec.txt",
    "gplus.txt",
    "WikiTalk.txt",
]
```

Run:

```bash
python gpu_exhaustive_diameter.py
```

The selected-network validation results are written to:

```text
gpu_exhaustive_results.csv
```

## Expected exact diameters

For a quick check of successful runs, the exact finite directed diameters reported in the manuscript are:

| Network | Exact diameter |
|---|---:|
| Web-NotreDame | 93 |
| Web-Stanford | 753 |
| Web-Google | 51 |
| ego-Twitter | 15 |
| Soc-LiveJournal1 | 22 |
| Soc-Pokec | 18 |
| ego-Gplus | 13 |
| Wiki-Talk | 11 |

For Web-Stanford, restricting the graph to its largest weakly connected component gives diameter 580; the complete input graph has diameter 753.

## Reproducibility settings used in the main benchmark

- sentinel sample size: `500`;
- random seed: `2026`;
- maximum CPU worker processes: `14`;
- local expansion depth:

\[
k=\max\left\{1,\left\lfloor\widehat L/2\right\rfloor\right\}.
\]

The instrumented `rcc_escape_ablation.py` streams sentinel outputs and therefore does not need to retain all \(q\) reverse-distance arrays simultaneously. The standalone `rcc_exact_diameter.py` currently uses `pool.map` and collects sampled reverse-distance arrays before reduction, which may add an \(O(qn)\) memory term. This is an implementation choice and does not affect the RCC definition or exactness.
