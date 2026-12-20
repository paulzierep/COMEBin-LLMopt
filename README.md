# COMEBin-LLMopt

**COMEBin-LLMopt** bins metagenomic contigs with contrastive multi-view representation
learning. It is a faster, more robust version of
[COMEBin](https://github.com/ziyewang/COMEBin) v1.1.0 by Ziye Wang et al., improved with
the help of an LLM coding agent and benchmarked against the original on fixed datasets.

COMEBin-LLMopt is not an official COMEBin release, and the COMEBin authors have not
reviewed it. It is distributed under GPL-3.0 like COMEBin. See [NOTICE.md](NOTICE.md)
for the modification notice and [CHANGELOG.md](CHANGELOG.md) for every change.

## Citation

If you use COMEBin-LLMopt, please credit **both** the COMEBin method and this version:

1. **COMEBin:** Wang, Z., You, R., Han, H. et al. Effective binning of metagenomic contigs
   using contrastive multi-view representation learning. *Nat Commun* 15, 585 (2024).
   <https://doi.org/10.1038/s41467-023-44290-z>
2. **COMEBin-LLMopt:** Zierep, P. COMEBin-LLMopt: an LLM-optimized, faster COMEBin (version 1.1.2).
   <https://github.com/paulzierep/COMEBin-LLMopt>

Please also give the version you used (`comebin-llmopt -V`).

## How COMEBin-LLMopt was made

COMEBin-LLMopt is an experiment in how well an AI coding agent can improve an established,
high-quality scientific tool. We chose COMEBin because it is one of the best metagenomic
binners available.

- **Agent:** an autonomous AI coding agent (Claude Code) runs on a de.NBI Cloud VM
  (32 AMD EPYC cores, CPU only). Paul Zierep sets the goals and steers it through GitHub issues.
- **Loop:** the agent works in a fixed loop:
  1. Profile the slowest stage.
  2. Change it on the `dev` branch and add tests (`tests/`).
  3. Run the whole pipeline against COMEBin v1.1.0 on fixed benchmark datasets (for example
     BATS medium and CAMI II human), scored with CheckM2 and, against gold standards, with AMBER.
  4. Use at least two seeds, because seed noise is about 1–2 genomes.
- **Rule:** a change is merged into `master` only if the benchmark shows it is as good or
  better. Changes that did not help, such as a lower loss temperature, were rejected, and
  that is recorded too.
- **One job at a time:** runs never overlap, so wall times are comparable.
- **Record:** every change, with its measured effect, is listed in [CHANGELOG.md](CHANGELOG.md).

## What is different from COMEBin v1.1.0

The method and default parameters are the same. Bins are the same within seed noise,
and a run takes 2.6–2.8× less time on CPUs (CAMI II human: 33 instead of 85 min;
BATS medium: 14 instead of 39 min; 32 threads).

![component measurements](benchmark/figures/components.png)

**Speed and memory**
- **InfoNCE loss:** the log-sum-exp over negatives is taken once per anchor instead of building a 30,720 × 6,139 logits matrix. The loss step is 4.5× faster and peaks 1.8 GB lower; loss, gradients and accuracy are unchanged.
- **Training batches:** the training views are already in memory, so batches are gathered directly and no DataLoader workers are forked each epoch.
- **Dropout:** CPU dropout masks come from random bytes, 4.5× faster than `bernoulli_` (17 % faster training step).
- **Coverage features:** bedGraph statistics are vectorised with NumPy, 1.7× faster.
- **CheckM gene calls:** the archaeal CheckM pass reuses the bacterial pass's Prodigal gene calls.

**New options**
- `-L INT`: bin only contigs of at least INT bp (default 1001). For large assemblies, `-L 2500` cuts run time several-fold.
- `-s INT`: random seed for reproducible runs.
- `-V`: print the version.
- gzip-compressed assemblies (`-a contigs.fa.gz`) are accepted; they are decompressed once into the output directory.
- `-T DIR`: directory for temporary files of CheckM, CheckM2, HMMER and Python (default `$TMPDIR`, else `/tmp`). Use it on cluster nodes with a small `/tmp`; CheckM's `hmmfetch` otherwise fails with "No space left on device" on large assemblies.
- `-S checkm2` and `-D PATH`: choose the final bins across all Leiden partitions with CheckM2 (see below).
- `-X`: split final bins whose marker genes show contamination (opt-in, since 1.1.0). Since 1.1.0, `-S auto` is the default selection.
- `--merge-bins` (opt-in, unreleased): after the CheckM2 selection, merge bins that look like parts of one genome (see below).
- `--strict-reproducibility` (opt-in, unreleased): the same bins on any x86-64 CPU, AMD or Intel, for the same seed (see below).
- If `-l` (temperature) is not given, it is chosen from the N50: 0.1 above 10 kb (0.07 up to 1.0.2), otherwise 0.15.

**Robustness**
- Small assemblies (≤ `-m` contigs) no longer crash. The HNSW neighbour count is capped at n − 1.
- No usable marker seeds now gives empty outputs plus `NO_BINS.txt`, and the run exits 0.
- CheckM failures now stop the run. Previously their exit codes were ignored.
- An interrupted run no longer reuses incomplete intermediate files.
- The log shows the wall time of every stage.

## Better bins: CheckM2 selection and temperature 0.1 (default since 1.1.0) and bin splitting (opt-in)

COMEBin clusters the contig embeddings with Leiden about 120 times (different resolutions and
bandwidths) and keeps the one partition with the best marker-gene score. Often a genome is binned
well in one partition and badly in the chosen one, and some final bins still merge two genomes.
COMEBin-LLMopt adds two steps after clustering. Up to 1.0.2 both were opt-in; since 1.1.0
the CheckM2 selection is the default and bin splitting stays opt-in.

**CheckM2 bin selection** (`-S checkm2`; default `-S auto`) picks the best bins from all partitions:

1. The assembly is annotated once (Prodigal in parallel, plus CheckM2's DIAMOND search).
2. Every distinct candidate bin gets CheckM2 completeness and contamination. CheckM2's own models
   run on per-bin sums of per-contig features, which matches `checkm2 predict` at r ≥ 0.995.
3. Bins are picked greedily by completeness − 4 × contamination; the contigs of a picked bin are
   removed from all other candidates, which are then rescored.
4. Leftover contigs keep their bins from the partition COMEBin chose, so viruses and plasmids that
   CheckM2 cannot score are not lost.

**Bin splitting** (`-X`, opt-in): each final bin whose
single-copy marker genes show at least 5 % contamination is re-clustered with length-weighted k-means
(k = 2–4) on its contigs' embeddings. The split is kept when it raises the sum of
completeness − 5 × contamination over the parts of at least 200 kb; smaller parts are not reported.

On CAMI II human, the CheckM2 selection recovers 24–26 gold-standard genomes at > 90 % completeness and
< 5 % contamination instead of 20–21, for 36 instead of 32 min. Adding `-X` gives 26–27, but it also
cuts low-quality bins into several small ones, so 94–98 % of the sequence is assigned instead of 99 %
and the bp-weighted AMBER F1 can drop (0.728 → 0.671 with seed 7). That is why it stays opt-in.

**Bin merging** (`--merge-bins`, opt-in, unreleased): after the CheckM2 selection, a bin picked by the
selection and one of its 5 nearest final bins (cosine of length-weighted embedding centroids ≥ 0.8, median
|log2 coverage ratio| over samples ≤ 0.3) are merged when CheckM2 scores the union at least 5 points more
complete than the better part and at most 1 point more contaminated than the worse part. On CAMI II human
it joins two genomes split about 75 % + 25 % (+1–2 genomes at > 90 % / < 5 % over seeds 42, 7, 13); on a
second gold-standard dataset it changed nothing at that level, so it stays opt-in. It adds seconds.

**Temperature 0.1** (default since 1.1.0): the contrastive-loss temperature chosen automatically for
assemblies with an N50 above 10 kb is now 0.1 instead of 0.07. Together with `-S auto`, CAMI II human gives
26–30 genomes at > 90 % / < 5 % (seeds 42, 7, 13; 25 / 24 / 26 with 0.07), an ARI of 0.84–0.85 and a
bp-weighted F1 of 0.70–0.73, with the same run time. Bins are fewer and larger.

![Gold-standard genomes recovered on CAMI II human](benchmark/figures/quality_defaults.png)

The CheckM2 selection needs [CheckM2](https://github.com/chklovski/CheckM2) and its database (`-D`, or
`checkm2 database --download`) and about 12 GB of RAM (mostly DIAMOND; since the sparse KO features, this does not grow much with assembly size). With `-S auto` (the default since 1.1.0), a run without a
working CheckM2 keeps COMEBin's selection and logs a warning; `-S checkm2` stops with an error instead.
Since 1.1.1, CheckM2 and its database are checked at the start of the run, before training: `-S auto`
prints a clear warning on stderr when it cannot use CheckM2 (again at the end of the run), `-S checkm2` stops right away,
and `comebin_res/final_selection.txt` records which selection made the final bins.
In 1.0.2, `-S checkm2` without CheckM2 falls back to the default selection with a warning.

## How COMEBin works

1. **Data augmentation:** five augmented copies of each contig are made from random subsequences, giving six views per contig.
2. **Features:** nucleotide frequency (k-mer) and coverage features for every view.
3. **Contrastive learning:** a coverage network and a combined network learn low-dimensional embeddings that put views of the same contig close together.
4. **Clustering:** Leiden community detection on the embeddings; the final bins are chosen with single-copy marker genes (CheckM).

<p align="center">
<img src="overview.png" width="550"/>
</p>

## Install

From Bioconda (the package `comebin-llmopt` is under review):

```sh
conda create -n comebin-llmopt comebin-llmopt --channel conda-forge --channel bioconda --strict-channel-priority
conda activate comebin-llmopt
```

From source:

```sh
git clone https://github.com/paulzierep/COMEBin-LLMopt.git
cd COMEBin-LLMopt
conda env create -f comebin_env.yaml        # all dependencies except PyTorch
conda activate COMEBin
python -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu   # or a CUDA build
```

Then run `COMEBin/comebin-llmopt` (or `bash COMEBin/run_comebin.sh`, which takes the same options).

For the CheckM2 bin selection (`-S checkm2`, or automatically with `-S auto` since 1.1.0), also install CheckM2 (for example `conda create -n checkm2 -c conda-forge -c bioconda checkm2`)
and put its `bin/` on the `PATH`; COMEBin-LLMopt runs the selection with CheckM2's own Python.

A Galaxy tool is under review in [tools-iuc](https://github.com/galaxyproject/tools-iuc/pull/8903).

## Run

Inputs: an assembly (FASTA) and one sorted BAM file per sample with the reads mapped to it.

```sh
comebin-llmopt -a contigs.fasta -p bam_dir/ -o out/ -t 32 -d cpu -s 42
```

Add `-S checkm2 -D /path/to/uniref100.KO.1.dmnd` for the CheckM2 bin selection (see above); since 1.1.0 it is used
automatically when CheckM2 is installed (`-D` sets its database, `-S partition` turns it off). Add `-X` to split contaminated bins.
Use `-d cuda` to train on an NVIDIA GPU, or `-d mps` on Apple silicon (untested: no Mac in our benchmarks; mixed precision is CUDA-only). `comebin-llmopt -h` lists all options. Results:

**Reproducibility.** With `-s`, a run repeated on the same machine gives the same bins. On another CPU
type, floating-point results can differ in the last digits and grow during training, so the bins can
differ within seed noise. `--strict-reproducibility` sets `MKL_CBWR=COMPATIBLE` and
`ATEN_CPU_CAPABILITY=avx2`: with an MKL build of PyTorch (`pytorch=*=cpu_mkl*`, x86-64 only) the bins were
then bit-identical on AMD EPYC Zen 2, 3, 4 and 5 and on Intel Xeon. Training takes 2–3× as long. Without
an MKL build the option has no effect and prints a warning; GPU training (`-d cuda`) is not covered.

- `out/comebin_res/comebin_res_bins/`: one FASTA file per bin. Bins under 200 kb are not reported.
- `out/comebin_res/comebin_res.tsv`: contig ID and bin.

### Making the BAM files

`COMEBin/scripts/gen_cov_file.sh` maps reads to the contigs (adapted from MetaWRAP's `binning.sh`).
In the Bioconda package it is on the `PATH` as `comebin-llmopt-gen-cov` (same options, `bwa` included), so replace
`bash COMEBin/scripts/gen_cov_file.sh` with `comebin-llmopt-gen-cov` below.
Paired reads (`reads_1.fastq reads_2.fastq ...`) are the default:

```sh
bash COMEBin/scripts/gen_cov_file.sh -a contigs.fasta -o bam_dir path_to_reads/*fastq

  -a STR          metagenomic assembly file
  -o STR          output directory (to save the coverage files)
  -b STR          directory for the bam files (optional)
  -t INT          number of threads (default=1)
  -m INT          amount of RAM available (default=4)
  -l INT          minimum contig length to bin (default=1000bp)
  --single-end    non-paired reads mode (provide *.fastq files)
  --interleaved   input read files contain interleaved paired-end reads
  -f              forward read suffix for paired reads (default="_1.fastq")
  -r              reverse read suffix for paired reads (default="_2.fastq")
```

Any other mapper works as well, as long as there is one sorted BAM file per sample.

**Precomputed coverage** (instead of BAM files): the `-p` directory may also hold one bedGraph per
sample from `bedtools genomecov -bga -ibam sample.bam` (`*.bedgraph` or `*.bg`, optionally gzipped).
Coverage is computed per contig fragment, so a contig-level table (for example from CoverM) cannot
be used.

## Tests

```sh
python -m pytest tests
```

## Bug reports

Report COMEBin-LLMopt problems at <https://github.com/paulzierep/COMEBin-LLMopt/issues>.
Contact the COMEBin authors only about COMEBin itself.

## Acknowledgements

COMEBin was developed by Ziye Wang, Ronghui You, Haitao Han, Wei Liu, Fengzhu Sun and
Shanfeng Zhu (see [Citation](#citation)).

This work was supported by the de.NBI Cloud within the German Network for Bioinformatics Infrastructure (de.NBI) and ELIXIR-DE (Forschungszentrum Jülich and W-de.NBI-001, W-de.NBI-004, W-de.NBI-008, W-de.NBI-010, W-de.NBI-013, W-de.NBI-014, W-de.NBI-016, W-de.NBI-022).

## References

1. Meyer F, Fritz A, Deng Z L, et al. Critical assessment of metagenome interpretation: the second round of challenges. *Nature Methods* 19, 429–440 (2022).
2. Parks D H, Imelfort M, Skennerton C T, et al. CheckM: assessing the quality of microbial genomes recovered from isolates, single cells, and metagenomes. *Genome Research* 25, 1043–1055 (2015).
3. UniteM: <https://github.com/dparks1134/UniteM>.
4. Pan S, Zhu C, Zhao X M, et al. A deep siamese neural network improves metagenome-assembled genomes in microbiome datasets across different environments. *Nature Communications* 13, 2326 (2022).
