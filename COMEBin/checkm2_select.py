"""CheckM2-guided final-bin selection for COMEBin-LLMopt.

COMEBin builds many Leiden partitions and by default keeps the single partition with the best
marker-gene score. This module instead picks bins across all partitions:

1. Annotate the assembly once: Prodigal (-p meta, parallel over contig chunks) and DIAMOND
   against the CheckM2 database with CheckM2's settings.
2. CheckM2 features are sums over a bin's proteins, so every candidate bin (each distinct bin of
   at least --min_bin_bp in any partition) gets CheckM2 completeness / contamination by summing
   per-contig features and applying CheckM2's own models.
3. Greedy: take the bin with the best completeness - weight * contamination (ties: larger bin),
   remove its contigs from all other candidates, rescore those, repeat while the best bin has
   completeness >= --min_comp.
4. Fill: contigs not yet used keep their bin from the base partition (the one COMEBin's marker
   score picked), so bins CheckM2 cannot score (viruses, plasmids) are kept.
5. Optional (--merge, off by default): join final bins that look like parts of one genome
   (close embeddings, same coverage, CheckM2 completeness of the union clearly higher and
   contamination not); see merge_bins.

Runs in a Python environment with CheckM2 installed; COMEBin calls it as a subprocess.

usage: checkm2_select.py --contigs F --ids IDS.txt --results LIST.txt --base BASE.labels.npy
                         --out OUT.labels.npy --cache DIR [--threads N] [--weight 4] [--db PATH]
                         [--merge --merge_emb EMB.npy --merge_cov COV.npy]
Writes OUT.labels.npy: one int32 label per contig in IDS order. Contigs left unbinned get
labels of their own, so the usual minimum-bin-size filter decides about them.
"""
import argparse
import heapq
import logging
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse

AA = 'ACDEFGHIKLMNPQRSTVWY'


def read_fasta(path):
    name, seq = None, []
    with open(path) as fh:
        for line in fh:
            if line.startswith('>'):
                if name is not None:
                    yield name, ''.join(seq)
                name, seq = line[1:].split()[0], []
            else:
                seq.append(line.strip())
    if name is not None:
        yield name, ''.join(seq)


def greedy_select(bins, lengths, quality_many, weight=4.0, min_bin_bp=200000, min_comp=50.0):
    """Pick non-overlapping bins from overlapping candidates.

    bins: list of sets of contig IDs (modified in place); lengths: dict contig -> bp;
    quality_many: function(list of sets) -> list of (completeness, contamination) in percent.
    Returns the selected bins (list of sets) and the set of used contigs.
    """
    member = defaultdict(list)
    for i, b in enumerate(bins):
        for c in b:
            member[c].append(i)
    version = [0] * len(bins)
    heap = []

    def push(idx):
        for i, (comp, cont) in zip(idx, quality_many([bins[i] for i in idx])):
            size = sum(lengths[c] for c in bins[i])
            heapq.heappush(heap, (-(comp - weight * cont), -size, i, comp, version[i]))

    push(list(range(len(bins))))
    used, chosen = set(), []
    while heap:
        _, _, i, comp, ver = heapq.heappop(heap)
        if ver != version[i] or not bins[i]:
            continue
        if comp < min_comp:
            break
        chosen.append(set(bins[i]))
        used |= bins[i]
        touched = {j for c in bins[i] for j in member[c]}
        bins[i] = set()
        rescore = []
        for j in touched:
            if not bins[j]:
                continue
            bins[j] -= used
            version[j] += 1
            if bins[j] and sum(lengths[c] for c in bins[j]) >= min_bin_bp:
                rescore.append(j)
            else:
                bins[j] = set()
        if rescore:
            push(rescore)
    return chosen, used


def final_labels(contig_ids, chosen, used, base_labels):
    """Selected bins first, then base-partition bins of the unused contigs, then singletons."""
    labels = np.full(len(contig_ids), -1, dtype=np.int64)
    index = {c: k for k, c in enumerate(contig_ids)}
    for k, b in enumerate(chosen):
        for c in b:
            labels[index[c]] = k
    offset = len(chosen)
    base = np.asarray(base_labels, dtype=np.int64)
    free = labels < 0
    _, remap = np.unique(base[free], return_inverse=True)
    labels[free] = offset + remap
    return labels


def merge_bins(bins, chosen, quality_many, emb, cov, lengths, k=5, min_sim=0.8, max_cov_log2=0.3,
               min_gain=5.0, max_cont=1.0):
    """Gated merge of final bins that look like parts of one genome (opt-in, --merge).

    bins: list of lists of row indices (final bins); chosen: per bin, True if the greedy picked it;
    quality_many: function(list of lists) -> list of (completeness, contamination);
    emb: rows x dim embeddings (any scale), cov: rows x samples mean coverage, lengths: per-row bp.
    A pair is tested when one part was picked by the greedy, it is among the other's k nearest bins by
    cosine of length-weighted embedding centroids, the cosine is >= min_sim and the median over samples
    of |log2 coverage ratio| is <= max_cov_log2. It merges when CheckM2 completeness of the union rises
    by >= min_gain over the better part and contamination by <= max_cont over the worse part. Largest
    gain first, then all pairs are tested again, until none qualifies.
    Returns the merged bins and a list of (quality_i, quality_j, quality_union, cosine, cov_log2).
    """
    emb = np.asarray(emb, dtype=np.float64)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    cov = np.asarray(cov, dtype=np.float64)
    lengths = np.asarray(lengths, dtype=np.float64)
    bins = [list(b) for b in bins]
    chosen = list(chosen)
    quality = list(quality_many(bins))

    def centroid(b):
        v = (emb[b] * lengths[b, None]).sum(0)
        return v / max(np.linalg.norm(v), 1e-12)

    def mean_cov(b):
        return (cov[b] * lengths[b, None]).sum(0) / lengths[b].sum()

    merges = []
    while len(bins) > 1:
        cen = np.array([centroid(b) for b in bins])
        mc = np.array([mean_cov(b) for b in bins])
        sim = cen @ cen.T
        np.fill_diagonal(sim, -np.inf)
        pairs = {}
        for i in range(len(bins)):
            for j in np.argsort(-sim[i], kind='stable')[:k]:
                j = int(j)
                if sim[i, j] < min_sim or not (chosen[i] or chosen[j]):
                    continue
                lr = float(np.median(np.abs(np.log2((mc[i] + 1e-3) / (mc[j] + 1e-3)))))
                if lr <= max_cov_log2:
                    pairs[(min(i, j), max(i, j))] = (float(sim[i, j]), lr)
        if not pairs:
            break
        keys = sorted(pairs)
        best = None
        for (i, j), (comp, cont) in zip(keys, quality_many([bins[i] + bins[j] for i, j in keys])):
            (ci, ki), (cj, kj) = quality[i], quality[j]
            gain = comp - max(ci, cj)
            if gain >= min_gain and cont - max(ki, kj) <= max_cont and (best is None or gain > best[0]):
                best = (gain, i, j, comp, cont)
        if best is None:
            break
        _, i, j, comp, cont = best
        merges.append((quality[i], quality[j], (comp, cont)) + pairs[(i, j)])
        bins[i] += bins[j]
        quality[i] = (comp, cont)
        chosen[i] = True
        del bins[j], quality[j], chosen[j]
    return bins, merges


def merge_final_labels(labels, n_chosen, row_lengths, min_bin_bp, quality_many, emb, cov, **gate):
    """Apply merge_bins to the final labels (bins >= min_bin_bp take part; labels < n_chosen are the
    greedy's bins). Merged bins take the smaller label. Returns new labels and the merges."""
    labels = np.asarray(labels).copy()
    row_lengths = np.asarray(row_lengths)
    groups = defaultdict(list)
    for r, lab in enumerate(labels):
        groups[int(lab)].append(r)
    keys = [lab for lab in sorted(groups) if row_lengths[groups[lab]].sum() >= min_bin_bp]
    bins, merges = merge_bins([groups[lab] for lab in keys], [lab < n_chosen for lab in keys], quality_many,
                              emb, cov, row_lengths, **gate)
    for b in bins:
        labels[b] = labels[b].min()
    return labels, merges


def membership(index, bins):
    """Sparse bins x rows indicator matrix; contigs without a row (no proteins) are skipped.

    index: dict contig -> row. `membership(...) @ features` sums each bin's per-contig rows.
    """
    rows, cols = [], []
    for i, b in enumerate(bins):
        idx = [index[c] for c in b if c in index]
        rows += [i] * len(idx)
        cols += idx
    return sparse.csr_matrix((np.ones(len(rows)), (np.asarray(rows, dtype=np.int64),
                                                   np.asarray(cols, dtype=np.int64))),
                             shape=(len(bins), len(index)))


def bin_sums(member, matrix):
    """Per-bin sums of matrix (dense or sparse) rows as a dense float64 array."""
    out = member @ matrix
    return (out.toarray() if sparse.issparse(out) else np.asarray(out)).astype(float, copy=False)


def load_features(path):
    """Read the per-contig feature cache written by Annotation._features."""
    d = np.load(path, allow_pickle=False)
    ko = sparse.csr_matrix((d['ko_data'], d['ko_indices'], d['ko_indptr']), shape=tuple(d['ko_shape']))
    return d['contigs'].tolist(), d['meta'], ko, d['kos'].tolist()


class Annotation:
    """Per-contig CheckM2 base features from one annotation of the assembly.

    The per-contig KO counts are a sparse matrix: as a dense contigs x ~20,000 KO array they
    took 4 bytes x 20,000 per contig (about 80 GB per million contigs).
    """

    def __init__(self, contigs, cache, threads, db=None):
        from checkm2 import keggData
        from checkm2.defaultValues import DefaultValues
        from checkm2.fileManager import DiamondDB
        cache = Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        feats = cache / 'contig_features_sparse.npz'
        if not feats.exists():
            faa = cache / 'proteins.faa'
            if (cache / 'contig_features.npz').exists():
                logging.getLogger('checkm2_select').info(
                    'Ignoring contig_features.npz (dense cache of an older version, can be deleted); '
                    'building contig_features_sparse.npz%s.',
                    ' from the cached proteins and DIAMOND hits' if faa.exists() else '')
            if not faa.exists():
                self._prodigal(contigs, cache, faa, threads)
            hits = cache / 'diamond.tsv'
            if not hits.exists():
                tmp = cache / 'diamond.tsv.tmp'
                subprocess.run(
                    ['diamond', 'blastp', '--outfmt', '6', '--max-target-seqs', '1', '--query', str(faa),
                     '-o', str(tmp), '--threads', str(threads), '--db', db or DiamondDB().get_DB_location(),
                     '--query-cover', str(DefaultValues.DIAMOND_QUERY_COVER),
                     '--subject-cover', str(DefaultValues.DIAMOND_SUBJECT_COVER),
                     '--id', str(DefaultValues.DIAMOND_PERCENT_ID), '--evalue', str(DefaultValues.DIAMOND_EVALUE),
                     '--block-size', '2', '--tmpdir', os.environ.get('TMPDIR', '/tmp'), '--quiet'], check=True)
                tmp.rename(hits)
            kos = list(keggData.KeggCalculator().return_default_values_from_category('KO_Genes').keys())
            self._features(faa, hits, kos, feats)
        contigs, self.meta, self.ko, self.kos = load_features(feats)
        self.index = {c: i for i, c in enumerate(contigs)}

    @staticmethod
    def _prodigal(contigs, cache, faa, threads):
        # prodigal -p meta treats every contig on its own, so chunks give the same genes.
        chunks = [cache / f'chunk_{i}.fa' for i in range(max(1, threads))]
        handles = [open(c, 'w') for c in chunks]
        sizes = [0] * len(chunks)
        for name, seq in sorted(read_fasta(contigs), key=lambda x: -len(x[1])):
            k = sizes.index(min(sizes))
            sizes[k] += len(seq)
            handles[k].write(f'>{name}\n{seq}\n')
        for h in handles:
            h.close()
        procs = [subprocess.Popen(['prodigal', '-p', 'meta', '-q', '-m', '-g', '11', '-a', f'{c}.faa',
                                   '-i', str(c), '-o', os.devnull, '-f', 'gff']) for c in chunks]
        failed = [p.wait() for p in procs]
        if any(failed):
            raise RuntimeError('prodigal failed')
        tmp = Path(f'{faa}.tmp')
        with open(tmp, 'w') as out:
            for c in chunks:
                with open(f'{c}.faa') as fh:
                    out.write(fh.read())
                os.remove(f'{c}.faa')
                os.remove(c)
        tmp.rename(faa)

    @staticmethod
    def _features(faa, hits, kos, out):
        ko_index = {k: i for i, k in enumerate(kos)}
        ko_of = {}
        with open(hits) as fh:
            for line in fh:
                f = line.split('\t')
                ko = f[1].split('~', 1)[1] if '~' in f[1] else None
                if ko in ko_index:
                    ko_of[f[0]] = ko_index[ko]
        meta = defaultdict(lambda: np.zeros(22))
        kcount = defaultdict(lambda: defaultdict(int))
        for pid, seq in read_fasta(faa):
            c = pid.rsplit('_', 1)[0]
            v = meta[c]
            for j, a in enumerate(AA):
                v[j] += seq.count(a)
            v[20] += len(seq)
            v[21] += 1
            if pid in ko_of:
                kcount[c][ko_of[pid]] += 1
        names = sorted(meta)
        rows, cols, vals = [], [], []
        for i, c in enumerate(names):
            for j, n in kcount.get(c, {}).items():
                rows.append(i)
                cols.append(j)
                vals.append(n)
        K = sparse.csr_matrix((np.asarray(vals, dtype=np.float32),
                               (np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64))),
                              shape=(len(names), len(kos)))
        tmp = Path(f'{out}.tmp.npz')
        # reshape: an assembly without proteins still gives a (0, 22) meta matrix
        np.savez_compressed(tmp, contigs=np.array(names), meta=np.array([meta[c] for c in names]).reshape(-1, 22),
                            ko_data=K.data, ko_indices=K.indices, ko_indptr=K.indptr,
                            ko_shape=np.array(K.shape), kos=np.array(kos))
        tmp.rename(out)


class Scorer:
    """CheckM2 completeness / contamination for many bins (CheckM2 'auto' model choice)."""

    def __init__(self, annotation, threads):
        import pandas as pd
        from checkm2 import keggData, modelPostprocessing, modelProcessing
        self.pd, self.a = pd, annotation
        self.kegg = keggData.KeggCalculator()
        self.model = modelProcessing.modelProcessor(threads)
        self.post = modelPostprocessing.modelProcessor(threads)

    def _vectors(self, bins):
        a, pd = self.a, self.pd
        member = membership(a.index, bins)
        meta = bin_sums(member, a.meta)
        ko = bin_sums(member, a.ko)
        ko_genes = pd.DataFrame(ko, columns=a.kos)
        ko_genes['Name'] = [str(i) for i in range(len(bins))]
        feats = pd.concat([ko_genes,
                           self.kegg.calculate_KO_group('KO_Pathways', ko_genes.copy()),
                           self.kegg.calculate_module_completeness(ko_genes.copy()),
                           self.kegg.calculate_KO_group('KO_Categories', ko_genes.copy())], axis=1)
        del feats['Name']
        return np.hstack([meta, feats.values.astype(float)])

    def __call__(self, bins, chunk=500):
        out = []
        for s in range(0, len(bins), chunk):
            X = self._vectors(bins[s:s + chunk])
            g_comp, g_cont = self.model.run_prediction_general(X)
            s_comp, scaled = self.model.run_prediction_specific(X, len(self.a.kos) + 22)
            comp, cont, _, _ = self.post.calculate_general_specific_ratio(X[:, 20], scaled, g_comp, g_cont, s_comp)
            out += list(zip(np.asarray(comp, float).tolist(), np.asarray(cont, float).tolist()))
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--contigs', required=True)
    p.add_argument('--ids', required=True, help='contig IDs, one per line, in label order')
    p.add_argument('--results', required=True, help='Leiden *.labels.npy files, one path per line')
    p.add_argument('--base', required=True, help='labels.npy of the partition picked by marker score')
    p.add_argument('--out', required=True)
    p.add_argument('--cache', required=True, help='directory for the annotation (reused if present)')
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--weight', type=float, default=4.0)
    p.add_argument('--min_bin_bp', type=int, default=200000)
    p.add_argument('--min_comp', type=float, default=50.0)
    p.add_argument('--db', help='CheckM2 DIAMOND database (default: CheckM2 configuration)')
    p.add_argument('--merge', action='store_true',
                   help='after the selection, merge bins that look like parts of one genome (gated, see merge_bins)')
    p.add_argument('--merge_emb', help='--merge: embeddings.npy, one row per contig in IDS order')
    p.add_argument('--merge_cov', help='--merge: mean coverage .npy, contigs x samples in IDS order')
    p.add_argument('--merge_k', type=int, default=5)
    p.add_argument('--merge_min_sim', type=float, default=0.8)
    p.add_argument('--merge_max_cov_log2', type=float, default=0.3)
    p.add_argument('--merge_min_gain', type=float, default=5.0)
    p.add_argument('--merge_max_cont', type=float, default=1.0)
    a = p.parse_args()
    if a.merge and not (a.merge_emb and a.merge_cov):
        p.error('--merge needs --merge_emb and --merge_cov')
    # prodigal and diamond come with CheckM2: use the tools of this interpreter's environment first.
    os.environ['PATH'] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get('PATH', '')
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
    log = logging.getLogger('checkm2_select')

    ids = [line.strip() for line in open(a.ids)]
    lengths = {n: len(s) for n, s in read_fasta(a.contigs)}
    missing = [c for c in ids if c not in lengths]
    if missing:
        sys.exit(f'{len(missing)} contig IDs are not in {a.contigs}, e.g. {missing[0]}')

    log.info('Annotate the assembly for CheckM2 (cache: %s).', a.cache)
    annotation = Annotation(a.contigs, a.cache, a.threads, a.db)
    logging.getLogger().setLevel(logging.WARNING)  # CheckM2 logs every prediction batch
    scorer = Scorer(annotation, a.threads)
    logging.getLogger().setLevel(logging.INFO)

    seen, bins = set(), []
    for path in [line.strip() for line in open(a.results) if line.strip()]:
        groups = defaultdict(set)
        for lab, c in zip(np.load(path), ids):
            groups[int(lab)].add(c)
        for g in groups.values():
            key = frozenset(g)
            if key not in seen and sum(lengths[c] for c in g) >= a.min_bin_bp:
                seen.add(key)
                bins.append(set(g))
    log.info('Candidate bins (distinct, >= %d bp): %d.', a.min_bin_bp, len(bins))
    chosen, used = greedy_select(bins, lengths, scorer, a.weight, a.min_bin_bp, a.min_comp)
    labels = final_labels(ids, chosen, used, np.load(a.base))
    if a.merge:
        emb, cov = np.load(a.merge_emb), np.load(a.merge_cov)
        if emb.shape[0] != len(ids) or cov.shape[0] != len(ids):
            sys.exit(f'--merge: {emb.shape[0]} embedding and {cov.shape[0]} coverage rows for {len(ids)} contigs')
        labels, merges = merge_final_labels(
            labels, len(chosen), [lengths[c] for c in ids], a.min_bin_bp,
            lambda bins: scorer([[ids[r] for r in b] for b in bins]), emb, cov,
            k=a.merge_k, min_sim=a.merge_min_sim, max_cov_log2=a.merge_max_cov_log2,
            min_gain=a.merge_min_gain, max_cont=a.merge_max_cont)
        for qi, qj, qu, sim, lr in merges:
            log.info('Merged bins %.1f/%.1f + %.1f/%.1f -> %.1f/%.1f (completeness/contamination; '
                     'cosine %.3f, coverage |log2| %.2f).', *qi, *qj, *qu, sim, lr)
        log.info('Merge step: %d merges.', len(merges))
    tmp = Path(a.out).with_suffix('.tmp.npy')
    np.save(tmp, labels.astype(np.uint32))
    tmp.rename(a.out)
    log.info('Selected %d bins with CheckM2 (%d contigs); other contigs keep their base-partition bins.',
             len(chosen), len(used))


if __name__ == '__main__':
    main()
