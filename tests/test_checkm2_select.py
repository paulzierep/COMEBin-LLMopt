import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'COMEBin'))
import logging  # noqa: E402
import subprocess  # noqa: E402
import types  # noqa: E402

from checkm2_select import (Annotation, bin_sums, final_labels, greedy_select,  # noqa: E402
                            load_features, membership)
from scipy import sparse  # noqa: E402


def fake_quality(truth):
    """Completeness = share of a genome's contigs; contamination = share of other genomes' contigs."""
    sizes = {g: sum(1 for t in truth.values() if t == g) for g in set(truth.values())}

    def q(bins):
        out = []
        for b in bins:
            counts = {}
            for c in b:
                counts[truth[c]] = counts.get(truth[c], 0) + 1
            g = max(counts, key=counts.get)
            out.append((100 * counts[g] / sizes[g], 100 * (len(b) - counts[g]) / sizes[g]))
        return out
    return q


def test_greedy_picks_clean_bins_across_partitions():
    truth = {f'a{i}': 'A' for i in range(4)} | {f'b{i}': 'B' for i in range(4)}
    lengths = {c: 100 for c in truth}
    # partition 1 merges A and B; partition 2 splits them cleanly but cuts B in half
    bins = [set(truth),
            {f'a{i}' for i in range(4)}, {'b0', 'b1'}, {'b2', 'b3'},
            {f'b{i}' for i in range(4)}]
    chosen, used = greedy_select(bins, lengths, fake_quality(truth), weight=4, min_bin_bp=0, min_comp=50)
    assert {frozenset(b) for b in chosen} == {frozenset(f'a{i}' for i in range(4)),
                                              frozenset(f'b{i}' for i in range(4))}
    assert used == set(truth)


def test_ties_go_to_the_larger_bin():
    truth = {'x1': 'X', 'x2': 'X', 'x3': 'X'}
    lengths = {'x1': 100, 'x2': 100, 'x3': 5}
    def q(bins):  # same score for both candidates
        return [(100.0, 0.0) for _ in bins]
    chosen, _ = greedy_select([{'x1', 'x2'}, {'x1', 'x2', 'x3'}], lengths, q, min_bin_bp=0)
    assert chosen[0] == {'x1', 'x2', 'x3'}


def test_stops_below_min_completeness():
    lengths = {'c': 100}
    chosen, used = greedy_select([{'c'}], lengths, lambda bins: [(40.0, 0.0)], min_bin_bp=0, min_comp=50)
    assert chosen == [] and used == set()


def test_final_labels_fill_from_base_partition():
    ids = ['a', 'b', 'c', 'd', 'e']
    base = np.array([7, 7, 3, 3, 9])
    labels = final_labels(ids, [{'a', 'c'}], {'a', 'c'}, base)
    assert labels[0] == labels[2] == 0          # selected bin
    assert labels[1] != labels[3]               # b and d keep separate base bins
    assert len({labels[1], labels[3], labels[4]}) == 3
    assert min(labels[[1, 3, 4]]) >= 1


def write_annotation(tmp_path, proteins, hits):
    faa = tmp_path / 'proteins.faa'
    faa.write_text(''.join(f'>{pid} # 1 # 2 # 1 # x\n{seq}\n' for pid, seq in proteins))
    tsv = tmp_path / 'diamond.tsv'
    tsv.write_text(''.join(f'{pid}\tUniRef100_X~{ko}\t100\n' for pid, ko in hits))
    return faa, tsv


def test_features_are_sparse_and_match_counts(tmp_path):
    kos = ['K1', 'K2', 'K3']
    proteins = [('c1_1', 'MKA'), ('c1_2', 'MW'), ('c1_3', 'AA'), ('c2_1', 'MKKK'), ('c3_1', 'G')]
    hits = [('c1_1', 'K2'), ('c1_2', 'K2'), ('c1_3', 'K3'), ('c2_1', 'K1'), ('c3_1', 'K_not_used')]
    faa, tsv = write_annotation(tmp_path, proteins, hits)
    out = tmp_path / 'contig_features_sparse.npz'
    Annotation._features(faa, tsv, kos, out)
    contigs, meta, ko, kos_back = load_features(out)
    assert contigs == ['c1', 'c2', 'c3'] and kos_back == kos
    assert sparse.issparse(ko) and ko.shape == (3, 3)
    assert ko.toarray().tolist() == [[0, 2, 1], [1, 0, 0], [0, 0, 0]]
    assert meta.shape == (3, 22)
    assert meta[0, 20] == 7 and meta[0, 21] == 3        # residues, proteins of c1
    assert meta[1, 'ACDEFGHIKLMNPQRSTVWY'.index('K')] == 3


def test_features_without_ko_hits(tmp_path):
    faa, tsv = write_annotation(tmp_path, [('c1_1', 'MK')], [])
    out = tmp_path / 'f.npz'
    Annotation._features(faa, tsv, ['K1', 'K2'], out)
    contigs, meta, ko, _ = load_features(out)
    assert contigs == ['c1'] and ko.shape == (1, 2) and ko.nnz == 0


def test_bin_sums_equal_dense_sums():
    rng = np.random.default_rng(1)
    dense = (rng.random((50, 40)) < 0.05) * rng.integers(1, 4, (50, 40))
    index = {f'c{i}': i for i in range(50)}
    bins = [{f'c{i}' for i in rng.choice(50, 7, replace=False)} for _ in range(20)]
    bins += [set(), {'c3', 'no_proteins'}]
    expected = np.array([dense[[index[c] for c in b if c in index]].sum(0) for b in bins])
    member = membership(index, bins)
    got = bin_sums(member, sparse.csr_matrix(dense.astype(np.float32)))
    assert got.dtype == np.float64 and np.array_equal(got, expected)
    assert np.array_equal(bin_sums(member, dense.astype(float)), expected)
    assert bin_sums(membership(index, []), dense).shape == (0, 40)


def test_old_dense_cache_is_ignored_and_annotation_reused(tmp_path, monkeypatch, caplog):
    """Upgrade path: the dense cache of older versions is not loaded; proteins and hits are reused."""
    kegg = types.SimpleNamespace(KeggCalculator=lambda: types.SimpleNamespace(
        return_default_values_from_category=lambda cat: {'K1': 0, 'K2': 0}))
    monkeypatch.setitem(sys.modules, 'checkm2', types.ModuleType('checkm2'))
    monkeypatch.setitem(sys.modules, 'checkm2.keggData', kegg)
    monkeypatch.setitem(sys.modules, 'checkm2.defaultValues', types.SimpleNamespace(DefaultValues=None))
    monkeypatch.setitem(sys.modules, 'checkm2.fileManager', types.SimpleNamespace(DiamondDB=None))

    def must_not_run(*args, **kwargs):
        raise AssertionError('Prodigal / DIAMOND should not run when their output is cached')
    monkeypatch.setattr(Annotation, '_prodigal', staticmethod(must_not_run))
    monkeypatch.setattr(subprocess, 'run', must_not_run)

    write_annotation(tmp_path, [('c1_1', 'MK'), ('c2_1', 'A')], [('c1_1', 'K2')])
    (tmp_path / 'contig_features.npz').write_bytes(b'not a valid npz: must not be read')
    with caplog.at_level(logging.INFO, logger='checkm2_select'):
        a = Annotation('unused.fa', tmp_path, threads=1)
    assert 'Ignoring contig_features.npz' in caplog.text
    assert (tmp_path / 'contig_features_sparse.npz').exists()
    assert a.index == {'c1': 0, 'c2': 1} and a.ko.toarray().tolist() == [[0, 1], [0, 0]]
    # a second run reads the sparse cache
    assert Annotation('unused.fa', tmp_path, threads=1).ko.nnz == 1
