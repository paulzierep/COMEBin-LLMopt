import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'COMEBin'))
import get_final_result  # noqa: E402
from checkm2_select import merge_bins, merge_final_labels  # noqa: E402

RUN = HERE.parent / 'COMEBin' / 'run_comebin.sh'


def fake_quality(truth):
    """Completeness = share of a genome's rows; contamination = share of other genomes' rows."""
    sizes = {g: list(truth).count(g) for g in set(truth)}

    def q(bins):
        out = []
        for b in bins:
            counts = {}
            for r in b:
                counts[truth[r]] = counts.get(truth[r], 0) + 1
            g = max(counts, key=counts.get)
            out.append((100 * counts[g] / sizes[g], 100 * (len(b) - counts[g]) / sizes[g]))
        return out
    return q


def setup(cov_b2=10.0, emb_b2=(1.0, 0.1)):
    """Genome A: rows 0-3 (one bin). Genome B: rows 4-7 split into two bins of 2 rows."""
    truth = ['A'] * 4 + ['B'] * 8
    emb = np.array([[0, 1.0]] * 4 + [[1.0, 0.0]] * 6 + [list(emb_b2)] * 2)
    cov = np.array([[50.0, 5.0]] * 4 + [[10.0, 2.0]] * 6 + [[cov_b2, 2.0]] * 2)
    lengths = np.full(12, 100)
    bins = [[0, 1, 2, 3], [4, 5, 6, 7, 8, 9], [10, 11]]
    return truth, emb, cov, lengths, bins


def test_merges_two_parts_of_one_genome():
    truth, emb, cov, lengths, bins = setup()
    out, merges = merge_bins(bins, [True, True, False], fake_quality(truth), emb, cov, lengths)
    assert sorted(map(sorted, out)) == [[0, 1, 2, 3], list(range(4, 12))]
    assert len(merges) == 1 and merges[0][2] == (100.0, 0.0)


def test_no_merge_when_coverage_differs():
    truth, emb, cov, lengths, bins = setup(cov_b2=40.0)
    out, merges = merge_bins(bins, [True, True, False], fake_quality(truth), emb, cov, lengths)
    assert merges == [] and len(out) == 3


def test_no_merge_when_embeddings_far_apart():
    truth, emb, cov, lengths, bins = setup(emb_b2=(0.5, 1.0))  # cosine 0.45 < 0.8
    out, merges = merge_bins(bins, [True, True, False], fake_quality(truth), emb, cov, lengths)
    assert merges == []


def test_two_fill_bins_never_merge():
    truth, emb, cov, lengths, bins = setup()
    out, merges = merge_bins(bins, [True, False, False], fake_quality(truth), emb, cov, lengths)
    assert merges == []


def test_no_merge_when_union_does_not_gain():
    # The second part belongs to genome A after all: the union gains no completeness.
    truth, emb, cov, lengths, bins = setup()
    truth = truth[:10] + ['A', 'A']
    out, merges = merge_bins(bins, [True, True, False], fake_quality(truth), emb, cov, lengths)
    assert merges == []


def test_merge_final_labels_keeps_small_bins_out():
    truth, emb, cov, lengths, _ = setup()
    truth = truth + ['B']
    emb = np.vstack([emb, [1.0, 0.0]])
    cov = np.vstack([cov, [10.0, 2.0]])
    lengths = np.append(lengths, 100)
    # labels 0, 1 chosen by greedy; 2 fill bin (rows 10, 11); 3 a one-row bin below min_bin_bp
    labels = np.array([0] * 4 + [1] * 6 + [2, 2, 3])
    new, merges = merge_final_labels(labels, 2, lengths, 150, fake_quality(truth), emb, cov)
    assert len(merges) == 1
    assert new.tolist() == [0] * 4 + [1] * 8 + [3]


def test_merge_inputs_follow_contig_order(tmp_path, monkeypatch):
    out = tmp_path / 'comebin_res'
    aug = tmp_path / 'data_augmentation'
    out.mkdir()
    aug.mkdir()
    (aug / 'contig_ids.txt').write_text('c0\nc1\nc2\n')
    cov = np.zeros((2, 3, 3))  # samples x views x contigs
    cov[:, 0, :] = [[1, 2, 3], [4, 5, 6]]
    cov[:, 1, :] = -1  # augmented views must not be used
    np.save(aug / 'coverage_mean.npy', cov)
    emb = np.array([[1.0, 0], [0, 1.0]])
    monkeypatch.setattr(get_final_result, '_result_axis_embeddings', lambda args, n: emb)
    work = tmp_path / 'work'
    work.mkdir()
    opts = get_final_result._merge_inputs(logging.getLogger('t'), SimpleNamespace(output_path=str(out)),
                                          ['c2', 'c0'], work)
    assert opts[0] == '--merge'
    assert np.load(work / 'merge_coverage.npy').tolist() == [[3, 6], [1, 4]]
    assert np.load(work / 'merge_embeddings.npy').shape == (2, 2)


def test_merge_inputs_missing_coverage_skips(tmp_path, monkeypatch):
    monkeypatch.setattr(get_final_result, '_result_axis_embeddings', lambda args, n: np.zeros((1, 2)))
    opts = get_final_result._merge_inputs(logging.getLogger('t'),
                                          SimpleNamespace(output_path=str(tmp_path / 'comebin_res')), ['c0'],
                                          tmp_path)
    assert opts == []


def _run(args, path_first=None):
    path = os.path.dirname(sys.executable) + os.pathsep + os.environ.get('PATH', '')
    if path_first:
        path = str(path_first) + os.pathsep + path
    return subprocess.run(['bash', str(RUN)] + args, capture_output=True, text=True, env=dict(os.environ, PATH=path))


def test_merge_bins_needs_checkm2_selection(tmp_path):
    (tmp_path / 'a.fa').write_text('>c\nACGT\n')
    (tmp_path / 'p').mkdir()
    out = _run(['-S', 'partition', '--merge-bins', '-a', str(tmp_path / 'a.fa'), '-o', str(tmp_path / 'o'),
                '-p', str(tmp_path / 'p')])
    assert out.returncode == 1 and 'needs the CheckM2 selection' in out.stderr


def test_unknown_long_option_fails():
    out = _run(['--no-such-option'])
    assert out.returncode == 1 and 'Unknown option' in out.stderr


def test_strict_reproducibility_is_announced():
    # No -a/-o/-p: the script stops at the parameter check, after the option handling.
    out = _run(['--strict-reproducibility', '-d', 'cpu', '-s', '1'])
    assert 'MKL_CBWR=COMPATIBLE, ATEN_CPU_CAPABILITY=avx2' in out.stdout
    assert 'without a seed' not in out.stderr


def test_strict_reproducibility_warns_without_mkl(tmp_path):
    fake = tmp_path / 'bin'
    fake.mkdir()
    (fake / 'python').write_text('#!/bin/sh\necho openblas\n')
    (fake / 'python').chmod(0o755)
    out = _run(['--strict-reproducibility', '-d', 'cpu'], path_first=fake)
    assert "uses BLAS 'openblas'" in out.stderr
    assert 'without a seed' in out.stderr
