import os
import shutil
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from bin_split import split_contaminated_bins
from bin_writer import save_assignments_atomic, write_bins_from_labels
from cluster_labels import kmeans_bins_name, kmeans_label_name, read_legacy_cluster_labels
from cluster_labels import validate_cluster_labels
from embedding_bundle import load_embedding_axis
from leiden_grid import detect_leiden_output_set, validate_leiden_output_set
from scripts.unitem_markers import Markers
from scripts.unitem_profile import Profile
from utils import get_length


MINIMUM_FINAL_BIN_SIZE = 200000


def get_binstats(bin_contig_names, markers):
    _, comp, cont = markers.bin_quality(bin_contig_names)
    return comp, cont


def get_bin_quality(orig_bins, methods_sorted, markers):
    """Legacy in-memory scorer retained as an equivalence-test reference."""
    bin_quality_dict = {}
    best_method = None
    best_key = None
    for method_id in methods_sorted:
        stats = _empty_stats()
        for contig_names in orig_bins[method_id].values():
            comp, cont = get_binstats(contig_names, markers)
            _record_quality(stats, comp, cont)
        _finish_stats(stats)
        bin_quality_dict[method_id] = stats
        comparison_key = (stats['sum'], stats['sum_cont5'])
        if best_key is None or comparison_key > best_key:
            best_method = method_id
            best_key = comparison_key
    if best_method is None:
        raise RuntimeError('No clustering methods were available for quality estimation.')
    return bin_quality_dict, best_method


def _empty_stats():
    return {'num_5010': 0, 'num_7010': 0, 'num_9010': 0,
            'num_505': 0, 'num_705': 0, 'num_905': 0}


def _record_quality(stats, comp, cont):
    stats['num_5010'] += int(comp > 50 and cont < 10)
    stats['num_7010'] += int(comp > 70 and cont < 10)
    stats['num_9010'] += int(comp > 90 and cont < 10)
    stats['num_505'] += int(comp > 50 and cont < 5)
    stats['num_705'] += int(comp > 70 and cont < 5)
    stats['num_905'] += int(comp > 90 and cont < 5)


def _finish_stats(stats):
    stats['sum'] = sum(stats.values())
    stats['sum_cont5'] = stats['num_505'] + stats['num_705'] + stats['num_905']


def marker_contig_indexes(contig_ids, markers):
    marker_ids = set(markers.bac_markers_on_contigs)
    marker_ids.update(markers.ar_markers_on_contigs)
    indexes = []
    names = []
    found = set()
    for index, contig_id in enumerate(contig_ids):
        if contig_id in marker_ids:
            indexes.append(index)
            names.append(contig_id)
            found.add(contig_id)
    missing = marker_ids.difference(found)
    if missing:
        raise RuntimeError(
            f'{len(missing)} marker-bearing contigs are absent from the clustering axis; '
            f'examples={sorted(missing)[:5]}.')
    return np.asarray(indexes, dtype=np.int64), tuple(names)


def score_marker_labels(labels, marker_indexes, marker_names, markers, keep_labels=None):
    """Marker quality of each bin; with keep_labels, only those bins (the ones that will be reported) count."""
    marker_bins = defaultdict(list)
    for contig_name, label in zip(marker_names, labels[marker_indexes]):
        if keep_labels is not None and int(label) not in keep_labels:
            continue
        marker_bins[int(label)].append(contig_name)
    stats = _empty_stats()
    qualities = {}
    for label, contig_names in marker_bins.items():
        comp, cont = get_binstats(contig_names, markers)
        qualities[label] = (comp, cont)
        _record_quality(stats, comp, cont)
    _finish_stats(stats)
    return stats, qualities


def write_estimated_bin_quality(bin_quality_dict, output_file):
    with Path(output_file).open('w', encoding='utf-8') as output_handle:
        output_handle.write(
            'Binning_method\tnum_5010\tnum_7010\tnum_9010\tnum_505\t'
            'num_705\tnum_905\tsum\tsum_cont5\n')
        for method_id, stats in bin_quality_dict.items():
            output_handle.write(
                f'{method_id}\t{stats["num_5010"]}\t{stats["num_7010"]}\t'
                f'{stats["num_9010"]}\t{stats["num_505"]}\t{stats["num_705"]}\t'
                f'{stats["num_905"]}\t{stats["sum"]}\t{stats["sum_cont5"]}\n')


def _canonical_result_axis(args):
    axis_source = args.emb_file if args.emb_file and Path(args.emb_file).suffix == '.npy' else args.output_path
    axis = load_embedding_axis(axis_source)
    retained = np.asarray(axis.contig_lengths) >= args.contig_len
    if retained.all():
        return axis.contig_ids, axis.contig_lengths
    contig_ids = tuple(contig_id for contig_id, keep in zip(axis.contig_ids, retained) if keep)
    return contig_ids, np.asarray(axis.contig_lengths[retained], dtype=np.int64)


def _result_axis_embeddings(args, n_rows):
    """Embeddings in the order of the canonical result axis, or None for a legacy result."""
    manifest = Path(args.output_path) / 'embedding_manifest.json'
    if not (manifest.is_file() or (args.emb_file and Path(args.emb_file).suffix == '.npy')):
        return None
    axis_source = args.emb_file if args.emb_file and Path(args.emb_file).suffix == '.npy' else args.output_path
    axis = load_embedding_axis(axis_source)
    embeddings = np.load(Path(axis.output_path) / 'embeddings.npy', mmap_mode='r')
    retained = np.asarray(axis.contig_lengths) >= args.contig_len
    embeddings = np.asarray(embeddings[retained] if not retained.all() else embeddings)
    if embeddings.shape[0] != n_rows:
        raise RuntimeError(f'Embedding rows ({embeddings.shape[0]}) do not match the result axis ({n_rows}).')
    return embeddings


def _legacy_result_axis(first_result, contig_file):
    _, contig_ids = read_legacy_cluster_labels(first_result)
    length_lookup = get_length(contig_file)
    missing = [contig_id for contig_id in contig_ids if contig_id not in length_lookup]
    if missing:
        raise RuntimeError(
            f'{len(missing)} legacy result identifiers are absent from {contig_file}; '
            f'examples={missing[:5]}.')
    return contig_ids, np.asarray([length_lookup[contig_id] for contig_id in contig_ids], dtype=np.int64)


def load_result_axis(args, result_format, result_dir, result_names):
    manifest = Path(args.output_path) / 'embedding_manifest.json'
    if manifest.is_file() or (args.emb_file and Path(args.emb_file).suffix == '.npy'):
        return _canonical_result_axis(args)
    if result_format == 'legacy-tsv':
        return _legacy_result_axis(Path(result_dir) / result_names[0], args.contig_file)
    raise RuntimeError(
        'Canonical Leiden labels require embedding_ids.txt, embedding_lengths.npy, '
        'and embedding_manifest.json in the COMEBin result directory.')


def _load_result_labels(result_format, path, contig_ids):
    if result_format == 'binary-labels':
        return validate_cluster_labels(path, len(contig_ids))
    labels, _ = read_legacy_cluster_labels(path, expected_ids=contig_ids)
    return labels


def select_best_result(result_dir, result_names, result_format, contig_ids, markers, contig_lengths=None):
    """Pick the partition with the most good bins (COMEBin's rule).

    With contig_lengths there is a fallback for small assemblies: if that partition reports no bin of
    at least the minimum final size, choose instead by the bins that are reported (only those count)
    and break ties by the sequence they hold. On larger data the first rule decides, as in COMEBin."""
    marker_indexes, marker_names = marker_contig_indexes(contig_ids, markers)
    all_stats = {}
    best = None       # (key, name, qualities, reported_bp) by COMEBin's rule
    fallback = None   # (key, name, qualities) by reported bins only
    for result_name in sorted(result_names):
        labels = _load_result_labels(result_format, Path(result_dir) / result_name, contig_ids)
        stats, qualities = score_marker_labels(labels, marker_indexes, marker_names, markers)
        all_stats[result_name] = stats
        key = (stats['sum'], stats['sum_cont5'])
        reported_bp = None
        if contig_lengths is not None:
            keep = retained_final_labels(labels, contig_lengths)
            reported_bp = int(np.asarray(contig_lengths)[np.isin(labels, list(keep))].sum())
            k_stats, k_qualities = score_marker_labels(labels, marker_indexes, marker_names, markers, keep)
            k_key = (k_stats['sum'], k_stats['sum_cont5'], reported_bp)
            if fallback is None or k_key > fallback[0]:
                fallback = (k_key, result_name, k_qualities)
        if best is None or key > best[0]:
            best = (key, result_name, qualities, reported_bp)
        del labels
    if best is None:
        raise RuntimeError('No valid Leiden result was available for final selection.')
    if best[3] == 0 and fallback is not None and fallback[0][2] > 0:
        return all_stats, fallback[1], fallback[2]
    return all_stats, best[1], best[2]


def _ordered_labels(labels):
    unique_labels, first_indexes = np.unique(labels, return_index=True)
    return [int(value) for value in unique_labels[np.argsort(first_indexes)]]


def save_high_quality_assignments(result_dir, best_name, contig_ids, labels, qualities):
    label_order = _ordered_labels(labels)
    thresholds = [('5010_res.txt', 50, 10), ('5005_res.txt', 50, 5)]
    for suffix, min_completeness, max_contamination in thresholds:
        selected = [label for label in label_order
                    if label in qualities and qualities[label][0] > min_completeness
                    and qualities[label][1] < max_contamination]
        label_names = {label: index for index, label in enumerate(selected)}
        save_assignments_atomic(
            Path(result_dir) / f'{best_name}{suffix}', contig_ids, labels,
            keep_labels=selected, label_names=label_names, group_by_label=True)


def retained_final_labels(labels, contig_lengths, minimum_size=MINIMUM_FINAL_BIN_SIZE):
    unique_labels, inverse = np.unique(labels, return_inverse=True)
    bin_sizes = np.zeros(len(unique_labels), dtype=np.int64)
    np.add.at(bin_sizes, inverse, contig_lengths)
    return {int(value) for value in unique_labels[bin_sizes >= minimum_size]}


def publish_final_result(logger, args, contig_ids, contig_lengths, labels, keep_labels):
    final_bins = Path(args.output_path) / 'comebin_res_bins'
    final_result = Path(args.output_path) / 'comebin_res.tsv'
    logger.info('Stream winning Leiden bins from %s.', args.contig_file)
    write_bins_from_labels(
        args.contig_file, contig_ids, contig_lengths, labels, final_bins,
        keep_labels=keep_labels, minimum_length=args.contig_len, replace_existing=True)
    save_assignments_atomic(
        final_result, contig_ids, labels, keep_labels=keep_labels, group_by_label=True)


def _profile_marker_tables(logger, args, seed_num, num_threads, result_format, res_name):
    cluster_res_path = Path(args.output_path) / 'cluster_res'
    if res_name is None:
        if result_format == 'binary-labels':
            res_name = kmeans_label_name(seed_num)
            bins_path = cluster_res_path / kmeans_bins_name(seed_num)
        else:
            res_name = f'weight_seed_kmeans_k_{seed_num}_result.tsv'
            bins_path = cluster_res_path / f'{res_name}_bins'
    elif res_name.endswith('.labels.npy'):
        bins_path = cluster_res_path / (res_name[:-len('.labels.npy')] + '_bins')
    else:
        bins_path = cluster_res_path / f'{res_name}_bins'
    if not bins_path.is_dir():
        raise RuntimeError(f'KMeans bin directory is missing: {bins_path}')

    output_dir = cluster_res_path / 'unitem_profile'
    method_dir = output_dir / 'binning_methods' / res_name
    tables = [method_dir / sub / name
              for sub in ('checkm_bac', 'checkm_ar')
              for name in ('marker_gene_table.tsv', 'genome_quality.tsv')]
    if all(table.is_file() and table.stat().st_size > 0 for table in tables):
        logger.info("Reuse complete unitem profile:\t%s", method_dir)
    else:
        # A missing table means an interrupted or different earlier run; redo this method.
        if method_dir.exists():
            logger.warning("Discard incomplete unitem profile:\t%s", method_dir)
            shutil.rmtree(method_dir)
        logger.info("Run unitem profile:\t%s", seed_num)
        output_dir.mkdir(parents=True, exist_ok=True)
        Profile(num_threads).run({res_name: (str(bins_path), 'fa')}, str(output_dir))
    return (method_dir / 'checkm_bac/marker_gene_table.tsv',
            method_dir / 'checkm_ar/marker_gene_table.tsv')


def checkm2_python(explicit=None):
    """Interpreter that can import CheckM2: --checkm2_python, this Python, or the Python next to
    (or named in the shebang of) the checkm2 executable on PATH."""
    if explicit:
        return [explicit]
    import importlib.util
    if importlib.util.find_spec('checkm2') is not None:
        return [sys.executable]
    exe = shutil.which('checkm2')
    if exe is None:
        return None
    candidates = [Path(exe).resolve().parent / 'python', Path(exe).parent / 'python']
    with open(exe, 'rb') as fh:
        first = fh.readline().decode(errors='replace').strip()
    if first.startswith('#!'):
        interp = first[2:].split()
        if interp and Path(interp[0]).name == 'env':
            interp = interp[1:]
        if interp and Path(interp[0]).name.startswith('python'):
            candidates.insert(0, Path(shutil.which(interp[0]) or interp[0]))
    for python in candidates:
        if python.exists() and subprocess.run([str(python), '-c', 'import checkm2'],
                                              capture_output=True).returncode == 0:
            return [str(python)]
    return None


def _merge_inputs(logger, args, contig_ids, work):
    """checkm2_select.py --merge options: embeddings and mean coverage in contig_ids order.
    Returns [] (merge skipped, with a warning) when either is missing."""
    embeddings = _result_axis_embeddings(args, len(contig_ids))
    data_path = Path(args.output_path).parent / 'data_augmentation'
    if embeddings is None or not (data_path / 'coverage_mean.npy').is_file():
        logger.warning('Bin merging needs the canonical embeddings and %s; skipped.',
                       data_path / 'coverage_mean.npy')
        return []
    cov_ids = [line.strip() for line in open(data_path / 'contig_ids.txt')]
    row = {c: i for i, c in enumerate(cov_ids)}
    missing = [c for c in contig_ids if c not in row]
    if missing:
        logger.warning('Bin merging: %d contigs have no coverage (e.g. %s); skipped.', len(missing), missing[0])
        return []
    coverage = np.load(data_path / 'coverage_mean.npy', mmap_mode='r')[:, 0, :]  # samples x contigs, view 0
    coverage = np.ascontiguousarray(coverage[:, [row[c] for c in contig_ids]].T, dtype=np.float32)
    np.save(work / 'merge_embeddings.npy', np.asarray(embeddings, dtype=np.float32))
    np.save(work / 'merge_coverage.npy', coverage)
    return ['--merge', '--merge_emb', str(work / 'merge_embeddings.npy'),
            '--merge_cov', str(work / 'merge_coverage.npy')]


def checkm2_bin_selection(logger, args, result_dir, result_names, contig_ids, base_name, num_threads):
    """Run checkm2_select.py; returns per-contig labels, or None to keep the base partition."""
    required = getattr(args, 'final_selection', 'partition') == 'checkm2'
    python = checkm2_python(getattr(args, 'checkm2_python', None))
    if python is None:
        if required:
            raise RuntimeError('Final-bin selection "checkm2" needs CheckM2, which was not found '
                               '(install it, or pass --checkm2_python / use -S partition).')
        logger.warning('CheckM2 not found: keeping the partition chosen by marker score. '
                       'Install CheckM2 for the better CheckM2 bin selection.')
        return None
    work = Path(args.output_path) / 'checkm2_select'
    work.mkdir(parents=True, exist_ok=True)
    (work / 'contig_ids.txt').write_text(''.join(f'{c}\n' for c in contig_ids))
    (work / 'results.txt').write_text(''.join(f'{result_dir / n}\n' for n in result_names))
    out = work / 'final.labels.npy'
    cmd = python + [str(Path(__file__).with_name('checkm2_select.py')),
                    '--contigs', str(args.contig_file), '--ids', str(work / 'contig_ids.txt'),
                    '--results', str(work / 'results.txt'), '--base', str(result_dir / base_name),
                    '--out', str(out), '--cache', str(work / 'annotation'),
                    '--threads', str(num_threads), '--weight', str(args.selection_weight)]
    if getattr(args, 'checkm2_db', None):
        cmd += ['--db', str(args.checkm2_db)]
    if getattr(args, 'merge_bins', False):
        cmd += _merge_inputs(logger, args, contig_ids, work)
    logger.info('CheckM2 bin selection: %s', ' '.join(cmd))
    with open(work / 'checkm2_select.log', 'w') as log:
        status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    if status != 0:
        if required:
            raise RuntimeError(f'CheckM2 bin selection failed (exit {status}); see {work / "checkm2_select.log"}')
        logger.warning('CheckM2 bin selection failed (exit %d; see %s): keeping the partition chosen by '
                       'marker score.', status, work / 'checkm2_select.log')
        return None
    labels = np.load(out).astype(np.uint32, copy=False)
    if len(labels) != len(contig_ids):
        raise RuntimeError(f'CheckM2 bin selection returned {len(labels)} labels for {len(contig_ids)} contigs.')
    return labels


def run_get_final_result(logger, args, seed_num: int, num_threads: int = 40,
                         res_name=None, ignore_kmeans_res: bool = True):
    logger.info("Seed_num:\t%s", seed_num)
    result_dir = Path(args.output_path) / 'cluster_res'
    result_format, result_names = detect_leiden_output_set(result_dir, args.max_edges)
    contig_ids, contig_lengths = load_result_axis(
        args, result_format, result_dir, result_names)
    if result_format == 'binary-labels':
        result_names, result_rows = validate_leiden_output_set(
            result_dir, args.max_edges, expected_rows=len(contig_ids))
    else:
        result_rows = len(contig_ids)
    logger.info(
        "Validated complete Leiden result grid before final selection: format=%s, "
        "max_edges=%d, files=%d, rows_per_file=%d.",
        result_format, args.max_edges, len(result_names), result_rows)

    if args.bac_mg_table and args.ar_mg_table:
        bac_mg_table = Path(args.bac_mg_table)
        ar_mg_table = Path(args.ar_mg_table)
    else:
        bac_mg_table, ar_mg_table = _profile_marker_tables(
            logger, args, seed_num, num_threads, result_format, res_name)

    markers = Markers()
    markers.marker_gene_tables(str(bac_mg_table), str(ar_mg_table))
    bin_quality_dict, best_method, best_qualities = select_best_result(
        result_dir, result_names, result_format, contig_ids, markers, contig_lengths)
    write_estimated_bin_quality(bin_quality_dict, result_dir / 'estimate_res.txt')

    best_labels = _load_result_labels(result_format, result_dir / best_method, contig_ids)
    save_high_quality_assignments(
        result_dir, best_method, contig_ids, best_labels, best_qualities)
    logger.info('Final result:\t%s', result_dir / best_method)
    used = f'partition with the best marker score ({best_method})'
    if getattr(args, 'final_selection', 'partition') in ('checkm2', 'auto'):
        if result_format != 'binary-labels':
            logger.warning('CheckM2 bin selection needs binary Leiden labels; keeping the partition.')
            used += ' - CheckM2 selection skipped: no binary Leiden labels'
        else:
            selected = checkm2_bin_selection(
                logger, args, result_dir, result_names, contig_ids, best_method, num_threads)
            if selected is not None:
                best_labels = selected
                used = f'CheckM2 bin selection across {len(result_names)} partitions'
                if getattr(args, 'merge_bins', False):
                    used += ', with bin merging'
                logger.info('Final bins:\tCheckM2 bin selection across %d partitions (base partition %s).',
                            len(result_names), best_method)
            else:
                used += ' - CheckM2 selection FAILED, see the warning in the log'
    (Path(args.output_path) / 'final_selection.txt').write_text(used + '\n')
    if getattr(args, 'split_bins', False):
        embeddings = _result_axis_embeddings(args, len(contig_ids))
        if embeddings is None:
            logger.warning('Bin splitting needs the canonical embeddings; skipped.')
        else:
            best_labels, n_split = split_contaminated_bins(
                best_labels, contig_ids, contig_lengths, embeddings, markers,
                retained_final_labels(best_labels, contig_lengths), MINIMUM_FINAL_BIN_SIZE,
                seed=getattr(args, 'seed', 0) or 0, logger=logger)
            logger.info('Final bins:\tsplit %d contaminated bins.', n_split)
            del embeddings
    keep_labels = retained_final_labels(best_labels, contig_lengths)
    publish_final_result(
        logger, args, contig_ids, contig_lengths, best_labels, keep_labels)
    del best_labels
