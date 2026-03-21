import re

import dask
import numpy as np
import pandas as pd
from skbio import DNA, TabularMSA
from skbio.alignment import local_pairwise_align_ssw

from qiime2 import Metadata
from q2_feature_classifier._cutter import (_local_aln)
from q2_sidle._utils import (degen_sub,
                             _check_regions,
                            )


def reconstruct_fragment_rep_seqs(
    reconstruction_map: pd.DataFrame,
    reconstruction_summary: pd.DataFrame,
    aligned_sequences: pd.Series,
    ) -> pd.Series:
    """
    Assembles fragments from assemblies that include multiple sequences

    Parameters
    ----------
    reconstruction_map: Series
        A map between the final kmer name and the original database sequence.
    reconstruction_summary: DataFrame
        A summary of the statitics for the regional map describing the number
        of regions mapped to each reference sequence and the number of kmers.
        The kmer mapping estimate can account for degeneracy when the 
        `count_degenerates` flag is used or can ignore degenrate sequences in
        mapping
    manifest: Metadata
         A manifest file describing the relationship between regions and their
        alignment mapping. The manifest must have at least three columns
        (`kmer-map`, `alignment-map` and `frequency-table`) each of which
        contains a unique filepath. The regions should be sorted and the 
        region labels must match between the kmer map and the alignment map.
    aligned_sequences: Series
        The aligned representative sequences for the data
    trim_to_fragment: bool, optional
        During alignmnt, if multiple sequences are mapped to the same region
        with one having shorter fragments, when `trim_to_fragment` is true,
        the alignmnent will be handled using that shorter sequence. When 
        False, the fragment will be reconstructed using the full length
        sequences for the joined table.
    gap_handling: str {'keep_nt', 'drop'}
        Whether gaps in the middle of alignments should inheriet the defined
        sequence or simply drop out.
    primer_mismatch: int, optional
        The number of mismatches between the primer and sequence allowed.
    debug: bool
        Whether the function should be run in debug mode (without a client)
        or not. `debug` superceeds all options
    n_workers: int, optional
        The number of jobs to initiate. When `n_workers` is 0, the cluster 
        will be able to access all avalaibel resources.

    Returns
    -------
    pd.Series
        The sequence fragments to be used for fragment insertion and multiple
        sequence alignment

    """
    # Gets the total number of database sequences mapped in the summary.
    reconstruction_summary = reconstruction_summary.copy()
    reconstruction_summary['num_seqs_mapped'] = pd.Series(
        {i: i.count("|") + 1 for i in reconstruction_summary.index}
    )
    if (reconstruction_summary['num_seqs_mapped'] == 1).all():
        return pd.Series({'1': DNA('ATCG')})

    # Filters down to only clusters that include multiple sequences.
    multiple_mapped = reconstruction_summary['num_seqs_mapped'] > 1
    multiple_mapped = multiple_mapped.index[multiple_mapped].values
    reconstruction_map = reconstruction_map.loc[
        reconstruction_map['clean_name'].isin(multiple_mapped)
    ].copy()

    # Pulls the aligned reference sequences for the multi-mapped clusters and
    # keeps the per-clean_name grouped members for later fallback recovery.
    reconstruction_map['sequence'] = aligned_sequences.loc[reconstruction_map.index]
    reconstruction_map.reset_index(inplace=True)
    reconstruction_map.sort_values(['clean_name', 'first-region'], inplace=True)
    grouped_sequences = reconstruction_map.groupby(
        'clean_name', sort=False
    )['sequence'].apply(list).to_dict()

    # Calculates and degaps the consensus sequence for each reconstructed
    # cluster, then attaches the outer primer information needed to recover the
    # fragment boundaries.
    concensus_map = pd.concat(axis=1, objs=[
        reconstruction_map.groupby('clean_name', sort=False)['sequence'].apply(
            _group_concensus
        ),
        reconstruction_map.groupby('clean_name', sort=False)[
            'first-fwd-primer'
        ].first(),
        reconstruction_map.sort_values('last-region').groupby(
            'clean_name', sort=False
        )[['last-fwd-primer', 'last-kmer-length']].last(),
    ])

    # Determines the positions for each of the primer regions. We first look
    # for an exact match using regex.
    fwd_rep = {
        primer: _expand_primer(primer, None)
        for primer in concensus_map['first-fwd-primer'].unique()
    }
    rev_rep = {
        primer: _expand_primer(primer, None)
        for primer in concensus_map['last-fwd-primer'].unique()
    }
    concensus_map['f_exact'] = concensus_map['first-fwd-primer'].replace(fwd_rep)
    concensus_map['r_exact'] = concensus_map['last-fwd-primer'].replace(rev_rep)

    # Finds sequences with exact matches.
    concensus_map['start'] = concensus_map[['sequence', 'f_exact']].astype(str).apply(
        _find_exact_forward, axis=1
    )
    concensus_map['end'] = concensus_map[['sequence', 'r_exact']].astype(str).apply(
        _find_exact_forward, axis=1
    )

    # Finds fuzzy matches when an exact primer match is not available. Start
    # and end are repaired independently because only one boundary may fail.
    missing_start = concensus_map['start'].isna()
    if missing_start.any():
        concensus_map.loc[missing_start, 'start'] = concensus_map.loc[
            missing_start, ['sequence', 'first-fwd-primer']
        ].apply(_find_approx_forward, axis=1)
    missing_end = concensus_map['end'].isna()
    if missing_end.any():
        concensus_map.loc[missing_end, 'end'] = concensus_map.loc[
            missing_end, ['sequence', 'last-fwd-primer']
        ].apply(_find_approx_forward, axis=1)
    concensus_map['end'] = concensus_map[['end', 'last-kmer-length']].sum(axis=1)
    concensus_map['consensus_len'] = concensus_map['sequence'].apply(_sequence_length)

    # Builds the fragment for each clean_name. The standard slice is attempted
    # first; if it is empty, progressively broader fallbacks are used so the
    # function can still return a biologically plausible non-empty sequence.
    debug_rows = []
    fragments = {}
    for clean_name, row in concensus_map.iterrows():
        fragment, recovery_reason, final_sequence = _recover_nonempty_fragment(
            clean_name, row, grouped_sequences.get(clean_name, [])
        )
        fragments[clean_name] = fragment
        if recovery_reason != 'standard_slice' or _sequence_length(fragment) == 0:
            debug_rows.append({
                'clean_name': clean_name,
                'start': row['start'],
                'end': row['end'],
                'consensus_len': row['consensus_len'],
                'fragment_len': _sequence_length(fragment),
                'recovery_reason': recovery_reason,
                'final_sequence': final_sequence,
            })

    # Logs the exceptional cases only: any cluster that needed fallback
    # recovery, or any cluster that still ended up empty after recovery.
    for debug_row in debug_rows:
        print(
            'FRAGMENT_DEBUG '
            'clean_name={clean_name} '
            'start={start} '
            'end={end} '
            'consensus_len={consensus_len} '
            'fragment_len={fragment_len} '
            'recovery_reason={recovery_reason} '
            'final_sequence={final_sequence}'.format(**debug_row)
        )

    return pd.Series(fragments)

def _expand_primer(primer, error=None):
    """
    Expands degenerates in a primer to allow alignment
    """
    if error is not None:
        new_ = '((?<=(%s)))((%s){e<=%s})' % (primer[0], primer[1:], error)
    else:
        new_ = primer
    for bp, rep in degen_sub.items():
        if bp in {'A', 'T', 'G', 'C'}:
            continue
        new_ = new_.replace(bp, '[%s]' % rep)

    return new_


def _find_exact_forward(args):
    """
    Finds the exact match for a forward primer
    """
    [sequence, primer] = args.values.flatten()
    match = re.search(primer, sequence)
    if match is None:
        return np.nan
    else:
        return match.span()[1]
    

def _find_exact_reverse(args):
    """
    Finds the exact match for a reverse primer
    """
    [sequence, primer] = args.values.flatten()
    match = re.search(primer, sequence)
    if match is None:
        return np.nan
    else:
        return match.span()[0]


def _find_approx_forward(args):
    """
    Finds an approximate match for a forward primer
    """
    [sequence, primer] = args
    primer = DNA(primer)
    align_ = _local_aln(sequence, primer)
    return align_[2][0][1] + 1


def _find_approx_reverse(args):
    """
    Finds an approximate match for a reverse primer
    """
    [sequence, primer] = args
    primer = DNA(primer)
    align_ = _local_aln(sequence, primer)
    return align_[2][0][0]


def _group_concensus(seqs):
    """
    Collapses grouped sequences to a concensus sequence
    """
    concensus = TabularMSA(seqs).consensus().degap()
    return concensus


def _to_nonempty_dna(sequence):
    return DNA(str(sequence)).degap()


def _sequence_length(sequence):
    return len(str(sequence))


def _coerce_index(value, upper):
    if pd.isna(value):
        return None
    value = int(value)
    if value < 0:
        value = 0
    if value > upper:
        value = upper
    return value


def _safe_slice_fragment(sequence, start, end):
    sequence = _to_nonempty_dna(sequence)
    seq_str = str(sequence)
    if len(seq_str) == 0:
        return DNA('')

    start = _coerce_index(start, len(seq_str))
    end = _coerce_index(end, len(seq_str))
    if start is None or end is None or end <= start:
        return DNA('')

    return DNA(seq_str[start:end]).degap()


def _choose_longest_member(sequences):
    longest = DNA('')
    for sequence in sequences:
        candidate = _to_nonempty_dna(sequence)
        if _sequence_length(candidate) > _sequence_length(longest):
            longest = candidate
    return longest


def _recover_nonempty_fragment(clean_name, row, grouped_sequences):
    consensus = _to_nonempty_dna(row['sequence'])
    start = row['start']
    end = row['end']

    fragment = _safe_slice_fragment(consensus, start, end)
    if _sequence_length(fragment) > 0:
        return fragment, 'standard_slice', str(fragment)

    if _sequence_length(consensus) > 0:
        start_idx = _coerce_index(start, _sequence_length(consensus))
        end_idx = _coerce_index(end, _sequence_length(consensus))

        if start_idx is not None and (end_idx is None or end_idx <= start_idx):
            fragment = DNA(str(consensus)[start_idx:]).degap()
            if _sequence_length(fragment) > 0:
                return fragment, 'fallback_consensus_tail', str(fragment)

        if end_idx is not None and start_idx is None:
            fragment = DNA(str(consensus)[:end_idx]).degap()
            if _sequence_length(fragment) > 0:
                return fragment, 'fallback_consensus_head', str(fragment)

        return consensus, 'fallback_full_consensus', str(consensus)

    longest_member = _choose_longest_member(grouped_sequences)
    if _sequence_length(longest_member) > 0:
        fragment = _safe_slice_fragment(longest_member, start, end)
        if _sequence_length(fragment) > 0:
            return fragment, 'fallback_longest_input_slice', str(fragment)

        return longest_member, 'fallback_longest_input_full', str(longest_member)

    return DNA(''), 'unrecoverable_empty_fragment', ''
