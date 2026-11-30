import os
import sys
import argparse
import pandas as pd
from datetime import datetime
import time

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(script_dir, '../core'))

from data_processing import DataProcessing
from data_visualization import DataVisualization

class DualWriter:
    """Write output to both the terminal and a log file simultaneously."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(s, "isatty", lambda: False)() for s in self.streams)

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def print_label_distribution(df, dataset_name, label_col):
    """Print label counts and percentages for a dataset."""
    print("\n" + "-" * 60)
    print(f"Dataset : {dataset_name}")
    print(f"Label   : {label_col}")
    print(f"Rows    : {len(df)}")
    print("-" * 60)

    if label_col not in df.columns:
        print(f"⚠️  WARNING: '{label_col}' column not found.")
        return []

    total = len(df)
    distribution_rows = []

    for label, count in df[label_col].value_counts(dropna=False).items():
        pct = count / total * 100 if total > 0 else 0.0
        label_str = '<MISSING>' if pd.isna(label) else str(label)
        # print(f"  {label_str}: {count} ({pct:.2f}%)")
        distribution_rows.append({
            'Dataset':    dataset_name,
            'Label':      label_str,
            'Count':      int(count),
            'Percentage': round(pct, 2),
            'Total Rows': total,
        })

    return distribution_rows

def combine_datasets(dataset_list, dataset_names):
    """Concatenate a list of DataFrames and print a summary."""
    print("\n" + "=" * 60)
    print("COMBINE DATASETS")
    print("=" * 60)
    for name, df in zip(dataset_names, dataset_list):
        print(f"  - {name}: {len(df)} rows")

    combined_df = DataProcessing.concat_dfs(dataset_list)
    print(f"\n✓ Combined shape : {combined_df.shape}")
    print(f"  Columns        : {list(combined_df.columns)}")
    print(f"\nPreview:\n{combined_df.head(3)}")
    print(f"\nTail:\n{combined_df.tail(3)}\n")
    return combined_df

def extract_standard_columns(df, standard_cols, additional_cols=None):
    """Keep only standard + any requested extra columns."""
    keep = standard_cols + (additional_cols or [])
    keep = [c for c in keep if c in df.columns]
    print(f"\nExtracting columns: {keep}")
    return df[keep].copy()

def save_dataset_file(df, output_dir, file_stem, include_version=True):
    """Save a DataFrame as CSV, optionally with an incrementing version suffix."""
    os.makedirs(output_dir, exist_ok=True)

    if include_version:
        existing = [
            int(f[len(file_stem) + 2:-4])
            for f in os.listdir(output_dir)
            if f.startswith(f"{file_stem}_v") and f.endswith('.csv')
            and f[len(file_stem) + 2:-4].isdigit()
        ]
        version = max(existing, default=0) + 1
        filename = f"{file_stem}_v{version}.csv"
    else:
        filename = f"{file_stem}.csv"

    full_path = os.path.join(output_dir, filename)
    df.to_csv(full_path, index=False)

    print(f"\n✓ Saved: {full_path}")
    print(f"  Shape : {df.shape}")
    if os.path.exists(full_path):
        print(f"  Size  : {os.path.getsize(full_path) / 1024:.2f} KB")
    return full_path


# ──────────────────────────────────────────────────────────────────────────────
# TASK DEFINITIONS
# ──────────────────────────────────────────────────────────────────────────────

# Each entry: (loader_fn, split_args, label_col)
# split_args is a dict passed as **kwargs to the loader (e.g. data_split).
# Loaders that take no extra args get an empty dict.

SENTIMENT_DATASETS = {
    'financial_phrasebank': {
        'loader':    DataProcessing.load_financial_phrasebank_dataset,
        'kwargs':    {'encoding': 'utf-8'},
        'label_col': 'Sentiment Ground Truth',
    },
    'imdb_train': {
        'loader':    DataProcessing.load_imdb_dataset,
        'kwargs':    {'data_split': 'train'},
        'label_col': 'Sentiment Ground Truth',
    },
    'imdb_test': {
        'loader':    DataProcessing.load_imdb_dataset,
        'kwargs':    {'data_split': 'test'},
        'label_col': 'Sentiment Ground Truth',
    },
    'amazon': {
        'loader':    DataProcessing.load_amazon_dataset,
        'kwargs':    {},
        'label_col': 'Sentiment Ground Truth',
    },
}

SUGGESTION_DATASETS = {
    'semeval_train': {
        'loader':    DataProcessing.load_semeval_2019_dataset,
        'kwargs':    {'data_split': 'train'},
        'label_col': 'Subjunctive Mood - Suggestions Ground Truth',
    },
    'semeval_val': {
        'loader':    DataProcessing.load_semeval_2019_dataset,
        'kwargs':    {'data_split': 'val'},
        'label_col': 'Subjunctive Mood - Suggestions Ground Truth',
    },
    'semeval_test': {
        'loader':    DataProcessing.load_semeval_2019_dataset,
        'kwargs':    {'data_split': 'test'},
        'label_col': 'Subjunctive Mood - Suggestions Ground Truth',
    },
    'youtube': {
        'loader':    DataProcessing.load_youtube_dataset,
        'kwargs':    {},
        'label_col': 'Subjunctive Mood - Suggestions Ground Truth',
    },
}

TASK_MAP = {
    'sentiment':   SENTIMENT_DATASETS,
    'suggestions': SUGGESTION_DATASETS,
}

TASK_LABEL_COL = {
    'sentiment':   'Sentiment Ground Truth',
    'suggestions': 'Subjunctive Mood - Suggestions Ground Truth',
}

TASK_TEXT_COL = 'Base Text Document'

if __name__ == "__main__":

    # ── 1. ARGUMENT PARSING ──────────────────────────────────────────────────
    script_dir = os.path.join(script_dir, '..')
    base_data_path   = DataProcessing.load_base_data_path(script_dir)
    default_save_path = os.path.join(base_data_path, 'combined_datasets/')

    parser = argparse.ArgumentParser(
        description='Combine datasets for a given task class (sentiment or suggestions).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:

  # Combine all sentiment datasets
  python3 create_combined_dataset.py --task sentiment

  # Combine specific sentiment datasets
  python3 create_combined_dataset.py --task sentiment --datasets financial_phrasebank amazon

  # Combine all suggestion datasets
  python3 create_combined_dataset.py --task suggestions

  # Combine specific suggestion datasets with a custom output name
  python3 create_combined_dataset.py --task suggestions --datasets semeval_train semeval_test youtube \\
      --output_name suggestions_combined

Sentiment datasets   : financial_phrasebank | imdb_train | imdb_test | amazon
Suggestion datasets  : semeval_train | semeval_val | semeval_test | youtube
        """,
    )

    parser.add_argument(
        '--task',
        required=True,
        choices=['sentiment', 'suggestions'],
        help='Task class to combine datasets for.',
    )
    parser.add_argument(
        '--datasets',
        nargs='+',
        default=None,
        help='Subset of datasets to include. Defaults to all datasets for the chosen task.',
    )
    parser.add_argument(
        '--output_name',
        default=None,
        help='Output filename stem. Defaults to "<task>_combined".',
    )
    parser.add_argument(
        '--save_path',
        default=default_save_path,
        help=f'Directory to save output. Default: {default_save_path}',
    )
    parser.add_argument(
        '--no_save',
        action='store_true',
        help='Dry run — skip writing files to disk.',
    )
    parser.add_argument(
        '--no_version',
        action='store_true',
        help='Overwrite existing file instead of creating a versioned copy.',
    )
    parser.add_argument(
        '--additional_columns',
        nargs='+',
        default=None,
        help='Extra columns to keep beyond the standard set.',
    )

    args = parser.parse_args()

    # Resolve defaults that depend on --task
    if args.output_name is None:
        args.output_name = f"{args.task}_combined"

    task_registry = TASK_MAP[args.task]
    label_col     = TASK_LABEL_COL[args.task]

    # Validate --datasets against the chosen task
    if args.datasets is not None:
        invalid = [d for d in args.datasets if d not in task_registry]
        if invalid:
            print(f"\n❌ ERROR: Unknown dataset(s) for task '{args.task}': {invalid}")
            print(f"   Available: {list(task_registry.keys())}")
            sys.exit(1)
        selected_keys = args.datasets
    else:
        selected_keys = list(task_registry.keys())

    # ── 2. LOGGING SETUP ─────────────────────────────────────────────────────
    run_started_at  = datetime.now()
    run_start_clock = time.time()

    output_dir = os.path.join(args.save_path, args.output_name)
    os.makedirs(output_dir, exist_ok=True)

    log_filename = f"{args.output_name}_pipeline_{run_started_at.strftime('%Y%m%d_%H%M%S')}.log"
    log_path     = os.path.join(output_dir, log_filename)
    log_file     = open(log_path, "w", encoding="utf-8", buffering=1)
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = DualWriter(original_stdout, log_file)
    sys.stderr = DualWriter(original_stderr, log_file)

    print("\n" + "=" * 60)
    print("COMBINED DATASET CREATION PIPELINE")
    print("=" * 60)
    print(f"Run started  : {run_started_at.isoformat(timespec='seconds')}")
    print(f"Command      : {' '.join(sys.argv)}")
    print(f"Task         : {args.task}")
    print(f"Datasets     : {selected_keys}")
    print(f"Label column : {label_col}")
    print(f"Output name  : {args.output_name}")
    print(f"Save path    : {args.save_path}")
    print(f"Dry run      : {args.no_save}")
    print(f"Log file     : {log_path}")

    # ── 3. LOAD & AUDIT ──────────────────────────────────────────────────────
    datasets_to_combine = []
    dataset_names       = []
    distribution_rows   = []

    for key in selected_keys:
        entry  = task_registry[key]
        loader = entry['loader']
        kwargs = entry['kwargs']

        print("\n" + "=" * 70)
        print(f"LOADING: {key}")
        print("=" * 70)

        df = loader(base_data_path, **kwargs)

        rows = print_label_distribution(df, dataset_name=key, label_col=label_col)
        distribution_rows.extend(rows)

        datasets_to_combine.append(df)
        dataset_names.append(key)
        print(f"✓ Loaded {key}: {len(df)} rows")

    # Save distribution audit
    if distribution_rows and not args.no_save:
        audit_path = os.path.join(output_dir, f"{args.output_name}_distribution_audit.csv")
        pd.DataFrame(distribution_rows).to_csv(audit_path, index=False)
        print(f"\n✓ Distribution audit saved: {audit_path}")

    # ── 4. VALIDATE ──────────────────────────────────────────────────────────
    if not datasets_to_combine:
        print("\n❌ ERROR: No datasets were loaded.")
        sys.exit(1)

    # ── 5. COMBINE ───────────────────────────────────────────────────────────
    combined_df = combine_datasets(datasets_to_combine, dataset_names)

    # ── 6. PREPARE OUTPUTS ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PREPARE OUTPUT DATASETS")
    print("=" * 60)

    standard_cols   = [TASK_TEXT_COL, label_col, 'Dataset Name', 'Data Split']
    null_mask       = combined_df[TASK_TEXT_COL].isnull()
    filtered_out_df = combined_df[null_mask].copy()
    all_columns_df  = combined_df[~null_mask].copy()
    main_columns_df = extract_standard_columns(all_columns_df, standard_cols, args.additional_columns)

    print(f"Null '{TASK_TEXT_COL}' rows removed : {len(filtered_out_df)}")
    print(f"All-columns shape                  : {all_columns_df.shape}")
    print(f"Main-columns shape                 : {main_columns_df.shape}")
    print(f"\nMain-columns preview:\n{main_columns_df.head(7)}\n")

    # ── 7. SAVE ──────────────────────────────────────────────────────────────
    if args.no_save:
        print("\n" + "=" * 60)
        print("SKIPPING SAVE (DRY RUN)")
        print("=" * 60)
        print(f"Would save to: {output_dir}")
        for stem in ['all_columns', 'main_columns', 'filtered_out_rows']:
            print(f"  {args.output_name}_{stem}.csv")
    else:
        include_ver = not args.no_version
        save_dataset_file(all_columns_df,  output_dir, f"{args.output_name}_all_columns",      include_ver)
        save_dataset_file(main_columns_df, output_dir, f"{args.output_name}_main_columns",     include_ver)
        save_dataset_file(filtered_out_df, output_dir, f"{args.output_name}_filtered_out_rows", include_ver)

    # ── 8. VISUALIZE ─────────────────────────────────────────────────────────
    if 'Dataset Name' in main_columns_df.columns and not args.no_save:
        print("\n" + "=" * 60)
        print("SAVE DISTRIBUTION PLOT")
        print("=" * 60)
        plot_filename = f"{args.output_name}_distribution.png"
        DataVisualization.plot_stacked_distribution(
            main_columns_df,
            category_col='Dataset Name',
            label_col=label_col,
            save_path=output_dir,
            filename=plot_filename,
        )
        print(f"✓ Saved plot: {os.path.join(output_dir, plot_filename)}")

    # ── 9. SUMMARY ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)
    print(f"Task                   : {args.task}")
    print(f"Datasets combined      : {len(datasets_to_combine)}")
    print(f"All-columns shape      : {all_columns_df.shape}")
    print(f"Main-columns shape     : {main_columns_df.shape}")
    print(f"Filtered-out rows      : {len(filtered_out_df)}")

    if label_col in main_columns_df.columns:
        total = len(main_columns_df)
        vc    = main_columns_df[label_col].value_counts(dropna=False)
        for lbl, cnt in vc.items():
            pct = cnt / total * 100 if total else 0.0
            print(f"  {lbl}: {cnt} ({pct:.2f}%)")

    if not args.no_save:
        print(f"\n✓ All outputs saved to: {output_dir}")

    elapsed = time.time() - run_start_clock
    print(f"\nRun finished : {datetime.now().isoformat(timespec='seconds')}")
    print(f"Elapsed time : {elapsed:.2f} seconds")
    print(f"Full log     : {log_path}")
    print("\n" + "=" * 60 + "\n")
    log_file.flush()