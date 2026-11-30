import os
import sys
import joblib
import warnings
warnings.filterwarnings("ignore")
import argparse
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, Any, Optional

script_dir = os.getcwd()
sys.path.append(os.path.join(script_dir, '../'))

from metrics import EvaluationMetric
from data_processing import DataProcessing
from data_visualization import DataVisualization
from data_explainability import DataExplainability
from feature_extraction import SpacyFeatureExtraction, SentenceTransformerFeatureExtraction
from classification_models import SkLearnModelFactory

EMBEDDING_SIZES = {
    'spacy_small': 96,
    'spacy_medium': 300,
    'spacy_large': 300,
    'spacy_transformer': 768,
    'st_mpnet_base': 768,
    'st_distilroberta': 768,
    'st_minilm_l12': 384,
    'st_minilm_l6': 384,
}


# ──────────────────────────────────────────────────────────────────────────────
# 1. OUTPUT DIRECTORY
# ──────────────────────────────────────────────────────────────────────────────
def create_output_directory(args):
    experiment_dir = os.path.abspath(args.output_dir)
    seed_dir = os.path.join(experiment_dir, f"seed{args.seed}")
    os.makedirs(seed_dir, exist_ok=True)
    print(f"\n✓ Experiment directory: {experiment_dir}")
    print(f"✓ Seed directory:       {seed_dir}")
    return experiment_dir, seed_dir


# ──────────────────────────────────────────────────────────────────────────────
# 2. LOAD DATASET
# ──────────────────────────────────────────────────────────────────────────────
def load_dataset(script_dir, dataset_path):
    print("\n" + "=" * 40)
    print("LOAD DATASET")
    print("=" * 40)

    data_path = dataset_path if os.path.isabs(dataset_path) else os.path.join(script_dir, dataset_path)
    print(f"Dataset path: {data_path}")

    df = DataProcessing.load_from_file(data_path, 'csv', sep=',')

    if 'Dataset Name' not in df.columns:
        filename = os.path.basename(dataset_path).lower()
        if 'fpb' in filename:
            df['Dataset Name'] = 'fpb-imbalanced'
        elif 'chronicle' in filename:
            df['Dataset Name'] = 'chronicle2050'
        else:
            df['Dataset Name'] = 'synthetic'

    print(f"Shape: {df.shape}")
    print(f"\nPreview:\n{df.head(7)}\n")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 3. SHUFFLE
# ──────────────────────────────────────────────────────────────────────────────
def shuffle_dataset(df, seed):
    print("\n" + "=" * 40)
    print("SHUFFLE DATASET")
    print("=" * 40)
    df = DataProcessing.shuffle_df(df, random_state=seed)
    print(f"Shape: {df.shape}")
    print(f"\nPreview:\n{df.head(7)}\n")
    return df


# ──────────────────────────────────────────────────────────────────────────────
# 4. EMBED
# ──────────────────────────────────────────────────────────────────────────────
def extract_sentence_embeddings(df, text_column, embedding_model_name):
    print("\n" + "=" * 40)
    print("EXTRACT SENTENCE EMBEDDINGS")
    print("=" * 40)
    print(f"Text column:     '{text_column}'")
    print(f"Embedding model: '{embedding_model_name}'")

    if embedding_model_name.startswith('st_'):
        fe = SentenceTransformerFeatureExtraction(df, text_column, embedding_model_name=embedding_model_name)
    else:
        fe = SpacyFeatureExtraction(df, text_column, embedding_model_name=embedding_model_name)

    embeddings_df = fe.sentence_embeddings_extraction(attach_to_df=True)
    embeddings_col = f'{text_column} Embedding'
    return embeddings_df, embeddings_col


# ──────────────────────────────────────────────────────────────────────────────
# 5. SPLIT
# ──────────────────────────────────────────────────────────────────────────────
def split_train_test(
    df: pd.DataFrame,
    label_column: str,
    test_size: float = 0.2,
    val_size: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    print("\n" + "=" * 40)
    print("SPLIT DATASET")
    print("=" * 40)

    if label_column not in df.columns:
        raise KeyError(f"Label column '{label_column}' not found in DataFrame.")

    y_df = df[[label_column]]

    if val_size is not None:
        X_train_df, X_val_df, X_test_df, y_train_df, y_val_df, y_test_df = DataProcessing.split_data(
            features_df=df,
            labels_df=y_df,
            random_state=seed,
            val_size=val_size,
            test_size=test_size,
            stratify_by=label_column,
        )
        print(f"Train: {len(X_train_df)} | Val: {len(X_val_df)} | Test: {len(X_test_df)}")
        return {
            "X_train": X_train_df, "X_val": X_val_df, "X_test": X_test_df,
            "y_train": y_train_df, "y_val": y_val_df, "y_test": y_test_df,
        }

    X_train_df, X_test_df, y_train_df, y_test_df = DataProcessing.split_data(
        features_df=df,
        labels_df=y_df,
        random_state=seed,
        test_size=test_size,
        stratify_by=label_column,
    )
    print(f"Train: {len(X_train_df)} | Test: {len(X_test_df)}")
    return {
        "X_train": X_train_df, "X_test": X_test_df,
        "y_train": y_train_df, "y_test": y_test_df,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 6. TRAIN & PREDICT
# ──────────────────────────────────────────────────────────────────────────────
def train_and_predict_models(
    ml_model_names,
    X_train_df,
    y_train_df,
    X_test_df,
    y_test_df,
    embeddings_col,
    label_column,
    model_checkpoint_path,
    seed,
    embedding_model_name,
    X_val_df=None,
    y_val_df=None,
):
    print("\n" + "=" * 40)
    print(f"TRAIN & PREDICT  [{embedding_model_name.upper()}]")
    print("=" * 40)
    print(f"Label:  {label_column}")
    print(f"Models: {len(ml_model_names)}")

    expected_size = EMBEDDING_SIZES.get(embedding_model_name, 300)

    def _valid_mask(series):
        return series.apply(
            lambda x: np.array(x).ndim > 0
            and np.array(x).shape[0] == expected_size
            and not np.all(np.array(x) == 0)
        )

    def _filter(X, y):
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)
        mask = _valid_mask(X[embeddings_col])
        removed = X[~mask]
        X = X[mask].reset_index(drop=True)
        y = y[mask].reset_index(drop=True)
        print(f"  ⚠️  Removed {len(removed)} malformed embeddings. Remaining: {len(X)}")
        return X, y, removed

    X_train_df, y_train_df, removed_train = _filter(X_train_df, y_train_df)
    X_test_df,  y_test_df,  removed_test  = _filter(X_test_df,  y_test_df)

    removed_val = pd.DataFrame()
    if X_val_df is not None and y_val_df is not None:
        X_val_df, y_val_df, removed_val = _filter(X_val_df, y_val_df)

    if len(X_train_df) == 0:
        raise ValueError(f"All training embeddings were filtered out for {embedding_model_name}.")

    X_train = np.vstack(X_train_df[embeddings_col].to_list())
    y_train = y_train_df.values.ravel()
    X_test  = np.vstack(X_test_df[embeddings_col].to_list())

    X_val = np.vstack(X_val_df[embeddings_col].to_list()) if X_val_df is not None else None
    y_val = y_val_df.values.ravel()                       if y_val_df is not None else None

    print(f"\nTrain: {len(X_train)} | Val: {len(X_val) if X_val is not None else 0} | Test: {len(X_test)}\n")

    trained_models = {}
    train_val_metrics = {}
    val_acc = None

    for name in ml_model_names:
        model = SkLearnModelFactory.select_model(name, random_state=seed)
        model.train_model(X_train, y_train)

        train_acc = model.get_score(X_train, y_train)
        if X_val is not None:
            val_acc = model.get_score(X_val, y_val)

        train_val_metrics[name] = {'train_accuracy': train_acc, 'val_accuracy': val_acc}
        print(f"  {name}: train={train_acc:.4f}" + (f"  val={val_acc:.4f}" if val_acc else ""))

        predictions = model.predict(X_test)
        trained_models[name] = (model, predictions)

        ckpt = os.path.join(model_checkpoint_path, f"model_checkpoint-{name}-{label_column}.pkl")
        joblib.dump(model, ckpt)
        print(f"  ✓ Checkpoint saved: {os.path.basename(ckpt)}")

    removed_dict = {'train': removed_train, 'val': removed_val, 'test': removed_test}
    return trained_models, train_val_metrics, removed_dict, X_train_df, X_val_df, X_test_df, y_train_df, y_val_df, y_test_df


# ──────────────────────────────────────────────────────────────────────────────
# 7. RESULTS DATAFRAME
# ──────────────────────────────────────────────────────────────────────────────
def create_results_dataframe(X_test_df, trained_models):
    print("\n" + "=" * 40)
    print("CREATE RESULTS DATAFRAME")
    print("=" * 40)

    results_df = X_test_df.copy()
    for model_name, (_, predictions) in trained_models.items():
        results_df[model_name] = np.array(predictions).astype(int).tolist()
        print(f"  ✓ Added predictions: {model_name}")

    print(f"\nShape: {results_df.shape}")
    return results_df


# ──────────────────────────────────────────────────────────────────────────────
# 8. EVALUATE
# ──────────────────────────────────────────────────────────────────────────────
def evaluate_models(
    trained_models,
    X_test_df,
    y_test_df,
    embeddings_col,
    label_column,
    save_path,
    train_val_metrics,
    seed,
):
    print("\n" + "=" * 40)
    print("EVALUATION")
    print("=" * 40)

    X_test_arr    = np.vstack(X_test_df[embeddings_col].to_list())
    actual_labels = np.array(y_test_df.values).astype(int)
    vis_path      = os.path.join(save_path, 'visualizations')
    metrics_summary = []

    for model_name, (model, predictions) in trained_models.items():
        print(f"\n### {model_name} ###")
        predictions = np.array(predictions).astype(int)

        if hasattr(model.classifer, 'predict_proba'):
            scores = model.classifer.predict_proba(X_test_arr)[:, 1]
        elif hasattr(model.classifer, 'decision_function'):
            scores = model.classifer.decision_function(X_test_arr)
        else:
            scores = predictions

        eval_report = EvaluationMetric.eval_classification_report(actual_labels, predictions)

        confusion_mat, tn, fp, fn, tp = EvaluationMetric.get_confusion_matrix(
            actual_labels, predictions, by_category=True
        )
        print(f"Confusion Matrix:\n{confusion_mat}\n")
        DataVisualizing.confusion_matrix(model_name, confusion_mat, vis_path, include_version=False)

        roc_auc = EvaluationMetric.get_roc_auc(actual_labels, scores)
        DataVisualizing.roc_curve(model_name, model, X_test_arr, y_test_df, vis_path, include_version=False)
        print(f"ROC-AUC: {roc_auc:.4f}")

        pr_auc = EvaluationMetric.get_pr_auc(actual_labels, scores)
        DataVisualizing.pr_curve(model_name, model, X_test_arr, y_test_df, vis_path, include_version=False)
        print(f"PR-AUC:  {pr_auc:.4f}")

        tv = train_val_metrics.get(model_name, {})
        metrics_summary.append({
            'seed':              seed,
            'model':             model_name,
            'train_accuracy':    tv.get('train_accuracy'),
            'val_accuracy':      tv.get('val_accuracy'),
            'test_accuracy':     eval_report.get('accuracy'),
            'precision_class_0': eval_report.get('0', {}).get('precision'),
            'precision_class_1': eval_report.get('1', {}).get('precision'),
            'recall_class_0':    eval_report.get('0', {}).get('recall'),
            'recall_class_1':    eval_report.get('1', {}).get('recall'),
            'f1_class_0':        eval_report.get('0', {}).get('f1-score'),
            'f1_class_1':        eval_report.get('1', {}).get('f1-score'),
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp,
            'roc_auc': roc_auc,
            'pr_auc':  pr_auc,
        })

    metrics_df = pd.DataFrame(metrics_summary)
    print(f"\n{metrics_df}\n")
    return metrics_df


# ──────────────────────────────────────────────────────────────────────────────
# 9. EXPLAIN
# ──────────────────────────────────────────────────────────────────────────────
def generate_all_explanations(trained_models, X_train_df, embeddings_col, text_col, save_path):
    print("\n" + "=" * 40)
    print("MODEL EXPLAINABILITY")
    print("=" * 40)

    comparison_file = os.path.join(save_path, 'lime_comparison_all_models.html')
    if os.path.exists(comparison_file):
        os.remove(comparison_file)

    for model_name, (model, _) in trained_models.items():
        print(f"\nExplaining {model_name}...")

        DataExplainability.explain_model(
            X_train_df=X_train_df, embeddings_col_name=embeddings_col,
            ml_model=model, model_name=model_name, save_path=save_path, include_version=False,
        )
        DataExplainability.explain_text_with_lime(
            X_train_df=X_train_df, text_col_name=text_col, embeddings_col_name=embeddings_col,
            ml_model=model, model_name=model_name, save_path=save_path,
            num_samples=3, num_features=10,
        )
        DataExplainability.add_to_lime_comparison(
            X_train_df=X_train_df, text_col_name=text_col,
            ml_model=model, model_name=model_name, save_path=save_path,
            sample_idx=0, num_features=10, num_samples=50,
        )
        print(f"  ✓ Done: {model_name}")

    print("\n✓ All explanations complete\n")


# ──────────────────────────────────────────────────────────────────────────────
# 10. LOG
# ──────────────────────────────────────────────────────────────────────────────
def create_experiment_log(args, experiment_name, seed_dir, ml_model_names, splits, removed_dict, embedding_model_name):
    lines = [
        "=" * 40,
        "EXPERIMENT LOG",
        "=" * 40,
        f"Timestamp:       {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Experiment:      {experiment_name}",
        f"Seed:            {args.seed}",
        "",
        "--- Data ---",
        f"Dataset:         {args.dataset}",
        f"Text Column:     {args.text_column}",
        f"Label Column:    {args.label_column}",
        f"Embedding Model: {embedding_model_name}",
        "",
        "--- Splits ---",
        f"Test Size:       {args.test_size}",
        f"Val Size:        {args.val_size or 'N/A'}",
    ]

    for key in ['X_train', 'X_val', 'X_test']:
        part = splits.get(key)
        lines.append(f"{key} Size:      {len(part) if part is not None else 'N/A'}")

    lines += [
        "",
        "--- Models ---",
        *[f"  - {n}" for n in ml_model_names],
        "",
        "--- Explainability ---",
        f"Enabled: {args.explainability}",
        "=" * 40,
        "--- Malformed Embeddings Removed ---",
    ]

    if removed_dict:
        for split_name, removed_df in removed_dict.items():
            lines.append(f"  {split_name}: {len(removed_df)} removed")
            for idx, row in removed_df.iterrows():
                lines.append(f"    - Row {idx}: {str(row.get('Base Sentence', 'N/A'))[:80]}")
    else:
        lines.append("  None")

    log_dir = os.path.join(seed_dir, 'in_domain', embedding_model_name, 'experiment_log')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, 'experiment_log.txt')
    with open(log_path, 'w') as f:
        f.write("\n".join(lines))
    print(f"✓ Experiment log saved: {log_path}")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "=" * 40)
    print("ML CLASSIFIER PIPELINE")
    print("=" * 40)

    base_data_path = DataProcessing.load_base_data_path(script_dir)
    default_dataset = os.path.join(base_data_path, 'combined_datasets/combined-full_synthetic-v1.csv')
    default_output_dir = os.path.join(
        base_data_path, 'classification_results', 'naacl_2026_submission', 'tolsa_naacl_2026_2027-final'
    )

    parser = argparse.ArgumentParser(description='Train ML classifiers for prediction sentence classification')
    parser.add_argument('--dataset',        default=default_dataset,   help='Path to dataset CSV')
    parser.add_argument('--output_dir',     default=default_output_dir,help='Root output directory')
    parser.add_argument('--text_column',    default='Base Sentence',   help='Text column name')
    parser.add_argument('--label_column',   default='Label',           help='Label column name')
    parser.add_argument('--seed',           type=int,   default=7,     help='Random seed')
    parser.add_argument('--test_size',      type=float, default=0.2,   help='Test split size (0–1)')
    parser.add_argument('--val_size',       type=float, default=None,  help='Validation split size (0–1)')
    parser.add_argument('--embedding_model',default='spacy_large',     help='Embedding model name',
                        choices=list(EMBEDDING_SIZES.keys()))
    parser.add_argument('--explainability', action='store_true',       help='Generate SHAP/LIME explanations')
    args = parser.parse_args()

    # ── 1. SETUP ─────────────────────────────────────────────────────────────
    experiment_dir, seed_dir = create_output_directory(args)
    experiment_name = os.path.basename(os.path.abspath(args.output_dir))

    ml_model_names = [
        'perceptron',
        'sgd_classifier',
        'logistic_regression',
        'ridge_classifier',
        'decision_tree_classifier',
        'random_forest_classifier',
        'gradient_boosting_classifier',
        'support_vector_machine_classifier',
        'x_gradient_boosting_classifier',
    ]

    # ── 2. LOAD ───────────────────────────────────────────────────────────────
    df = load_dataset(script_dir, args.dataset)

    if args.text_column not in df.columns or args.label_column not in df.columns:
        print(f"\n❌ ERROR: Required columns not found. Available: {list(df.columns)}")
        sys.exit(1)

    # ── 3. SHUFFLE ────────────────────────────────────────────────────────────
    df = shuffle_dataset(df, seed=args.seed)

    # ── 4. EMBED ──────────────────────────────────────────────────────────────
    df, embeddings_col = extract_sentence_embeddings(df, args.text_column, args.embedding_model)

    # ── 5. SPLIT ──────────────────────────────────────────────────────────────
    splits = split_train_test(
        df=df,
        label_column=args.label_column,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
    )

    X_train_df = splits['X_train']
    X_val_df   = splits.get('X_val')
    X_test_df  = splits['X_test']
    y_train_df = splits['y_train']
    y_val_df   = splits.get('y_val')
    y_test_df  = splits['y_test']

    model_checkpoint_path = os.path.join(seed_dir, 'model_checkpoints', args.embedding_model)
    os.makedirs(model_checkpoint_path, exist_ok=True)

    # ── 6. TRAIN & PREDICT ────────────────────────────────────────────────────
    trained_models, train_val_metrics, removed_dict, \
    X_train_df, X_val_df, X_test_df, y_train_df, y_val_df, y_test_df = train_and_predict_models(
        ml_model_names=ml_model_names,
        X_train_df=X_train_df,
        y_train_df=y_train_df,
        X_test_df=X_test_df,
        y_test_df=y_test_df,
        embeddings_col=embeddings_col,
        label_column=args.label_column,
        model_checkpoint_path=model_checkpoint_path,
        seed=args.seed,
        embedding_model_name=args.embedding_model,
        X_val_df=X_val_df,
        y_val_df=y_val_df,
    )

    eval_dir = os.path.join(seed_dir, 'in_domain', args.embedding_model)
    os.makedirs(eval_dir, exist_ok=True)

    # ── 7. RESULTS DATAFRAME ──────────────────────────────────────────────────
    results_df = create_results_dataframe(X_test_df, trained_models)
    DataProcessing.save_to_file(results_df, path=eval_dir, prefix='ml_classifiers_results',
                                save_file_type='csv', include_version=False)
    print(f"✓ Results saved: {os.path.join(eval_dir, 'ml_classifiers_results.csv')}")

    # ── 8. EVALUATE ───────────────────────────────────────────────────────────
    metrics_df = evaluate_models(
        trained_models=trained_models,
        X_test_df=X_test_df,
        y_test_df=y_test_df,
        embeddings_col=embeddings_col,
        label_column=args.label_column,
        save_path=eval_dir,
        train_val_metrics=train_val_metrics,
        seed=args.seed,
    )
    DataProcessing.save_to_file(metrics_df, path=eval_dir, prefix='metrics_summary_ml_models',
                                save_file_type='csv', include_version=False)
    print(f"✓ Metrics saved: {os.path.join(eval_dir, 'metrics_summary_ml_models.csv')}")

    # ── 9. EXPLAIN ────────────────────────────────────────────────────────────
    if args.explainability:
        generate_all_explanations(
            trained_models=trained_models,
            X_train_df=X_train_df,
            embeddings_col=embeddings_col,
            text_col=args.text_column,
            save_path=eval_dir,
        )

    # ── 10. LOG ───────────────────────────────────────────────────────────────
    create_experiment_log(args, experiment_name, seed_dir, ml_model_names, splits, removed_dict, args.embedding_model)

    # ── DONE ──────────────────────────────────────────────────────────────────
    print("\n" + "=" * 40)
    print("PIPELINE COMPLETE")
    print("=" * 40)
    print(f"Experiment:      {experiment_name}")
    print(f"Dataset:         {args.dataset}")
    print(f"Embedding model: {args.embedding_model}")
    print(f"✓ All outputs:   {experiment_dir}\n")