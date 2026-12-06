import os
import json

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split




class DataProcessing:
    """Utilities for loading, saving, and preprocessing datasets."""

    # ==============================================================
    # PATH HELPERS
    # ==============================================================

    @staticmethod
    def load_base_data_path(script_dir: str) -> str:
        """
        Returns:
            path/to/data
        """
        return os.path.join(script_dir, "../data")

    # ==============================================================
    # FILE OPERATIONS
    # ==============================================================

    @staticmethod
    def load_from_file(
        path: str,
        file_type: str = "csv",
        sep: str = ",",
        encoding: str = "utf-8",
        **kwargs,
    ):
        """
        Load data from file.
        """

        if file_type == "csv":

            encodings_to_try = [
                encoding,
                "utf-8",
                "cp1252",
                "latin1",
                "iso-8859-1",
            ]

            last_exception = None

            for enc in encodings_to_try:

                try:
                    df = pd.read_csv(
                        path,
                        sep=sep,
                        encoding=enc,
                        **kwargs,
                    )

                    print(f"Loaded using encoding: {enc}")

                    return df

                except UnicodeDecodeError as e:
                    last_exception = e
                    continue

            raise last_exception


        elif file_type == "xlsx":
            return pd.read_excel(
                path,
                **kwargs,
            )

        elif file_type == "json":
            return pd.read_json(
                path
            )

        elif file_type == "txt":

            with open(
                path,
                "r",
                encoding=encoding
            ) as f:

                lines = [
                    line.rstrip("\n")
                    for line in f
                ]

            return pd.DataFrame(
                {
                    "Text": lines
                }
            )

        raise ValueError(
            f"Unsupported file type: {file_type}"
        )

    
    @staticmethod
    def save_to_file(
        data,
        path: str,
        prefix: str,
        save_file_type: str,
        append: bool = False,
        **kwargs,
    ) -> None:
        """
        Save data to file.
        """

        os.makedirs(path, exist_ok=True)


        if save_file_type == "json":

            file_name = f"{prefix}.json"

            file_path = os.path.join(
                path,
                file_name,
            )

            with open(
                file_path,
                "w",
                encoding="utf-8",
            ) as f:
                json.dump(
                    data,
                    f,
                    ensure_ascii=False,
                    indent=4,
                )

        elif save_file_type in ["csv", ".csv"]:

            if append:

                file_name = f"{prefix}.csv"
                file_path = os.path.join(
                    path,
                    file_name,
                )

                file_exists = os.path.exists(
                    file_path
                )

                data.to_csv(
                    file_path,
                    mode="a",
                    header=not file_exists,
                    index=False,
                )

            else:

                file_name = f"{prefix}.csv"

                file_path = os.path.join(
                    path,
                    file_name,
                )

                data.to_csv(
                    file_path,
                    index=False,
                )

        else:
            raise ValueError(
                f"Unsupported file type: {save_file_type}"
            )

    # ==============================================================
    # DATAFRAME HELPERS
    # ==============================================================
    
    def concat_dfs(
        dfs: list[pd.DataFrame],
        axis: int = 0,
        ignore_index: bool = True,
    ) -> pd.DataFrame:
        """
        Concatenate DataFrames.
        """

        return pd.concat(
            dfs,
            axis=axis,
            ignore_index=ignore_index,
        )

    def standardize_columns(
        df: pd.DataFrame,
        text_col: str,
        label_col: str,
        standardized_text_col: str = "Base Text Document",
        standardized_label_col: str = "Label",
        label_map: dict | None = None,
    ) -> pd.DataFrame:
        """
        Standardize text and label columns across datasets.
        """

        df = df.copy()

        if label_map is not None:

            if label_col not in df.columns:
                raise ValueError(
                    f"Expected label column '{label_col}' not found."
                )

            df[label_col] = (
                df[label_col]
                .astype(str)
                .str.lower()
                .map(label_map)
            )

        rename_map = {
            text_col: standardized_text_col,
            label_col: standardized_label_col,
        }

        df = df.rename(columns=rename_map)

        if standardized_text_col not in df.columns:
            raise ValueError(
                f"Missing text column '{standardized_text_col}'."
            )

        if standardized_label_col not in df.columns:
            raise ValueError(
                f"Missing label column '{standardized_label_col}'."
            )

        priority_cols = [
            standardized_text_col,
            standardized_label_col,
        ]

        remaining_cols = [
            col
            for col in df.columns
            if col not in priority_cols
        ]

        return df[
            priority_cols +
            remaining_cols
        ]

    def df_to_list(df: pd.DataFrame, col: str = None, type_of_df: str = "Standard") -> list:
        """Convert a DataFrame to a list
        
        Parameters:
        -----------
        df: `pd.DataFrame`
            A DataFrame containing the data
        
        col: `str`
            The column to convert to a list

        type_of_df: `str`
            The type of DataFrame either Standard or Pivot Table

        Returns:
        --------
        list
            A list containing the data from the DataFrame
        """
        if type_of_df == "Standard":
            return df[col].values.tolist()
        elif type_of_df == "Pivot Table":
            return df.index.values.tolist()
        else:
            return "Options: Standard or Pivot Table"
    
    def shuffle_df(df: pd.DataFrame, random_state):
        """Shuffle the data"""
        df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)
        return df


    def split_data(
            features_df, 
            labels_df,
            random_state,
            test_size=None,
            **kwargs):
        """
        Split features and labels into train/test or train/val/test sets.
        
        Parameters
        ----------
        features_df : pd.DataFrame or np.ndarray
            Features to split
        labels_df : pd.DataFrame
            Label columns (e.g., ['Sentence Label', 'Author Type'])
        test_size : float, default=0.2
            Fraction for test set
        val_size : float, default=None
            Fraction for validation set (if None, only train/test split)
        random_state : int, default=42
            Random seed for reproducibility
        stratify_by : str, default=None
            Column name to stratify on (e.g., 'Sentence Label')
            If None, no stratification is used
        
        Returns
        -------
        tuple
            If val_size is None: (X_train, X_test, y_train, y_test)
            If val_size is set: (X_train, X_val, X_test, y_train, y_val, y_test)
        
        Examples
        --------
        # 2-way split with stratification
        X_train, X_test, y_train, y_test = split_data(
            features, labels, stratify_by='Sentence Label'
        )
        
        # 3-way split (60% train, 20% val, 20% test)
        X_train, X_val, X_test, y_train, y_val, y_test = split_data(
            features, labels, val_size=0.2, stratify_by='Sentence Label'
        )
        """
        
        return train_test_split(
            features_df, 
            labels_df, 
            test_size=test_size, 
            random_state=random_state,
        )


    def array_to_df(data: np.array) -> pd.DataFrame:
        """Convert a numpy array to a DataFrame
        
        Parameters:
        -----------
        data: `np.array`
            An array containing the data to convert to a DataFrame

        Returns:
        --------
        `pd.Series`
            A Series containing the data
        """
        return pd.Series(data)

    # ==============================================================
    # PREDICTIVE DISCOURSE: TOLSA
    # ==============================================================
    def load_tolsa_dataset(
        script_dir: str,
        cross_domain: str
    ) -> pd.DataFrame:

        if cross_domain: 
            tolsa_path = os.path.join(
                script_dir,
                "project",
                "tolsa",
                "cross_domain",
                "tolsa_naacl_2026_2027_main_columns_v1.csv",
            )

            tolsa_df = DataProcessing.load_from_file(
                tolsa_path,
                file_type="csv",
            )

            tolsa_df["Base Text Document"] = tolsa_df["Base Sentence"]
            tolsa_df["Predictive Discourse - TOLSA Ground Truth"] = tolsa_df["Ground Truth"]

            tolsa_df["Dataset Name"]    = "TOLSA NAACL 26-27"
            tolsa_df["Data Split"]      = "all"
            tolsa_df["Original Source"] = "https://github.com/ufdatastudio/predictions"

            return tolsa_df

    # ==============================================================
    # FINANCIAL PHRASEBANK
    # ==============================================================
    def load_financial_phrasebank_dataset(
        script_dir: str,
        encoding: str,
        file_type: str,
    ) -> pd.DataFrame:
        """
        File:
            fpb.txt

        Format:
            sentence@label
        """
        if file_type == 'txt':
            fpb_path = os.path.join(
                script_dir,
                "project",
                "sentiment-financialPhraseBank",
                "sentiment-fpb.txt",
            )

            fpb_df = DataProcessing.load_from_file(
                fpb_path,
                file_type="txt",
                encoding=encoding,
            )

            records = []

            for line in fpb_df["Text"]:

                if "@" not in line:
                    continue

                sentence, sentiment = (
                    line.rsplit("@", 1)
                )

                records.append(
                    {
                        "sentence": sentence.strip(),
                        "sentiment": sentiment.strip(),
                    }
                )

            fpb_df = pd.DataFrame(
                records
            )
        elif file_type == 'csv':
            fpb_path = os.path.join(
                script_dir,
                "project",
                "sentiment-financialPhraseBank",
                "sentiment-fpb.csv",
            )
                
            fpb_df = DataProcessing.load_from_file(
                fpb_path,
                file_type="csv",
            )

        fpb_df = DataProcessing.standardize_columns(
            df=fpb_df,
            text_col="sentence",
            label_col="sentiment",
            standardized_text_col="Base Text Document",
            standardized_label_col="Sentiment Ground Truth",
        )

        fpb_df["Dataset Name"] = "financial_phrasebank"
        fpb_df["Data Split"] = "all"
        fpb_df["Original Source"] =  "https://huggingface.co/datasets/takala/financial_phrasebank"

        return fpb_df

    # ==============================================================
    # IMDB
    # ==============================================================
    def load_imdb_dataset(
        script_dir: str,
        data_split: str,
    ) -> pd.DataFrame:
        """
        data_split:
            train
            test
        """

        valid_splits = [
            "train",
            "test",
        ]

        if data_split not in valid_splits:
            raise ValueError(
                f"data_split must be one of {valid_splits}"
            )

        imdb_path = os.path.join(
            script_dir,
            "project",
            f"sentiment-imdb-{data_split}-relabelled",
            f"sentiment-imdb-{data_split}-relabelled.csv",
        )

        imdb_df = DataProcessing.load_from_file(
            imdb_path,
            file_type="csv",
        )

        imdb_df = DataProcessing.standardize_columns(
            df=imdb_df,
            text_col="text",
            label_col="label",
            standardized_text_col="Base Text Document",
            standardized_label_col="Sentiment Ground Truth",
        )

        imdb_df["Dataset Name"] = "imdb"
        imdb_df["Data Split"] = data_split
        imdb_df["Original Source"] =  "https://huggingface.co/docs/transformers/v4.16.2/en/training"

        return imdb_df

    # ==============================================================
    # SEMEVAL 2019 SUGGESTION MINING
    # ==============================================================
    def load_semeval_2019_dataset(
        script_dir: str,
        data_split: str,
        cross_domain: bool = False
    ) -> pd.DataFrame:
        """
        data_split:
            train
            val
            test
        """

        if cross_domain is False:

            valid_splits = [
                "train",
                "val",
                "test",
            ]

            if data_split not in valid_splits:
                raise ValueError(
                    f"data_split must be one of {valid_splits}"
                )

            semeval_path = os.path.join(
                script_dir,
                "project",
                "suggestions-semeval_2019_task",
                f"suggestions-semeval-task_a-{data_split}.csv",
            )

            semeval_df = DataProcessing.load_from_file(
                semeval_path,
                file_type="csv",
            )

            text_col = semeval_df.columns[1]
            label_col = semeval_df.columns[-1]

            semeval_df = DataProcessing.standardize_columns(
                df=semeval_df,
                text_col=text_col,
                label_col=label_col,
                standardized_text_col="Base Text Document",
                standardized_label_col="Subjunctive Mood - Suggestions Ground Truth",
            )

            semeval_df["Dataset Name"] = f"semeval_2019_suggestion_mining-{data_split}"
            semeval_df["Data Split"] = data_split
            semeval_df["Original Source"] =  "https://github.com/Semeval2019Task9/Subtask-A"

            return semeval_df

        if cross_domain:
            semeval_path = os.path.join(
                script_dir,
                "project",
                "suggestions-semeval_2019_task",
                "cross_domain",
                f"suggestions-semeval_2019_task-{data_split}.csv"                
            )

            semeval_df = DataProcessing.load_from_file(
                semeval_path,
                file_type="csv",
            )

            return semeval_df
    
    # ==============================================================
    # YOUTUBE SUGGESTIONS
    # ==============================================================
    def load_youtube_dataset(
        script_dir: str,
    ) -> pd.DataFrame:

        yt_path = os.path.join(
            script_dir,
            "project",
            "suggestions-youTube",
            "suggestions-yt.csv",
        )

        yt_df = DataProcessing.load_from_file(
            yt_path,
            file_type="csv",
            index_col=0,  # treat the first column as the index, not data
        )

        text_col  = yt_df.columns[0]
        label_col = yt_df.columns[1]

        yt_df = DataProcessing.standardize_columns(
            df=yt_df,
            text_col=text_col,
            label_col=label_col,
            standardized_text_col="Base Text Document",
            standardized_label_col="Subjunctive Mood - Suggestions Ground Truth",
        )

        yt_df["Dataset Name"]    = "youtube_suggestions"
        yt_df["Data Split"]      = "all"
        yt_df["Original Source"] = "https://github.com/BurakaKrishna/Suggestion-Mining-Capstone/tree/master"

        return yt_df

    # ==============================================================
    # AMAZON SENTIMENT DATASET
    # ==============================================================
    def load_amazon_dataset(
        script_dir: str,
        full_dataset: bool
    ) -> pd.DataFrame:
        """
        File:
            sentiment-amazon.tsv

        Expected columns:
            review text column
            sentiment label column

        Automatically uses the first column as text and
        second column as the sentiment label.
        """

        if full_dataset:
            amazon_path = os.path.join(
                script_dir,
                "project",
                "sentiment-amazon",
                "sentiment-amazon.tsv",
            )

            amazon_df = DataProcessing.load_from_file(
                amazon_path,
                file_type="csv",
                sep="\t",
                on_bad_lines='skip', 
                low_memory=False
            )

            text_col = 'review_body'
            label_col = 'star_rating'

            amazon_df = DataProcessing.standardize_columns(
                df=amazon_df,
                text_col=text_col,
                label_col=label_col,
                standardized_text_col="Base Text Document",
                standardized_label_col="Sentiment Ground Truth",
            )
            amazon_df['star_rating'] = amazon_df['Sentiment Ground Truth']

            amazon_df["Dataset Name"] = "amazon_sentiment"
            amazon_df["Data Split"] = "all"
            amazon_df["Original Source"] = (
                "https://web.archive.org/web/20201127142707if_/https://s3.amazonaws.com/amazon-reviews-pds/tsv/amazon_reviews_us_Office_Products_v1_00.tsv.gz"
            )

            return amazon_df
        elif full_dataset == False:
                amazon_path = os.path.join(
                    script_dir,
                    "project",
                    "sentiment-amazon",
                    "sentiment-amazon-subsample.csv"
                )

                amazon_df = DataProcessing.load_from_file(
                    amazon_path,
                    file_type="csv",
                    sep=",",
                    on_bad_lines='skip', 
                    low_memory=False
                )

                return amazon_df


    # ==============================================================
    # SENTIMENT DATASETS: FPB + IMDB + AMAZON
    # ==============================================================
    def load_sentiment_dataset(
        script_dir: str,
        cross_domain: bool
    ) -> pd.DataFrame:

        if cross_domain:
            amazon_path = os.path.join(
                script_dir,
                "project",
                "sentiment_combined",
                "cross_domain",
                "sentiment-fpb_imdb_amazon.csv"
            )

            amazon_df = DataProcessing.load_from_file(
                amazon_path,
                file_type="csv",
                sep=",",
                on_bad_lines='skip', 
                low_memory=False
            )

            return amazon_df
# data/project/sentiment_combined/cross_domain/sentiment-fpb_imdb_amazon.csv