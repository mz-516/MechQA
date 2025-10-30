import pandas as pd
from sklearn.model_selection import train_test_split
from Extract_function import QADatasetGenerator


dataset = pd.read_json('Filter_compound/filter_compound_e.json')
# dataset = dataset.iloc[0:200]

xml_directory = "StressDatasetV2/XML"

# Splitting the dataset by DOI to avoid data leakage
dois = dataset['DOI'].unique()
train_dois, val_dois = train_test_split(dois, test_size=0.1, random_state=42)

train_df = dataset[dataset['DOI'].isin(train_dois)].reset_index(drop=True)
val_df = dataset[dataset['DOI'].isin(val_dois)].reset_index(drop=True)


# Instantiate the generator
generator = QADatasetGenerator(base_xml_path=xml_directory)

# Process the training set without detailed logging for efficiency
print("--- Processing Training Set (with detailed logging) ---")
train_qa_pairs, train_no_key = generator.generate_dataset(
    train_df,
    'log/data_log_train.json',
    'Training',
    detailed_logging=True,
)
from datetime import datetime
date_str = datetime.now().strftime("%Y-%m-%d")
generator.save_datasets(date_str, "train", train_qa_pairs, train_no_key)

# Process the validation set without detailed logging for efficiency
print("\n--- Processing Validation Set (optimized for speed) ---")
val_qa_pairs, val_no_key = generator.generate_dataset(
    val_df,
    'log/data_log_val.json',
    'Validation',
    detailed_logging=True,
)
generator.save_datasets(date_str, "val", val_qa_pairs, val_no_key)

print("\nExtraction complete. Results:")
print(f"Train: Found {len(train_qa_pairs)} QA pairs.")
print(f"Val: Found {len(val_qa_pairs)} QA pairs.")
print(f"Skipped {len(train_no_key)+len(val_no_key)} entries.")