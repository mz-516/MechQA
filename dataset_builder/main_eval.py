import pandas as pd
from Extract_function import QADatasetGenerator
from datetime import datetime

# AllRecords = pd.read_json("PJ data/Final Codebase/Processed Records/AllRecords.json")
dataset = pd.read_json('filter_compound_e.json')
# random selecting
F1_num = 200
# dataset = dataset.sample(n=F1_num, random_state=42)
print(len(dataset))
dataset = dataset.iloc[0:F1_num]

# Instantiate the generator
xml_directory = "StressDatasetV2/XML"
generator = QADatasetGenerator(base_xml_path=xml_directory)

# Process the training set with detailed logging for debugging
print("Starting extraction.")
# final_df, train_nothing, no_key_df = generator.generate_dataset(
final_df, no_key_df = generator.generate_dataset(
    dataset,
    'log/data_F1_checking.json',
    'F1-200-checking',
    detailed_logging=True
)

print("\nExtraction complete. Results:")
print(f"Found {len(final_df)} QA pairs.")
print(f"Skipped {len(no_key_df)} entries.")

if not final_df.empty:
    print("\nSample of generated QA pairs:")
    # Display the last few columns which contain the QA data
    qa_data_cols = ['context', 'question', 'answers', 'qa_type']
    print(final_df[[col for col in final_df.columns if col in qa_data_cols]].head())

if not no_key_df.empty:
    print("\nSkipped Entries:")
    print(no_key_df[['DOI', 'Reason']])

# To save the data to files:
date_str = datetime.now().strftime("%Y-%m-%d")
# generator.save_datasets(date_str, "extracted_data", final_df, train_nothing, no_key_df)
generator.save_datasets(date_str, "extracted_data_200_orderly", final_df, no_key_df)

