import pandas as pd
from chemdataextractor import Document
from chemdataextractor.doc.text import Paragraph
from nltk.tokenize import sent_tokenize
import string
from os import makedirs
import re
from tqdm import tqdm
import unicodedata


class QADatasetGenerator:
    """
    Generates a question-answering dataset from mechanical property data and
    scientific papers.
    """

    def __init__(self, base_xml_path: str):
        self.base_xml_path = base_xml_path

        # A list of known problematic files to skip.
        self.lack_list = [
            '10.1216/-jbb.v4i4.015', '10.1530/-J-ENG-2015038',
            '10.3882/j.issn.1674-2370.2013.04.005', '10.1182/blood-2010-11-321125',
            '10.3882/j.issn.1674-2370.2013.02.009', '10.3882/j.issn.1674-2370.2009.01.005',
            '10.3882/j.issn.1674-2370.2010.01.011',
            '10.1016/j.ijimpeng.2016.09.004', '10.1016/S0015-1882(04)00351-9',
            '10.1038/s41598-019-45696-w', '10.1007/s11434-015-0923-8',
            '10.1038/ncomms6311', '10.1038/ncomms4186',
            '10.1038/ncomms1758', '10.1038/ncomms3728'
        ]

        # Define mechanical properties and their variations using regular expressions.
        self.property_patterns = {
            'UltimateTensileStrength': [
                re.compile(r'ultimate\s+tensile\s+strength', re.IGNORECASE),
                re.compile(r'\bUTS\b'),
                re.compile(r'tensile\s+strength', re.IGNORECASE),
                re.compile(r'maximum\s+tensile\s+stress', re.IGNORECASE)
            ],
            'YieldStrength': [
                re.compile(r'yield\s+strength', re.IGNORECASE),
                re.compile(r'yield\s+stress', re.IGNORECASE),
                re.compile(r'proof\s+stress', re.IGNORECASE),
                re.compile(r'0\.2%\s+proof\s+stress', re.IGNORECASE),
                re.compile(r'σ_y', re.IGNORECASE),
                re.compile(r'σy', re.IGNORECASE),
                re.compile(r'\bYS\b', re.IGNORECASE)
            ],
            'FractureStrength': [
                re.compile(r'fracture\s+strength', re.IGNORECASE),
                re.compile(r'fracture\s+stress', re.IGNORECASE),
                re.compile(r'breaking\s+strength', re.IGNORECASE),
                re.compile(r'failure\s+stress', re.IGNORECASE)
            ],
            'YoungsModulus': [
                re.compile(r"young['’\s]*s?\s+modulus", re.IGNORECASE),
                re.compile(r'elastic\s+modulus', re.IGNORECASE),
                re.compile(r'modulus\s+of\s+elasticity', re.IGNORECASE),
                re.compile(r'E\s*=', re.IGNORECASE),
                re.compile(r' E ', re.IGNORECASE),
                re.compile(r'Young\s+modulus', re.IGNORECASE)
            ],
            'Ductility': [
                re.compile(r'ductility', re.IGNORECASE),
                re.compile(r'elongation', re.IGNORECASE),
                re.compile(r'deformation', re.IGNORECASE),
                re.compile(r'strain\s+to\s+failure', re.IGNORECASE),
                re.compile(r'fracture\s+strain', re.IGNORECASE),
                re.compile(r'percent\s+elongation', re.IGNORECASE),
                re.compile(r'%\s+elongation', re.IGNORECASE)
            ]
        }

        # New set of exclusion keywords to filter out values that are part of a comparison or change
        self.exclusion_keywords = [
            # re.compile(r'\bdecreased\b', re.IGNORECASE),
            # re.compile(r'\breduced\b', re.IGNORECASE),
            re.compile(r'\breduction of\b', re.IGNORECASE),
            re.compile(r'\bdecreased from\b', re.IGNORECASE),
            re.compile(r'\breduced from\b', re.IGNORECASE),
            re.compile(r'\bfell to\b', re.IGNORECASE),
            re.compile(r'\blower from\b', re.IGNORECASE),
            re.compile(r'\bhigher from\b', re.IGNORECASE),
            re.compile(r'\bcompare with\b', re.IGNORECASE),
            re.compile(r'\bcompared to\b', re.IGNORECASE),
            # re.compile(r'\sfrom\s+[\d\.]+\s*[\w%]+\s*to\s+[\d\.]+\s*[\w%]+', re.IGNORECASE),
            re.compile(r'\sfrom\s+[\d\.]+\s*[\w%]+.*?to\s+[\d\.]+\s*[\w%]+', re.IGNORECASE),
            re.compile(r'\sbetween\s+[\d\.]+\s*[\w%]+\s*and\s+[\d\.]+\s*[\w%]+', re.IGNORECASE),
            re.compile(r'\s+range\s+of', re.IGNORECASE),
            re.compile(r'\bincrement\b', re.IGNORECASE),
        ]

        # New pattern to check for dash-based numerical ranges in the raw value
        self.value_range_pattern = re.compile(r'[\d\.]+\s*(-|–|—)\s*[\d\.]+', re.IGNORECASE)

    def generate_dataset(self, input_df: pd.DataFrame, file_path_log: str, desc: str, detailed_logging: bool = False):
        """
        Main method to process the input DataFrame and generate the QA dataset.

        Args:
            input_df (pd.DataFrame): The input dataset with paper metadata.
            file_path_log (str): The path to the output JSON log file.
            desc (str): A description for the tqdm progress bar.
            detailed_logging (bool): If True, provides detailed reasons for skipped entries.
        """
        all_qa_data = []
        no_key_df = pd.DataFrame()

        for _, row in tqdm(input_df.iterrows(), total=len(input_df), desc=desc):
            doi = row['DOI'].replace('/', '_')
            reason = None

            if not self._check_file(doi):
                reason = "In known problematic file list"
            else:
                try:
                    paragraphs = self._return_whole_paragraphs(doi)
                    if not paragraphs:
                        reason = "No paragraphs found in XML file"
                    else:
                        record_type = row['Record Type']
                        compound = row['Compound'][0].replace('()', '').strip()

                        # --- New check to filter on the raw value itself ---
                        value = str(row['Raw Value'])
                        if self.value_range_pattern.search(value):
                            reason = "Skipped because the raw value is a range."
                            skipped_row = row.to_frame().T
                            skipped_row['Reason'] = reason
                            no_key_df = pd.concat([no_key_df, skipped_row], ignore_index=True)
                            continue
                        # --- End of new check ---

                        unit = self._remove_punc(str(row['Raw Units']))

                        value_unit_re = re.compile(re.escape(str(value)) + r'\s*' + re.escape(str(unit)), re.IGNORECASE)
                        value_unit = f'{value}{unit}' if unit == '%' else f'{value} {unit}'

                        qa_pairs, found_keyword_candidate, exclusion_info = self._find_target_paragraph(paragraphs,
                                                                                                        record_type,
                                                                                                        compound,
                                                                                                        value, unit,
                                                                                                        value_unit,
                                                                                                        value_unit_re,
                                                                                                        detailed_logging)

                        if qa_pairs:
                            for qa_pair in qa_pairs:
                                full_entry = row.to_dict()
                                full_entry.update(qa_pair)
                                all_qa_data.append(full_entry)
                        else:
                            if detailed_logging:
                                if exclusion_info and isinstance(exclusion_info, tuple):
                                    exclusion_reason, sentence = exclusion_info
                                    reason = f"Skipped due to exclusion keyword pattern: '{exclusion_reason}' in sentence: '{sentence}'"
                                elif not found_keyword_candidate:
                                    reason = self._find_missing_keywords_reason(paragraphs, record_type, compound, value_unit)
                                else:
                                     # This should catch cases where a candidate was found but no qa_pairs were generated.
                                     reason = "Skipped due to no valid sentence found within a valid paragraph"
                            else:
                                reason = "Skipped due to no valid sentence found"

                except FileNotFoundError:
                    reason = "XML file not found"
                except Exception as e:
                    reason = f"Error: {type(e).__name__}: {str(e)}"

            if reason:
                skipped_row = row.to_frame().T
                skipped_row['Reason'] = reason
                no_key_df = pd.concat([no_key_df, skipped_row], ignore_index=True)

        qa_pairs_df = pd.DataFrame(all_qa_data)

        if not qa_pairs_df.empty:
            with open(file_path_log, 'w') as log_file:
                qa_pairs_df.to_json(log_file, orient='records', lines=True)

        return qa_pairs_df, no_key_df

    def save_datasets(self, date: str, dir_new: str, qa_pairs_df, no_key_df):
        """Saves the final DataFrames to JSON and Excel files."""
        makedirs(f'{date}/{dir_new}', exist_ok=True)

        if not qa_pairs_df.empty:
            qa_pairs_df.to_json(f'{date}/{dir_new}/{dir_new}_final_whole.json', orient='records', indent=4)
            qa_pairs_df.to_excel(f'{date}/{dir_new}/{dir_new}_final_whole.xlsx', index=False)

        no_key_df.to_excel(f'{date}/{dir_new}/{dir_new}_final_no_key.xlsx', index=False)

    def _find_target_paragraph(self, paragraphs, type_rd, compound, value, unit,
                               value_unit, value_unit_re, detailed_logging):
        """
        Finds the best paragraph containing the compound, value, and a mention of the
        specific property.
        """
        if not paragraphs:
            return [], False, None

        found_contexts = []
        found_keyword_candidate = False
        exclusion_reason = None

        # Loop through each paragraph to find a candidate with all keywords
        for paragraph in paragraphs:
            normalized_paragraph = self._normalize_text(paragraph)
            sentences = sent_tokenize(normalized_paragraph)

            paragraph_is_valid = False

            has_value_unit_paragraph = bool(value_unit_re.search(normalized_paragraph))
            has_compound_paragraph = self._compound_in_text(compound, normalized_paragraph)
            if has_value_unit_paragraph and has_compound_paragraph:
                has_property_paragraph = self._find_property_mentions(normalized_paragraph, type_rd)
                if has_property_paragraph:
                    paragraph_is_valid = True

            if paragraph_is_valid:
                relevant_sentence_indices = []
                key_sentence_indices = []
                for i, sentence in enumerate(sentences):
                    # Check if the sentence has the core keywords
                    has_value_unit = bool(value_unit_re.search(sentence))
                    has_compound = self._compound_in_text(compound, sentence)
                    has_property = self._find_property_mentions(sentence, type_rd)

                    is_exclusion = any(pattern.search(sentence) for pattern in self.exclusion_keywords)
                    if has_value_unit and has_property and is_exclusion:
                        if detailed_logging:
                            exclusion_reason = self._find_exclusion_reason(sentence)
                        return [], True, (exclusion_reason, sentence)

                    if has_value_unit and has_compound and has_property:
                        # Check if this valid sentence contains an exclusion keyword
                        key_sentence_indices.append(i)

                    else:
                        # If the sentence does not have all the keywords, but has some,
                        # we still track it for context if we find a valid sentence later.
                        if has_value_unit or has_compound: # or has_property:
                            relevant_sentence_indices.append(i)

                found_keyword_candidate = True
                if len(normalized_paragraph) > 2000:
                    full_context_flag = False
                    start_idx = min(relevant_sentence_indices) if relevant_sentence_indices else 0
                    end_idx = max(relevant_sentence_indices) if relevant_sentence_indices else len(sentences)
                    context_sentences = sentences[start_idx:end_idx + 1]
                    full_context = ' '.join(context_sentences)

                    # check if all
                    has_value_unit_full_context = bool(value_unit_re.search(full_context))
                    has_compound_full_context = self._compound_in_text(compound, full_context)
                    if has_value_unit_full_context and has_compound_full_context:
                        has_property_full_context = self._find_property_mentions(full_context, type_rd)
                    if has_value_unit_full_context and has_compound_full_context and has_property_full_context:
                        full_context_flag = True
                    # else double-reduce
                    if len(full_context) > 2000 or not full_context_flag:
                        start_idx = min(key_sentence_indices) if key_sentence_indices else 0
                        end_idx = max(key_sentence_indices) if key_sentence_indices else len(sentences)
                        context_sentences = sentences[start_idx:end_idx + 1]
                        full_context = ' '.join(context_sentences)
                        if len(full_context) > 2000:
                            return [], True, ('too long'+str(len(full_context)), full_context)
                else:
                    full_context = normalized_paragraph

                found_contexts.append(full_context)
                break

        target_qa_pairs = []
        for context in found_contexts:
            target_qa_pairs.extend(self._generate_qa_pairs(type_rd, compound, value, unit, context))

        # if not found_keyword_candidate:
        if not found_keyword_candidate and detailed_logging:
            missing_reason = self._find_missing_keywords_reason(paragraphs, type_rd, compound, value_unit)
            return [], False, missing_reason

        return target_qa_pairs, found_keyword_candidate, exclusion_reason

    def _generate_qa_pairs(self, type_rd, compound, value, unit, context):
        """Generates three types of QA pairs based on the extracted data."""
        value_unit = f'{value}{unit}' if unit == '%' else f'{value} {unit}'
        qa_pairs = []

        property_name_lower = (
            type_rd
            .replace('sModulus', 's modulus')
            .replace('Strength', ' strength')
            .replace('UltimateTensile', 'ultimate tensile')
            .lower()
        )

        # Type 1: Numeric Lookup
        value_unit_re = re.compile(re.escape(str(value)) + r'\s*' + re.escape(str(unit)), re.IGNORECASE)
        match = value_unit_re.search(context)

        # Type 1: Numeric Lookup
        if match:
            answer_start_1 = match.start()
            answer_text_1 = match.group(0)
            question_1 = f"What is the {property_name_lower} of {compound}?"
            qa_pairs.append({
                'context': context,
                'question': question_1,
                'answers': {'text': [answer_text_1], 'answer_start': [answer_start_1]},
                'qa_type': 'Numeric Lookup'
            })

        # Type 2: Entity Lookup
        answer_start_2 = self._check_and_return_index(compound.strip(), context)
        if answer_start_2 != -1:
            question_2 = f"Which compound has a {property_name_lower} of {value_unit}?"
            qa_pairs.append({
                'context': context,
                'question': question_2,
                'answers': {'text': [compound.strip()], 'answer_start': [answer_start_2]},
                'qa_type': 'Entity Lookup'
            })

        # Type 3: Property Identification
        answer_start_3 = -1
        answer_text = None
        for pattern in self.property_patterns.get(type_rd, []):
            match = pattern.search(context)
            if match:
                answer_text = match.group(0)
                answer_start_3 = match.start()
                break

        if answer_start_3 != -1 and answer_text:
            question_3 = f"According to the paragraph, which mechanical property is {value_unit} for {compound}?"
            qa_pairs.append({
                'context': context,
                'question': question_3,
                'answers': {'text': [answer_text], 'answer_start': [answer_start_3]},
                'qa_type': 'Property Identification'
            })
        return qa_pairs

    def _compound_in_text(self, compound: str, text: str) -> bool:
        """
        Case-insensitive compound match that tolerates spaces/underscores differences.
        Example: 'PO3G1000 _ 0.95' will match 'PO3G1000_0.95' or 'PO3G1000  0.95'.
        """
        # Split the compound on runs of spaces/underscores, escape each piece, then
        # rejoin with a pattern that matches zero or more spaces/underscores.
        parts = re.split(r'[\s_]+', compound.strip())
        pattern = r'[\s_]*'.join(map(re.escape, parts))
        return re.search(pattern, text, flags=re.IGNORECASE) is not None

    def _return_whole_paragraphs(self, doi: str) -> list or None:
        """Returns each paragraph as a list from an XML file."""
        doi_sanitized = doi.replace('/', '_')
        try:
            with open(f'{self.base_xml_path}/{doi_sanitized}.xml', 'rb') as f:
                doc = Document.from_file(f)
                return [i.text for i in doc.elements if isinstance(i, Paragraph)]
        except FileNotFoundError:
            return None

    def _find_property_mentions(self, text: str, property_name: str) -> bool:
        """Checks if the specified mechanical property is mentioned in the text."""
        patterns = self.property_patterns.get(property_name)
        if not patterns:
            return False

        for pattern in patterns:
            if pattern.search(text):
                return True
        return False

    def _find_missing_keywords_reason(self, paragraphs, type_rd, compound, value_unit):
        """Finds which keyword (or keywords) was missing from all paragraphs."""

        found_property, found_compound, found_value_unit = False, False, False

        for paragraph in paragraphs:
            normalized_paragraph = self._normalize_text(paragraph)

            if self._find_property_mentions(normalized_paragraph, type_rd):
                found_property = True
            if self._compound_in_text(compound, normalized_paragraph):
                found_compound = True
            if value_unit in normalized_paragraph:
                found_value_unit = True

        missing_keywords = []
        if not found_property:
            missing_keywords.append(f"Property ('{type_rd}')")
        if not found_compound:
            missing_keywords.append(f"Compound ('{compound.strip()}')")
        if not found_value_unit:
            missing_keywords.append(f"Value/Unit ('{value_unit}')")

        if missing_keywords:
            return "Skipped because these keywords were missing from all paragraphs: " + ', '.join(missing_keywords)

        return "Can not find in one paragraph"

    def _find_exclusion_reason(self, text):
        """Finds the specific exclusion keyword that caused a sentence to be skipped."""
        for pattern in self.exclusion_keywords:
            if pattern.search(text):
                return pattern.pattern
        return "Unknown exclusion pattern"

    def _check_file(self, file_name: str) -> bool:
        """Checks if a file is in the list of known problematic files."""
        return file_name not in self.lack_list

    def _normalize_text(self, text: str) -> str:
        """Normalizes whitespace and removes unicode non-breaking spaces."""
        text = text.replace('\xa0', ' ')
        text = unicodedata.normalize("NFKC", text)
        return re.sub(r'\s+', ' ', text)

    def _remove_punc(self, text: str) -> str:
        """Normalizes the unit by removing punctuation."""
        if text == "%":
            return text
        else:
            return "".join(ch for ch in text if ch not in set(string.punctuation))

    def _check_and_return_index(self, keyword: str, text: str) -> int:
        """
        Find the start index of a keyword (compound) allowing flexible spaces/underscores,
        case-insensitive. Returns -1 if not found.
        """
        parts = re.split(r'[\s_]+', keyword.strip())
        pattern = r'[\s_]*'.join(map(re.escape, parts))
        match = re.search(pattern, text, flags=re.IGNORECASE)
        return match.start() if match else -1

    def _find_sentence_index(self, word: str, sentence_list: list) -> list:
        """Finds all indices of sentences containing a specific word."""
        return [index for index, sentence in enumerate(sentence_list) if word in sentence]



