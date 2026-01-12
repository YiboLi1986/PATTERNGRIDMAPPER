import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))

import json
import csv
from typing import Any, Dict, List, Union, Optional


class FileReader:
    """
    A utility class for reading files including JSON, CSV, or plain text prompt templates.
    - Supports JSON files
    - Supports CSV files
    - Supports text files (prompt templates)
    """

    @staticmethod
    def load_json(file_path: str) -> Optional[Union[Dict[str, Any], List[Any]]]:
        """
        Loads a JSON file and returns the data as a dictionary or list.

        Args:
            file_path (str): The path to the JSON file.

        Returns:
            dict or list: Parsed JSON data, or None if an error occurs.
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                return json.load(file)
        except FileNotFoundError:
            print(f"Error: JSON file not found at {file_path}.")
        except json.JSONDecodeError:
            print(f"Error: Failed to parse JSON file at {file_path}. Invalid JSON format.")
        except Exception as e:
            print(f"Error: An error occurred while loading JSON file {file_path}: {e}")
        return None

    @staticmethod
    def read_csv(file_path: str, delimiter: str = ',', encoding: str = 'utf-8') -> Optional[List[Dict[str, str]]]:
        """
        Reads a CSV file and returns its content as a list of dictionaries.

        Args:
            file_path (str): The path to the CSV file.
            delimiter (str, optional): The delimiter used in the CSV file. Defaults to ','.
            encoding (str, optional): File encoding. Defaults to 'utf-8'.

        Returns:
            list of dict: Each row represented as a dictionary with column names as keys.
                          Returns None if an error occurs.
        """
        try:
            with open(file_path, 'r', encoding=encoding, newline='') as file:
                reader = csv.DictReader(file, delimiter=delimiter)
                return [row for row in reader]
        except FileNotFoundError:
            print(f"Error: CSV file not found at {file_path}.")
        except Exception as e:
            print(f"Error: An error occurred while reading CSV file {file_path}: {e}")
        return None

    @staticmethod
    def read_prompt_template_from_txt(file_path: str) -> Optional[str]:
        """
        Reads a prompt template string from a text file.

        Args:
            file_path (str): The path to the text file containing the prompt template.

        Returns:
            str: The content of the text file as a string, or None if an error occurs.
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                prompt_template = file.read()
            return prompt_template
        except FileNotFoundError:
            print(f"File not found: {file_path}. Please check the file path.")
            return None
        except Exception as e:
            print(f"An error occurred while reading the file {file_path}: {e}")
            return None
