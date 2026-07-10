import pathlib
import json
import csv
import logging
from typing import List, Dict, Any

# Configure a basic logger that writes to the Blind_Test_2026/logs directory
log_dir = pathlib.Path('Blind_Test_2026') / 'logs'
log_dir.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    filename=log_dir / 'pipeline.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
)

def load_json(path: pathlib.Path) -> Dict[str, Any]:
    """Load a JSON file and return its contents.
    Returns an empty dict if the file does not exist.
    """
    if not path.is_file():
        logging.warning(f'JSON file not found: {path}')
        return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def write_csv(path: pathlib.Path, rows: List[Dict[str, Any]], header: List[str]):
    """Write rows to a CSV file with the given header.
    Overwrites any existing file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    logging.info(f'Wrote CSV: {path}')

def read_csv(path: pathlib.Path) -> List[Dict[str, Any]]:
    """Read a CSV into a list of dictionaries.
    Returns empty list if file missing.
    """
    if not path.is_file():
        logging.error(f'CSV file not found: {path}')
        return []
    with open(path, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        return list(reader)

def ensure_dir(path: pathlib.Path):
    """Create a directory if it does not exist."""
    path.mkdir(parents=True, exist_ok=True)
    logging.info(f'Ensured directory exists: {path}')

def log_error(message: str, log_file: pathlib.Path):
    """Append an error message to a specific log file."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(message + '\n')
    logging.error(message)
