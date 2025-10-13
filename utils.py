# =========================================================
# utils.py — Helper Functions for Price Prediction Pipeline
# =========================================================

import os
import urllib.request
import multiprocessing
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tqdm import tqdm
from functools import partial
import numpy as np
import re


# =========================================================
# 🖼 IMAGE DOWNLOAD FUNCTIONS
# =========================================================

def download_image(image_link, savefolder):
    """
    Downloads a single image if it doesn't already exist.
    """
    if isinstance(image_link, str):
        filename = Path(image_link).name
        image_save_path = os.path.join(savefolder, filename)
        if not os.path.exists(image_save_path):
            try:
                urllib.request.urlretrieve(image_link, image_save_path)
            except Exception as ex:
                print(f'Warning: Could not download {image_link} - {ex}')
    return


def download_images(image_links, download_folder, workers=16):
    """
    Downloads all images concurrently using multiprocessing.
    """
    if not os.path.exists(download_folder):
        os.makedirs(download_folder)

    download_image_partial = partial(download_image, savefolder=download_folder)

    # Use thread pool for I/O-bound downloads to avoid heavy process spawning on Windows
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(download_image_partial, link) for link in image_links]
        for _ in tqdm(as_completed(futures), total=len(futures)):
            pass


# =========================================================
# 🧠 IMAGE FEATURE EXTRACTION
# =========================================================

def extract_image_features(image_folder, image_links):
    """
    Extracts 2048-D ResNet50 feature embeddings for each image.
    If the image is missing or corrupt, returns a zero-vector.
    """
    # Lazy import to avoid TensorFlow overhead when image features are disabled
    from keras.applications.resnet50 import ResNet50, preprocess_input
    from keras.preprocessing import image
    model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
    features = []

    for link in tqdm(image_links, desc="Extracting image features"):
        path = os.path.join(image_folder, Path(link).name)
        if os.path.exists(path):
            try:
                img = image.load_img(path, target_size=(224, 224))
                x = image.img_to_array(img)
                x = np.expand_dims(x, axis=0)
                x = preprocess_input(x)
                feat = model.predict(x, verbose=0)
                features.append(feat.flatten())
            except Exception as ex:
                print(f"Failed to process {path}: {ex}")
                features.append(np.zeros(2048))
        else:
            features.append(np.zeros(2048))

    return np.array(features)


# =========================================================
# 🧾 STRUCTURED TEXT PARSING FROM catalog_content
# =========================================================

def parse_catalog_content(text):
    """
    Parse key fields from the semi-structured catalog text.
    Extracts: item_name (str), brand (str heuristic), value (float), unit (str),
    bullet_count (int), text_len (int).
    """
    if not isinstance(text, str):
        return {
            'item_name': '',
            'brand': '',
            'value': np.nan,
            'unit': '',
            'bullet_count': 0,
            'text_len': 0,
        }

    item_name = ''
    value = np.nan
    unit = ''
    bullet_count = 0

    # Item Name: <name>
    m = re.search(r'^\s*Item\s+Name:\s*(.*)$', text, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        item_name = m.group(1).strip()

    # Value: <number>
    m = re.search(r'^\s*Value:\s*([0-9]+(?:\.[0-9]+)?)', text, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        try:
            value = float(m.group(1))
        except Exception:
            value = np.nan

    # Unit: <unit>
    m = re.search(r'^\s*Unit:\s*([A-Za-z%\s]+)\s*$', text, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        unit = m.group(1).strip()

    # Bullet points count
    bullet_count = len(re.findall(r'^\s*Bullet\s+Point\s+\d+\s*:', text, flags=re.IGNORECASE | re.MULTILINE))

    # Heuristic brand from item name: take first token before space/comma
    brand = ''
    if item_name:
        brand = re.split(r'[\s,]', item_name.strip())[0]

    return {
        'item_name': item_name,
        'brand': brand,
        'value': value,
        'unit': unit,
        'bullet_count': int(bullet_count),
        'text_len': len(text),
    }


def enrich_with_parsed_fields(df):
    """
    Given a DataFrame with column `catalog_content`, append parsed fields.
    Returns the modified DataFrame (copy-safe expected by caller).
    """
    parsed = df['catalog_content'].apply(parse_catalog_content)
    df = df.copy()
    df['item_name'] = parsed.map(lambda x: x['item_name'])
    df['brand'] = parsed.map(lambda x: x['brand'])
    df['value'] = parsed.map(lambda x: x['value'])
    df['unit'] = parsed.map(lambda x: x['unit'])
    df['bullet_count'] = parsed.map(lambda x: x['bullet_count'])
    df['text_len'] = parsed.map(lambda x: x['text_len'])
    return df
