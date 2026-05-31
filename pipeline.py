from concurrent.futures import ThreadPoolExecutor, as_completed
import sys

import boto3
import cv2
import numpy as np

from tqdm import tqdm 
import pandas as pd
from scrapper_aws import Scraper
import io
from FaceRecognizer import FaceRecognizer


def recognize_all_from_s3(s3_key_df,s3_key_embedding,s3_bucket = 'face-finder-events-2026'):
    s3 = boto3.client('s3')
    #load reference embedding
    response = s3.get_object(Bucket=s3_bucket, Key=s3_key_embedding)
    ref_embedding = np.load(io.BytesIO(response['Body'].read()))

    #load dataframe with s3 keys
    response = s3.get_object(Bucket=s3_bucket, Key=s3_key_df)
    df_photos = pd.read_csv(response['Body'])

    face_recognizer = FaceRecognizer()

    matches = []
    for i, row in tqdm(df_photos.iterrows(), total=len(df_photos), desc="Processing images"):
        if row['s3_key'] is not None:
            response = s3.get_object(Bucket=s3_bucket, Key=row['s3_key'])
            image_data =  response['Body'].read()
            image = cv2.imdecode(np.frombuffer(image_data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                print(f"  Échec du chargement de {row['thumb']}")
                continue

            faces = face_recognizer.process_image(image)
            if not faces:
                print(f"  Aucun visage détecté dans {row['thumb']}")
                continue

            for face_idx, face in enumerate(faces):
                result = face_recognizer.verify(ref_embedding, face["embedding"])
                if result["same_person"]:

                    match_row = row.to_dict()
                    match_row["similarity"] = result["similarity"]
                    match_row["det_score"]  = face["det_score"]
                    match_row["face_box"]   = face["bbox"]
                    matches.append(match_row)
    df_matches = pd.concat(matches, ignore_index=True) if matches else pd.DataFrame()
    s3_key_df = "images/df_photo_matches.csv"
    s3.put_object(
                Bucket=s3_bucket,
                Key=s3_key_df,
                Body=df_matches.to_csv(index=False).encode('utf-8'),
                ContentType='text/csv'
            )

    return df_matches

def recognize_all_from_web(df: pd.DataFrame, embedding: np.ndarray) -> pd.DataFrame:
    scraper = Scraper()
    face_recognizer = FaceRecognizer()

    matches = []
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Scrape & Recognize"):
        # téléchargement direct depuis le site, pas de passage par S3
        image = scraper.download_image(row['thumb'])
        if image is None:
            continue

        faces = face_recognizer.process_image(image)
        if not faces:
            continue

        for face_idx, face in enumerate(faces):
            result = face_recognizer.verify(embedding, face["embedding"])
            if result["same_person"]:
                match_row = row.to_dict()
                match_row["similarity"]     = result["similarity"]
                match_row["det_score"]      = face["det_score"]
                match_row["face_box"]       = face["bbox"]
                matches.append(match_row)
                break  # une seule correspondance suffit par photo

    return pd.DataFrame(matches)



def _process_row_s3(row, ref_embedding, face_recognizer, s3_bucket):
    if row['s3_key'] is None:
        return None
    s3 = boto3.client('s3')  # un client par thread
    try:
        response = s3.get_object(Bucket=s3_bucket, Key=row['s3_key'])
        image = cv2.imdecode(np.frombuffer(response['Body'].read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        for face_idx, face in enumerate(face_recognizer.process_image(image)):
            result = face_recognizer.verify(ref_embedding, face["embedding"])
            if result["same_person"]:
                return {**row.to_dict(),
                        "similarity": result["similarity"],
                        "det_score": face["det_score"],
                        "face_box": face["bbox"]}
    except Exception as e:
        print(f"Erreur {row.get('thumb', '')}: {e}")
    return None


def recognize_all_from_s3_threaded(s3_key_df, s3_key_embedding,
                                    s3_bucket='face-finder-events-2026',
                                    max_workers=8):
    s3 = boto3.client('s3')
    ref_embedding = np.load(io.BytesIO(s3.get_object(Bucket=s3_bucket, Key=s3_key_embedding)['Body'].read()))
    df_photos = pd.read_csv(s3.get_object(Bucket=s3_bucket, Key=s3_key_df)['Body'])
    face_recognizer = FaceRecognizer()  # partagé entre les threads

    matches = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_row_s3, row, ref_embedding, face_recognizer, s3_bucket): i
                   for i, row in df_photos.iterrows()}
        for future in tqdm(as_completed(futures), total=len(df_photos), desc="Processing images"):
            result = future.result()
            if result:
                matches.append(result)

    df_matches = pd.DataFrame(matches) if matches else pd.DataFrame()
    s3.put_object(Bucket=s3_bucket, Key="images/df_photo_matches.csv",
                  Body=df_matches.to_csv(index=False).encode('utf-8'),
                  ContentType='text/csv')
    return df_matches


def _process_row_web(row, ref_embedding, face_recognizer, scraper):
    try:
        image = scraper.download_image(row['thumb'])
        if image is None:
            return None
        for face_idx, face in enumerate(face_recognizer.process_image(image)):
            result = face_recognizer.verify(ref_embedding, face["embedding"])
            if result["same_person"]:
                return {**row.to_dict(),
                        "similarity": result["similarity"],
                        "det_score": face["det_score"],
                        "face_box": face["bbox"]}
    except Exception as e:
        print(f"Erreur {row.get('thumb', '')}: {e}")
    return None


def recognize_all_from_web_threaded(df: pd.DataFrame, embedding: np.ndarray,scraper: Scraper,
                                     max_workers=8) -> pd.DataFrame:
    face_recognizer = FaceRecognizer()

    matches = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_row_web, row, embedding, face_recognizer, scraper): i
                   for i, row in df.iterrows()}
        for future in tqdm(as_completed(futures), total=len(df), desc="Scrape & Recognize"):
            result = future.result()
            if result:
                matches.append(result)

    return pd.DataFrame(matches) if matches else pd.DataFrame()



# ── 4. Exemple d'utilisation ─────────────────────────────────
if __name__ == "__main__":
    s3_key_df = "images/photos_metadata.csv"
    s3_key_embedding = "images/ref_embedding.npy"
    recognize_all_from_s3(s3_key_df,s3_key_embedding)
    sys.exit(0)  # Arrête le script après le pipeline de reconnaissance faciale, sans lancer les tests manuels ci-dessous
