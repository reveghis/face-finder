import io

import boto3
import cv2
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from scrapper_aws import Scraper


def save_matches_local(df_matches: pd.DataFrame,scraper: Scraper, output_dir: str = "matches"):
    output_dir = Path(output_dir)

    for _, row in tqdm(df_matches.iterrows(), total=len(df_matches), desc="Saving locally"):
        folder = output_dir / row['group_name'] / f"{row['album_date']}_{row['album_name']}"
        folder.mkdir(parents=True, exist_ok=True)

        image = scraper.download_image(row['full'])
        print(image.shape)
        if image is None:
            print(f"  Échec du téléchargement de {row['full']}")
            continue
        img = cv2.imdecode(image, cv2.IMREAD_COLOR)

        ext = Path(row['title']).suffix or '.jpg'
        success, buffer = cv2.imencode(ext, img)
        if not success:
            print(f"  Échec de l'encodage de {row['title']}")
            continue

        filepath = folder / row['title']
        with open(filepath, 'wb') as f:
            f.write(buffer.tobytes())




def save_matches_s3(df_matches: pd.DataFrame, s3_bucket: str = 'face-finder-events-2026'):
    scraper = Scraper()
    s3 = boto3.client('s3')

    for _, row in tqdm(df_matches.iterrows(), total=len(df_matches), desc="Saving to S3"):
        image = scraper.download_image(row['full'])
        if image is None:
            print(f"  Échec du téléchargement de {row['full']}")
            continue

        s3_key = f"matches/{row['group_name']}/{row['album_date']}_{row['album_name']}/{row['title']}"

        success, buffer = cv2.imencode('.jpg', image)
        if not success:
            continue

        s3.put_object(
            Bucket=s3_bucket,
            Key=s3_key,
            Body=buffer.tobytes(),
            ContentType='image/jpeg'
        )


if __name__ == "__main__":
    scraper = Scraper(phpsessid="XXXXXXXXXXXXXXXXXXXXXXXXXX")
    response = scraper.s3.get_object(Bucket='face-finder-events-2026', Key='images/df_photo_matches.csv')
    df_matches = pd.read_csv(io.BytesIO(response['Body'].read()))
    save_matches_local(df_matches,scraper)
