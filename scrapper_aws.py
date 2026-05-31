import json
import os
import sys

import pandas as pd
import boto3
import requests

import numpy as np
from bs4 import BeautifulSoup
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import re
from concurrent.futures import ThreadPoolExecutor, as_completed


class Scraper:
    def __init__(
        self,
        s3_bucket = 'face-finder-events-2026',
        phpsessid = 'XXXXXXXXXXXXXXXXXXXXXXXXXX',
    ):
        self.base_url  = "http://XXXXXXXXXXX.fr"
        self.s3_bucket = s3_bucket
        self.phpsessid = phpsessid
        self.session   = self.build_session()
        self.s3        = boto3.client('s3')




    # ── Session avec retry + cookie ──────────────────────────────
    def build_session(self) -> requests.Session:
        session = requests.Session()
        retry = Retry(total=3, backoff_factor=1.0,
                    status_forcelist=[429, 500, 502, 503, 504])
        session.mount('http://', HTTPAdapter(max_retries=retry))
        session.mount('https://', HTTPAdapter(max_retries=retry))

        session.headers.update({'User-Agent': 'Mozilla/5.0'})

        if self.phpsessid:
            session.cookies.set('PHPSESSID', self.phpsessid)
        return session



    def upload_to_s3(self, image: np.ndarray, s3_key: str) -> bool:
        try:
            self.s3.put_object(
                Bucket=self.s3_bucket,
                Key=s3_key,
                Body=image.tobytes(),
                ContentType='image/jpeg',
            )
            return True
        except Exception as e:
            print(f"S3 upload error: {e}")
            return False


    def get_album_photos_df(self,album_id: int) -> pd.DataFrame:
        response = self.session.get(f"{self.base_url}/album.php?id={album_id}", timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')

        intro = soup.find('section', attrs={'class': 'main'})
        name_album = intro.h2.text.strip()
        date = intro.p.text.strip()
        print(f"\n→ {name_album}, {date}")


        script_tag = None
        for script in soup.find_all('script'):
            if script.string and 'const photos' in script.string:
                script_tag = script.string
                break
        
        if not script_tag:
            return pd.DataFrame()

        match = re.search(
            r'const\s+photos\s*=\s*(\[[\s\S]*?\]);',
            script_tag
        )


        if not match:
            return pd.DataFrame()
        
        photos = json.loads(match.group(1))

        df = pd.DataFrame(photos)

        df['thumb'] = self.base_url + '/' + df['thumb'].str.lstrip('/')
        df['full']  = self.base_url + '/' + df['full'].str.lstrip('/')
        df['title']  = df['full'].str.split('/').str[-1]
        df["album_name"] = name_album
        df["album_date"] = date
        return df

    def get_group_photos_df(self, group_id:int, group_name: str) -> pd.DataFrame:
        response = self.session.get(f"{self.base_url}/albums.php?id={group_id}", timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')
        albums = soup.find_all('article', attrs={'class': 'item'})
        ids = [album.get('id') for album in albums]
        print(f"{len(ids)} albums trouvés")
        if len(ids)<2:
            print(f"  Attention : peu d'albums trouvés pour le groupe {group_name} (ID {group_id})")
            sys.exit(1)
        all_dfs = []

        for j in tqdm(ids, desc="Albums"):
            df = self.get_album_photos_df(j)
            if df.empty:
                print(f"  Aucune photo trouvée pour l'album ID {j}.")
                continue
            df['group_name'] = group_name
            df['group_id'] = group_id
            df['album_id'] = j
            all_dfs.append(df)

        df_all_year = pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

        return df_all_year


    def get_all_groups_photos_df(self, groups: dict) -> pd.DataFrame:
        all_groups_dfs = []
        for id_group, name_group in groups.items():
            print(f"\n=== Groupe {name_group} (ID {id_group}) ===")
            df_group = self.get_group_photos_df(id_group, name_group)
            if not df_group.empty:
                all_groups_dfs.append(df_group)

        df_all = pd.concat(all_groups_dfs, ignore_index=True) if all_groups_dfs else pd.DataFrame()
        return df_all

    def download_image(self, url: str) -> np.ndarray | None:
        response = self.session.get(url, timeout=30)
        if response.status_code != 200:
            return None
        image_array = np.frombuffer(response.content, dtype=np.uint8)
        return image_array


    def download_and_upload_images(self, df: pd.DataFrame):
        stats = {'uploaded': 0, 'errors': 0}
        df["s3_key"] = None
        for i, row in tqdm(df.iterrows(), total=len(df), desc="Processing images"):

            image = self.download_image( row['thumb'])

            if image is None:
                print(f"  Échec du téléchargement de {row['thumb']}")
                stats['errors'] += 1
                continue

            s3_key  = f"images/{row['group_id']}/{row['album_id']}/{row['title']}"

            if self.upload_to_s3(image, s3_key):
                stats['uploaded'] += 1
                df.at[i, "s3_key"] = s3_key
            else:
                stats['errors'] += 1

        print(f"\nTerminé : {stats}")

        return df, stats




    def process_one(self,row):
        image = self.download_image(row['thumb'])
        if image is None:
            return row.name, None, 'error'
        s3_key = f"images/{row['group_id']}/{row['album_id']}/{row['title']}"
        if self.upload_to_s3(image, s3_key):
            return row.name, s3_key, 'ok'
        return row.name, None, 'error'
        

    def download_and_upload_images_threaded(self, df: pd.DataFrame, max_worker = 8):
        stats = {'uploaded': 0, 'errors': 0}
        df["s3_key"] = None

        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = {executor.submit(self.process_one, row): i
                    for i, row in df.iterrows()}
            for future in tqdm(as_completed(futures), total=len(df), desc="Processing"):
                idx, s3_key, status = future.result()
                if status == 'ok':
                    df.at[idx, 's3_key'] = s3_key
                    stats['uploaded'] += 1
                else:
                    stats['errors'] += 1

        print(f"\nTerminé : {stats}")
        return df, stats



    def run(self,groups: dict):
        df = self.get_all_groups_photos_df(groups)
        df.to_csv("photos_metadata.csv", index=False)
        print(f"Total photos collected: {len(df)}")

        df, stats = self.download_and_upload_images_threaded(df) 

        # sauvegarde des dans bucket dataframe avec chemins S3
        s3_key = "images/photos_metadata.csv"
        try:
            self.s3.put_object(
                Bucket=self.s3_bucket,
                Key=s3_key,
                Body=df.to_csv(index=False).encode('utf-8'),
                ContentType='text/csv'
            )
        except Exception as e:
            print(f"S3 upload error: {e}")

        df.to_csv("photos_metadata.csv", index=False)
        print("Données avec chemins S3 sauvegardées dans photos_metadata.csv")
        stats_summary = f"Total: {len(df)}, Uploaded: {stats['uploaded']}, Errors: {stats['errors']}"
        print(stats_summary)

# ── Main ──────────────────────────────────────────────────────
if __name__ == '__main__':
    scraper = Scraper()
    group_dict = {61 : "RDD 2024", 56: "RDD 2023",65 : "2025-2026", 60: "2024-2025", 55: "2023-2024", 51: "2022-2023", 47: "2021-2022", 46: "2020-2021"}
    scraper.run(group_dict)