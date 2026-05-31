


from pathlib import Path
import sys

import cv2
import numpy as np

from FaceRecognizer import FaceRecognizer


def compute_ref_embedding(ref_folder: str) -> np.ndarray:

    face_recognizer = FaceRecognizer()

    ref_folder = Path(ref_folder)
    if not ref_folder.is_dir():
        print(f"Erreur : {ref_folder} n'est pas un dossier valide.")
        sys.exit(1)
    
    embeddings = []

    exts = {".jpg", ".jpeg", ".png"}
    list_images = [p for p in ref_folder.iterdir() if p.suffix.lower() in exts]

    for img_path in list_images:
        image = cv2.read(str(img_path))
        faces = face_recognizer.process_image(image)
        print(len(faces), "visage(s) détecté(s) dans", img_path)
        if faces:
            embeddings.append(faces[0]["embedding"])

    if not embeddings:
        print(f"Erreur : aucun visage détecté dans {ref_folder}.")
        sys.exit(1)
    print(f"Embeddings extraits de {len(embeddings)} image(s) dans {ref_folder}.")
    return np.mean(embeddings, axis=0)


if __name__ == "__main__":
    ref_embedding = compute_ref_embedding("reference")
    np.save("ref_embedding.npy", ref_embedding)