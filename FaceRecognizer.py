import numpy as np
from insightface.app import FaceAnalysis
from insightface.utils import face_align

class FaceRecognizer:

    def __init__(self):
        self.app = FaceAnalysis(
            name='buffalo_l',
            allowed_modules=['detection', 'recognition'],
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )


        self.app.prepare(ctx_id=0, det_size=(640, 640))


    def process_image(self, image: np.array) -> list[dict]:
        faces = self.app.get(image)

        results = []
        for face in faces:

            if face.det_score < 0.5:
                continue


            aligned_crop = face_align.norm_crop(image, landmark=face.kps)

            results.append({
                "bbox":      face.bbox.astype(int).tolist(),
                "kps":       face.kps,
                "det_score": round(float(face.det_score), 3),
                "crop":      aligned_crop,          
                "embedding": face.normed_embedding, 
            })


        results.sort(key=lambda f: (f["bbox"][2]-f["bbox"][0]) *
                                (f["bbox"][3]-f["bbox"][1]), reverse=True)
        return results
    
    def verify(self, emb1: np.ndarray, emb2: np.ndarray,
            threshold: float = 0.30) -> dict:
      
        cosine_sim = float(np.dot(emb1, emb2))
        distance   = 1.0 - cosine_sim
        return {
            "same_person": distance < threshold,
            "distance":    round(distance, 4),
            "similarity":  round(cosine_sim * 100, 2),
            "confidence":  "high" if distance < 0.20 else
                        "medium" if distance < threshold else "low"
        }