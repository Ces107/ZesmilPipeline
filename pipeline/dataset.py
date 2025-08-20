import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class MILDataset(Dataset):
    def __init__(self, csv_file, embedding_dir, center_filter=None, concat_conch_uni=False, uni_dir=None,
                 conch_dir=None, normalize=False):
        """
        Args:
          csv_file (str): Path to the CSV file.
          embedding_dir (str): Directory with the embeddings (.npy).
          center_filter (str, optional): If specified (and different from 'BOTH'),
            it filters rows whose 'Name_Image' field does not start with this value.
          concat_conch_uni (bool): Whether to concatenate CONCH and UNI embeddings.
          uni_dir (str): Directory for UNI embeddings.
          conch_dir (str): Directory for CONCH embeddings.
          normalize (bool): If True, apply L2 normalization to embeddings.
        """
        self.concat_conch_uni = concat_conch_uni
        self.uni_dir = uni_dir
        self.conch_dir = conch_dir
        self.embedding_dir = embedding_dir
        self.normalize = normalize

        # Load dataset
        self.data = pd.read_csv(csv_file, header=0, index_col=0).reset_index()
        self.data['Name_Image'] = self.data['Name_Image'].astype(str)

        # Apply center filtering
        if center_filter is not None and center_filter.upper() != "BOTH":
            self.data = self.data[self.data['Name_Image'].str.startswith(center_filter.upper())].reset_index(drop=True)
        else:
            self.data = self.data.reset_index(drop=True)

        # Filter valid embeddings and update dataset accordingly
        self._filter_valid_embeddings()

        # Dynamically determine the embedding dimension from the first sample.
        if len(self.data) > 0:
            row = self.data.iloc[0]
            if self.concat_conch_uni:
                uni_path = os.path.join(self.uni_dir, f"{row['Name_Image']}.npy")
                conch_path = os.path.join(self.conch_dir, f"{row['Name_Image']}.npy")
                uni_embedding = np.load(uni_path)
                conch_embedding = np.load(conch_path)
                self.embedding_dim = uni_embedding.shape[1] + conch_embedding.shape[1]
            else:
                emb_path = os.path.join(self.embedding_dir, f"{row['Name_Image']}.npy")
                embedding = np.load(emb_path)
                self.embedding_dim = embedding.shape[1]
        else:
            self.embedding_dim = None

    def _filter_valid_embeddings(self):
        valid_indices = []
        for idx, row in self.data.iterrows():
            emb_path = os.path.join(self.embedding_dir, f"{row['Name_Image']}.npy")

            # If concatenation is enabled, both UNI and CONCH must exist.
            if self.concat_conch_uni:
                uni_path = os.path.join(self.uni_dir, f"{row['Name_Image']}.npy")
                conch_path = os.path.join(self.conch_dir, f"{row['Name_Image']}.npy")
                if os.path.exists(uni_path) and os.path.exists(conch_path):
                    valid_indices.append(idx)
                else:
                    print(f"[WARN] Missing embeddings for concatenation: {uni_path} or {conch_path}")
            else:
                if os.path.exists(emb_path):
                    valid_indices.append(idx)
                else:
                    print(f"[WARN] Embedding not found: {emb_path}")

        self.data = self.data.iloc[valid_indices].reset_index(drop=True)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        emb_path = os.path.join(self.embedding_dir, f"{row['Name_Image']}.npy")

        if self.concat_conch_uni:
            uni_path = os.path.join(self.uni_dir, f"{row['Name_Image']}.npy")
            conch_path = os.path.join(self.conch_dir, f"{row['Name_Image']}.npy")
            uni_embedding = np.load(uni_path)  # (n_instances, 1024)
            conch_embedding = np.load(conch_path)  # (n_instances, 512)

            # Ensure embeddings have the same number of instances.
            if uni_embedding.shape[0] != conch_embedding.shape[0]:
                raise ValueError(
                    f"Mismatch in instance count for {row['Name_Image']}: UNI ({uni_embedding.shape[0]}) vs CONCH ({conch_embedding.shape[0]})")
            # Concatenate along feature dimension.
            embeddings = np.concatenate([uni_embedding, conch_embedding], axis=1)  # (n_instances, 1024+512)
        else:
            embeddings = np.load(emb_path)  # (n_instances, L)

        if self.normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            embeddings = embeddings / norms

        try:
            label = int(row['GT'])
        except Exception as e:
            raise ValueError(f"Error converting label '{row['GT']}' to integer for image {row['Name_Image']}: {e}")

        return torch.tensor(embeddings, dtype=torch.float32), torch.tensor(label, dtype=torch.long)
