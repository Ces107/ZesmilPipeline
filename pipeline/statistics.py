import os
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
import torch
from torch.utils.data import DataLoader
from pipeline.dataset import MILDataset
from pipeline.models import shABMIL
from pipeline.train import collate_fn


def compute_doctor_ratings(csv_file):
  """
  Compute the ratings for all doctors (Marker_1 to Marker_10) using the entire validation dataset.
  Ratings of -1 are replaced with None so they are ignored in the kappa computation.

  Parameters:
    csv_file (str): Path to the validation CSV file.

  Returns:
    doctor_ratings (dict): Dictionary with keys 'doc1' to 'doc10' mapping to the list of ratings.
    all_ids (list): List of all image identifiers from the validation dataset.
  """
  df = pd.read_csv(csv_file, header=0, index_col=0).reset_index()
  doctor_ratings = {}
  for i in range(1, 11):
    doctor_ratings[f'doc{i}'] = df[f'Marker_{i}'].apply(lambda x: x if x != -1 else None).tolist()
  all_ids = df['Name_Image'].tolist()
  return doctor_ratings, all_ids


def compute_model_predictions(model_path, csv_file, embedding_dir, normalize=False):
  """
  Compute predictions from a trained model over the entire validation dataset.

  Parameters:
    model_path (str): Path to the trained model file (.pth).
    csv_file (str): Path to the validation CSV file.
    embedding_dir (str): Directory with the embeddings (validation set).
    normalize (bool): Whether to apply L2 normalization to the embeddings.

  Returns:
    predictions (list): List of predicted labels for the validation dataset.
  """
  # Directly use the given CSV for the entire validation dataset.
  dataset = MILDataset(csv_file, embedding_dir, normalize=normalize)
  dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  L = dataset.embedding_dim
  model = shABMIL(n_classes=6, L=L, p=0.25).to(device)
  model.load_state_dict(torch.load(model_path, map_location=device))
  model.eval()
  predictions = []
  with torch.no_grad():
    for embeddings, _ in dataloader:
      embeddings = embeddings.squeeze(0).to(device)
      logits, _ = model(embeddings)
      pred = torch.argmax(torch.softmax(logits, dim=1), dim=1).item()
      predictions.append(pred)
  return predictions


def compute_cohen_kappa(ratings1, ratings2):
  pairs = [(r1, r2) for r1, r2 in zip(ratings1, ratings2) if r1 is not None and r2 is not None]
  if len(pairs) == 0:
    return None
  r1, r2 = zip(*pairs)
  return cohen_kappa_score(r1, r2)


def compute_kappa_matrix(doctor_ratings, model_predictions):
  """
  Combine all doctor ratings and model predictions into one matrix that computes
  the pairwise Cohen Kappa agreement.

  Parameters:
    doctor_ratings (dict): Dictionary with doctor keys and their rating lists.
    model_predictions (dict): Dictionary with model names as keys and their predictions.

  Returns:
    matrix (pd.DataFrame): A DataFrame containing the Cohen Kappa agreement values.
  """
  # Combine doctor ratings and model predictions
  raters = {}
  raters.update(doctor_ratings)
  raters.update(model_predictions)
  keys = list(raters.keys())
  matrix = pd.DataFrame(index=keys, columns=keys, dtype=float)
  for i in keys:
    for j in keys:
      kappa = compute_cohen_kappa(raters[i], raters[j])
      matrix.loc[i, j] = kappa if kappa is not None else np.nan
  return matrix
