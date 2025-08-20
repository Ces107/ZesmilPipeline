import json
import argparse
from dataclasses import dataclass, asdict
from typing import List, Optional

import torch
from pipeline.pipeline_runner import run_pipeline
from pipeline.statistics import compute_doctor_ratings, compute_model_predictions, compute_kappa_matrix
import yaml


def main():
  parser = argparse.ArgumentParser(description='Suite of MIL experiments for skin classification.')
  parser.add_argument('--train_csv', type=str, default='/app/data/csv/train.csv')
  parser.add_argument('--val_csv', type=str, default='/app/data/csv/val.csv')
  parser.add_argument('--test_csv', type=str, default='/app/data/csv/test.csv')
  parser.add_argument('--embedding_dir', type=str, default='/app/data/embeddings_v2/UNI')
  parser.add_argument('--embedding_dim', type=int, default=None)  # Set dynamically from data if None.
  parser.add_argument('--output_dir', type=str, default='/app/output')
  parser.add_argument('--hidden_dim', type=int, default=1024)
  parser.add_argument('--lr', type=float, default=5e-5)
  parser.add_argument('--epochs', type=int, default=25)  # Fixed for experiments.
  parser.add_argument('--patience', type=int, default=8)  # Fixed for experiments.
  parser.add_argument('--experiment_name', type=str, default='NO_NAME', help="Experiment name.")
  parser.add_argument('--train_center', type=str, default='BOTH')
  parser.add_argument('--val_center', type=str, default='BOTH')
  parser.add_argument('--model_base', type=str, default=None)
  parser.add_argument('--majority_voting', type=bool, default=False)
  parser.add_argument('--dropout', type=float, default=0.25, help='Dropout rate for MIL models.')
  parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay for the optimizer.')
  parser.add_argument('--generate_plots', action='store_true', help='Generate training and evaluation plots.')
  parser.add_argument('--uni_dir', type=str, default='/app/data/embeddings_v2/UNI')
  parser.add_argument('--plip_dir', type=str, default='/app/data/embeddings_v2/PLIP')
  parser.add_argument('--transpath_dir', type=str, default='/app/data/embeddings_v2/TransPath')
  parser.add_argument('--gigapath_dir', type=str, default='/app/data/embeddings_v2/gigapath')
  parser.add_argument('--titan_dir', type=str, default='/app/data/embeddings_v2/TITAN')
  parser.add_argument('--conch_dir', type=str, default='/app/data/embeddings_v2/CONCH')
  parser.add_argument('--concat_conch_uni', type=bool, default=False, help="Concatenate CONCH and UNI embeddings.")
  parser.add_argument('--normalize', type=bool, default=False, help="Apply L2 normalization to input embeddings.")
  parser.add_argument('--config_file', type=str, default=None,
                      help='Optional JSON/YAML file defining experiment configurations.')
  args = parser.parse_args()

  @dataclass
  class ExperimentConfig:
    """Configuration for a single experiment.

    Attributes:
      experiment_name: Name used for logging and outputs.
      embedding_dir: Directory containing embeddings for the experiment.
      concat_conch_uni: Whether to concatenate CONCH and UNI embeddings.
      Additional fields may be added to override parser defaults.
    """
    experiment_name: str
    embedding_dir: str
    concat_conch_uni: bool = False
    dropout: Optional[float] = None
    weight_decay: Optional[float] = None
    generate_plots: Optional[bool] = None

  # Load experiments from config file if provided; otherwise use a default example.
  if args.config_file:
    with open(args.config_file, 'r') as fh:
      if args.config_file.endswith(('.yaml', '.yml')):
        experiment_dicts = yaml.safe_load(fh)
      else:
        experiment_dicts = json.load(fh)
    experiments: List[ExperimentConfig] = [ExperimentConfig(**exp) for exp in experiment_dicts]
  else:
    experiments: List[ExperimentConfig] = [
      ExperimentConfig(
        experiment_name='uni_baseline_shABMIL',
        embedding_dir='/app/data/embeddings_v2/UNI',
        concat_conch_uni=False,
      )
    ]

  # Run each experiment sequentially with error handling
  for exp in experiments:
    args.__dict__.update(asdict(exp))
    print("\n" + "=" * 60)
    print(f"STARTING EXPERIMENT: {args.experiment_name}")
    print("=" * 60 + "\n")
    run_pipeline(args)



if __name__ == "__main__":
  main()
