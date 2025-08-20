##############################
# run_pipeline.py (Pipeline) #
##############################

import os
import time
import torch
from torch.utils.data import DataLoader
from pipeline.models import shABMIL, TransMIL
from pipeline.dataset import MILDataset
from pipeline.train import collate_fn, train_epoch, validate
from pipeline.reports import save_txt_report, save_excel_report


def run_pipeline(args):
  # Preparar carpeta de salida y dispositivo
  os.makedirs(args.output_dir, exist_ok=True)
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  exp_suffix = f"_{args.experiment_name}" if args.experiment_name != "NO_NAME" else ""
  txt_report_path = os.path.join(args.output_dir, f"report{exp_suffix}.txt")
  xls_report_path = os.path.join(args.output_dir, f"report{exp_suffix}.xlsx")

  train_center_filter = args.train_center.upper() if args.train_center.upper() != "BOTH" else None
  val_center_filter = args.val_center.upper() if args.val_center.upper() != "BOTH" else None

  train_dataset = MILDataset(
    args.train_csv,
    args.embedding_dir,
    center_filter=train_center_filter,
    concat_conch_uni=args.concat_conch_uni,
    uni_dir=args.uni_dir,
    conch_dir=args.conch_dir,
    normalize=args.normalize
  )

  val_dataset = MILDataset(
    args.val_csv,
    args.embedding_dir,
    center_filter=val_center_filter,
    concat_conch_uni=args.concat_conch_uni,
    uni_dir=args.uni_dir,
    conch_dir=args.conch_dir,
    normalize=args.normalize
  )

  test_dataset_all = MILDataset(
    args.test_csv,
    args.embedding_dir,
    concat_conch_uni=args.concat_conch_uni,
    uni_dir=args.uni_dir,
    conch_dir=args.conch_dir,
    normalize=args.normalize
  )

  test_dataset_hcuv = MILDataset(
    args.test_csv,
    args.embedding_dir,
    center_filter="HCUV",
    concat_conch_uni=args.concat_conch_uni,
    uni_dir=args.uni_dir,
    conch_dir=args.conch_dir,
    normalize=args.normalize
  )

  test_dataset_husc = MILDataset(
    args.test_csv,
    args.embedding_dir,
    center_filter="HUSC",
    concat_conch_uni=args.concat_conch_uni,
    uni_dir=args.uni_dir,
    conch_dir=args.conch_dir,
    normalize=args.normalize
  )

  if args.embedding_dim is None:
    args.embedding_dim = train_dataset.embedding_dim
    print(f"[INFO] Embedding dimension not provided. Set to {args.embedding_dim} from training data.")

  # DataLoaders
  train_loader = DataLoader(train_dataset, batch_size=1, collate_fn=collate_fn, shuffle=True)
  val_loader = DataLoader(val_dataset, batch_size=1, collate_fn=collate_fn)
  test_loader_all = DataLoader(test_dataset_all, batch_size=1, collate_fn=collate_fn)
  test_loader_hcuv = DataLoader(test_dataset_hcuv, batch_size=1, collate_fn=collate_fn)
  test_loader_husc = DataLoader(test_dataset_husc, batch_size=1, collate_fn=collate_fn)

  # Info de centros y partición
  train_centers = sorted(train_dataset.data['Name_Image'].str.slice(stop=4).unique())
  val_centers = sorted(val_dataset.data['Name_Image'].str.slice(stop=4).unique())
  centers_info = {'train_centers': train_centers, 'val_centers': val_centers}
  partition_counts = {
    'train': len(train_dataset),
    'val': len(val_dataset),
    'test': len(test_dataset_all)  # El test 'principal' es ALL
  }
  print("Partition counts:", partition_counts)

  # Partición por centro
  def compute_partition_by_center(dataset):
    counts = {"HUSC": 0, "HCUV": 0}
    for name in dataset.data['Name_Image']:
      if name.startswith("HUSC"):
        counts["HUSC"] += 1
      elif name.startswith("HCUV"):
        counts["HCUV"] += 1
    return counts

  train_center_counts = compute_partition_by_center(train_dataset)
  val_center_counts = compute_partition_by_center(val_dataset)
  test_center_counts = compute_partition_by_center(test_dataset_all)

  partition_center_counts = {
    "TRAIN": train_center_counts,
    "VAL": val_center_counts,
    "TEST": test_center_counts
  }
  print("Partition counts by center:", partition_center_counts)

  # Crear modelo (elegir uno)

  model = shABMIL(n_classes=6, L=args.embedding_dim, p=args.dropout).to(device)
  ##model = TransMIL(n_classes=6, in_dim=args.embedding_dim).to(device)

  
  if args.model_base is not None and os.path.exists(args.model_base):
    model.load_state_dict(torch.load(args.model_base))
    print(f"Modelo base cargado desde: {args.model_base}")
  else:
    print("[WARN] Modelo base no encontrado o no especificado. Se inicia desde cero.")

  optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
  criterion = torch.nn.CrossEntropyLoss()

  # Se usará Weighted F1 como métrica principal
  best_weighted_f1 = -1
  patience_counter = 0
  history = []

  # Entrenamiento
  print(f"==> Comienza Entrenamiento ({args.experiment_name}) en {device}")
  for epoch in range(args.epochs):
    print(f"\n=== Época {epoch + 1}/{args.epochs} ===")
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    val_metrics = validate(model, val_loader, criterion, device, num_classes=6)

    # Guardar historia
    history.append({
      'epoch': epoch + 1,
      'train_loss': train_loss,
      'train_acc': train_acc,
      'val_loss': val_metrics['loss'],
      'val_acc': val_metrics['acc'],

      'val_weighted_f1': val_metrics['weighted_f1']
    })

    print(f"[Epoch {epoch + 1}] => "
          f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
          f"Val Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['acc']:.4f}, Weighted F1: {val_metrics['weighted_f1']:.4f}")

    # Guardar el mejor modelo
    if val_metrics['weighted_f1'] > best_weighted_f1:
      best_weighted_f1 = val_metrics['weighted_f1']
      patience_counter = 0
      model_save_path = os.path.join(args.output_dir, f"best_model_{args.experiment_name}.pth")
      torch.save(model.state_dict(), model_save_path)
      print(f"=> 🔖 Nuevo mejor modelo guardado en {model_save_path}")
    else:
      patience_counter += 1

    if patience_counter >= args.patience:
      print(f"🚨 Early stopping en época {epoch + 1}")
      break

  # Evaluación final con el mejor modelo
  best_model_path = os.path.join(args.output_dir, f"best_model_{args.experiment_name}.pth")
  print("\n==> Cargando mejor modelo y evaluando en los 3 sets de Test...")
  model.load_state_dict(torch.load(best_model_path))

  test_metrics_all = validate(model, test_loader_all, criterion, device, num_classes=6)
  test_metrics_hcuv = validate(model, test_loader_hcuv, criterion, device, num_classes=6)
  test_metrics_husc = validate(model, test_loader_husc, criterion, device, num_classes=6)

  center_gap = test_metrics_hcuv['weighted_f1'] - test_metrics_husc['weighted_f1']
  fairness_metrics = {'weighted_f1_gap': center_gap}

  print("\n==> Evaluando en Train y Val para comparar overfitting...")
  train_final = validate(model, train_loader, criterion, device, num_classes=6)
  val_final = validate(model, val_loader, criterion, device, num_classes=6)

  # Medida de overfitting en Weighted F1
  overfit_metrics = {
    'weighted_f1': val_final['weighted_f1'] - train_final['weighted_f1'],
    'acc': val_final['acc'] - train_final['acc'],
    'loss': val_final['loss'] - train_final['loss']
  }

  # Mostrar comparación
  print("\n=== Comparativa de métricas ===")
  print(
    f"Train => Loss: {train_final['loss']:.4f}, Acc: {train_final['acc']:.4f}, Weighted F1: {train_final['weighted_f1']:.4f}")
  print(
    f"Val   => Loss: {val_final['loss']:.4f},   Acc: {val_final['acc']:.4f},   Weighted F1: {val_final['weighted_f1']:.4f}")
  print("\n=== Overfitting (Val - Train) ===")
  print(
    f"ΔLoss: {overfit_metrics['loss']:+.4f}, ΔAcc: {overfit_metrics['acc']:+.4f}, ΔWeighted F1: {overfit_metrics['weighted_f1']:+.4f}")

  # Empaquetar resultados de Test
  all_tests_metrics = {
    'ALL': test_metrics_all,
    'HCUV': test_metrics_hcuv,
    'HUSC': test_metrics_husc
  }

  if args.generate_plots:
    from pipeline.reports import save_plots
    save_plots(args.output_dir, args.experiment_name, history, all_tests_metrics)

  # Reportes
  params = vars(args)
  save_txt_report(txt_report_path, params, history, train_final, val_final,
                  all_tests_metrics, overfit_metrics, centers_info, partition_counts, fairness_metrics)
  save_excel_report(xls_report_path, params, history, train_final, val_final,
                    all_tests_metrics, overfit_metrics, centers_info, partition_counts, partition_center_counts, fairness_metrics)

  print(f"\n✅ Entrenamiento completado. Reportes generados con el sufijo '{args.experiment_name}'.")
  time.sleep(2)
