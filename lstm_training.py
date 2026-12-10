# CPU training and validation-based checkpoint selection.
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from modeling import SensorLSTM


def fit_lstm(train_inputs, train_labels, validation_inputs, validation_labels,
             *, hidden_size, epochs, batch_size, learning_rate, patience,
             min_delta, seed, threads, weight, scheduler_config=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    model = SensorLSTM(train_inputs.shape[2], hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **scheduler_config)
                 if scheduler_config else None)
    training_loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32))

    # Checkpoint selection uses unweighted validation log loss for both weighting policies.
    validation_loss = nn.BCEWithLogitsLoss(reduction="sum")
    training_set = TensorDataset(torch.from_numpy(train_inputs), torch.from_numpy(train_labels.astype(np.float32)))
    #validation_set = TensorDataset(torch.from_numpy(validation_inputs), torch.from_numpy(validation_labels.astype(np.float32)))

    loader = DataLoader(training_set,
                        batch_size=batch_size,
                        shuffle=True,
                        num_workers=0,
                        generator=torch.Generator().manual_seed(seed))

    best_loss, stopping_loss, best_epoch, waiting = float("inf"), float("inf"), 0, 0
    best_state, history = None, []
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        total = 0.0

        for inputs, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model(inputs), labels)

            if not torch.isfinite(loss):
                raise ValueError("Nonfinite LSTM training loss")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(labels)
        model.eval()
        validation_total = 0.0

        with torch.inference_mode():
            for offset in range(0, len(validation_labels), batch_size):
                inputs = torch.from_numpy(validation_inputs[offset:offset + batch_size])
                labels = torch.from_numpy(validation_labels[offset:offset + batch_size].astype(np.float32))
                validation_total += validation_loss(model(inputs), labels).item()

        score = validation_total / len(validation_labels)

        if not np.isfinite(score):
            raise ValueError("Nonfinite LSTM validation loss")
        history.append({"epoch": epoch, "train_loss": total / len(training_set),
                        "validation_loss": score, "epoch_seconds": time.perf_counter() - epoch_start})
        if scheduler:
            history[-1]["learning_rate_used"] = optimizer.param_groups[0]["lr"]

        if score < best_loss:
            best_loss, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if score < stopping_loss - min_delta:
            stopping_loss, waiting = score, 0
        else:
            waiting += 1
        print(f"Epoch {epoch}: train loss={history[-1]['train_loss']:.6f}, validation loss={score:.6f}", flush=True)

        if scheduler:
            scheduler.step(score)
            history[-1]["learning_rate_next"] = optimizer.param_groups[0]["lr"]
        if waiting >= patience:
            break
    if best_state is None:
        raise ValueError("No LSTM checkpoint was produced")


    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch, time.perf_counter() - start_time
