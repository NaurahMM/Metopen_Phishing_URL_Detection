import time
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import compute_metrics, get_splits, measure_fn, save_result


class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int = 96):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


def predict_probs(model, loader, device, use_amp: bool) -> list[float]:
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs.extend(torch.softmax(logits.float(), dim=-1)[:, 1].cpu().tolist())
    return probs


def main(
    model_name: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 64,
    max_len: int = 96,
    lr: float = 3e-5,
    log_every: int = 500,
) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"Perangkat aktif: {device} | AMP (fp16): {use_amp} | batch_size: {batch_size} | max_len: {max_len}")

    X_train, y_train, _, _, X_test, y_test = get_splits(seed=42)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2).to(device)

    train_dataset = TextDataset(X_train, y_train, tokenizer, max_len=max_len)
    test_dataset = TextDataset(X_test, y_test, tokenizer, max_len=max_len)

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": 2,
        "pin_memory": use_amp,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    total_steps = len(train_loader)
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        epoch_start = time.perf_counter()
        step_start = epoch_start

        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                ).loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())

            if step % log_every == 0 or step == total_steps:
                elapsed_block = time.perf_counter() - step_start
                avg_loss = running_loss / step
                steps_left = total_steps - step
                sec_per_step = (time.perf_counter() - epoch_start) / max(step, 1)
                eta_min = (steps_left * sec_per_step) / 60.0
                print(
                    f"[Epoch {epoch}/{epochs}] Step {step}/{total_steps} | "
                    f"avg_loss: {avg_loss:.4f} | blok {elapsed_block:.1f}s | ETA epoch: {eta_min:.1f}m",
                    flush=True,
                )
                step_start = time.perf_counter()

        epoch_dur = (time.perf_counter() - epoch_start) / 60.0
        print(f"--- Selesai Epoch {epoch}/{epochs} dalam {epoch_dur:.2f} menit ---", flush=True)

    print("Mengevaluasi pada data test...", flush=True)
    test_probs, elapsed_ms = measure_fn(predict_probs, model, test_loader, device, use_amp)
    save_result(
        "transformer.json",
        compute_metrics(f"Transformer ({model_name})", y_test, test_probs, elapsed_ms),
    )
    print("Selesai menyimpan hasil Transformer.", flush=True)


if __name__ == "__main__":
    main()