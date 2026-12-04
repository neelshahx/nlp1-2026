"""Checks for dario/lora_results.py (slide 3 tables and loss figure) on hand-made Adapter runs."""

import json

import pandas as pd

from dario import lora_results
from dario import robustness as rb
from dario.test_robustness import table, write_adapter, write_adapter_predictions

QWEN = "qwen-0.5b-instruct"
R16_10K = f"{QWEN}-lora-r16-a32-all-n10000-lr0.0002-e1.0"


def replicates(system: str, rights: list[int], n: int = 10) -> pd.DataFrame:
    """One replicate per entry of ``rights`` (number right out of ``n``) on the Samples."""
    return pd.concat([table(system, rb.SAMPLES, n, k).assign(replicate=r) for r, k in enumerate(rights)])


def test_accuracy_grid_mean_std_and_placeholders(tmp_path):
    for seed in (0, 1):
        write_adapter(tmp_path, r=16, n_train=10000, seed=seed)
    preds = replicates(R16_10K, [7, 8])
    md = lora_results.accuracy_grid(preds, lora_results.read_adapters(tmp_path), ranks=(4, 16), pairs=(1000, 10000))
    lines = md.splitlines()
    assert lines[0] == "| Rank r | 1k pairs | 10k pairs |"
    assert lines[2] == "| 4 | [ ] | [ ] |"
    assert lines[3] == "| 16 | [ ] | .750 ± .071 |"


def test_cost_table_reads_resources_and_derives_sbu(tmp_path):
    for seed, seconds, mem in ((0, 1800, 10.0), (1, 3600, 12.0)):
        write_adapter(tmp_path, r=16, n_train=10000, seed=seed, trainable_params=8_800_000,
                      total_params=494_000_000, train_seconds=seconds, peak_gpu_mem_gb=mem)
    write_adapter(tmp_path, r=4, n_train=1000)  # no resources recorded, no predictions
    adapters = lora_results.read_adapters(tmp_path)
    preds = pd.concat([replicates(R16_10K, [7, 8]), replicates("qwen-prompt", [8])])
    md = lora_results.cost_table(adapters, preds, ["qwen-prompt"])
    lines = md.splitlines()
    assert lines[0] == "| System | Trained params | Peak GPU memory | Train time | training SBU | Accuracy |"
    assert lines[2] == "| qwen-prompt | 0 | [ ] | 0 | 0 | .800 |"
    assert lines[3] == f"| {R16_10K} | 8.80M (1.78%) | 11.0 GB | 45.0 min | 96.0 | .750 ± .071 |"
    assert lines[4] == f"| {QWEN}-lora-r4-a8-all-n1000-lr0.0002-e1.0 | [ ] | [ ] | [ ] | [ ] | [ ] |"


def test_loss_figure_shows_train_and_heldout_over_steps(tmp_path):
    run = write_adapter(tmp_path)
    history = [{"loss": 2.0, "step": 10}, {"loss": 1.0, "step": 20}, {"eval_loss": 1.5, "step": 20},
               {"train_loss": 1.4, "step": 20}, {"eval_loss": 1.2, "step": 20}]
    (tmp_path / run / "log_history.json").write_text(json.dumps(history))
    fig = lora_results.plot_losses(tmp_path, [run])
    lines = {line.get_label(): line for line in fig.axes[0].get_lines()}
    assert list(lines["train"].get_xdata()) == [10, 20] and list(lines["train"].get_ydata()) == [2.0, 1.0]
    assert list(lines["held-out"].get_xdata()) == [20] and list(lines["held-out"].get_ydata()) == [1.2]


def test_cli_prints_tables_and_saves_figure(tmp_path, capsys):
    lora, preds = tmp_path / "lora", tmp_path / "pred"
    run = write_adapter(lora, r=16, n_train=10000, trainable_params=1e6, total_params=1e8, train_seconds=360,
                        peak_gpu_mem_gb=5.0)
    (lora / run / "log_history.json").write_text(json.dumps([{"loss": 1.0, "step": 1}, {"eval_loss": 0.9, "step": 1}]))
    records = [{"premise": "P1", "hypothesis": "H1", "label": 0, "pred": 0, "label_probs": [0.8, 0.1, 0.1]},
               {"premise": "P2", "hypothesis": "H2", "label": 1, "pred": 0, "label_probs": [0.5, 0.4, 0.1]}]
    write_adapter_predictions(preds, run, {0: records})
    lora_results.main(["--predictions", str(preds), "--lora", str(lora),
             "--figure", str(tmp_path / "loss.png")])
    out = capsys.readouterr().out
    assert "| 16 | [ ] | .500 | [ ] |" in out
    assert f"| {R16_10K} | 1.00M (1.00%) | 5.0 GB | 6.0 min | 12.8 | .500 |" in out
    assert (tmp_path / "loss.png").exists()


def test_runs_differing_only_in_learning_rate_stay_separate_systems(tmp_path):
    lora, pred = tmp_path / "lora", tmp_path / "pred"
    frames = []
    for lr, pred_label in ((2e-4, 0), (1e-3, 1)):
        run = write_adapter(lora, lr=lr)
        records = [{"premise": "P", "hypothesis": "H", "label": 0, "pred": pred_label, "label_probs": None}]
        frames.append(rb.read_adapter_run(write_adapter_predictions(pred, run, {0: records}), lora))
    preds = pd.concat(frames, ignore_index=True)
    adapters = lora_results.read_adapters(lora)
    assert adapters["system"].nunique() == 2 and set(preds["system"]) == set(adapters["system"])
    assert (preds.groupby("system")["replicate"].nunique() == 1).all()
    by_lr = adapters.set_index("lr")["system"]
    assert lora_results.accuracy(preds, by_lr[2e-4]) == "1.000" and lora_results.accuracy(preds, by_lr[1e-3]) == ".000"
