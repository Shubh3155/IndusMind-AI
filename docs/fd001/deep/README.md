# FD001 sequence models on Apple M4

GRU is the leading development candidate. With a fixed training schedule and seeds 42, 43 and 44 its engine-weighted MAE averaged 16.33 cycles, compared with 17.18 for TCN and 17.59 for LSTM. These are validation results on simulated engines. The official test labels were excluded.

![Matched endpoint errors](comparison.png)

## What the models see

Each input contains 30 consecutive cycles and 12 standardized readings per cycle. The scalar label is the uncapped remaining life at the final cycle. The networks receive no explicit engine age or ID. They use a linear 32-to-16 layer, ReLU and a scalar output after their encoder.

- LSTM uses a 32-unit hidden state and a separate memory cell. Input, forget and output gates control what is written, kept and exposed.
- GRU uses update and reset gates to blend the current input with one 32-unit state. Its smaller parameter count makes it a useful baseline for short histories.
- TCN maps 12 channels to 32, then applies four residual convolution blocks with kernel 3 and dilations 1, 2, 4 and 8. Left padding keeps the model causal. Its 31-step receptive field covers this 30-cycle window. Dropout is 0.1.

Classical models use the 74 engineered inputs including cycle, initial drift and rolling features. The models share prediction endpoints, not identical inputs. Comparing them measures the full pipelines.

## Training and evaluation

![Training loss and stopping MAE](curves.png)

An engine split with seed 73 takes 64 of the 80 development engines for fitting and 16 for stopping. Fit a separate scaler on the 64. AdamW uses learning rate 0.003 and batches of 512. Divide RUL by 100 for Smooth L1 loss (beta 0.2) and convert predictions back to cycles, clipping negative estimates to zero. Select the lowest stopping MAE within 30 epochs, ending after five without improvement. The dots mark the selected epochs. The two panels use different units.

Refit from scratch on all 80 training engines (14,241 windows) with the selected schedules and a scaler fitted on these engines. Save seed 42 and reload its weights for the chart. Repeat the refit with two additional seeds as a sensitivity check. No tuning on the remaining 20 engines in this step. Earlier development used these same 20 engines for model comparisons and sensor screening.

For every model, match engine, cycle and RUL on the same 3,490 validation windows. Average per-engine MAEs equally. RMSE is the square root of equally weighted engine MSEs. Final 30 means remaining life of 0 through 29. The asymmetric penalty covers all matched readings. The worst seed-42 GRU overestimate was 79.13 cycles despite a final-30 MAE of 3.14. Further tail-error analysis is warranted.

[Seed 42 scores](scores.csv) · [Seed repeats](seeds.csv) · [Training times](training.csv) · [Device timings](device_ms.csv)

## Reproduce

In the project virtual environment with train_FD001.txt installed, run these from the repository root. Skip prepare and optimize if their Phase 3.2 outputs are already present. Optimization supplies the classical predictions.

```sh
python -m pip install -r requirements-deep.txt
python -m indusmind.prepare
python -m indusmind.optimize
python -m indusmind.networks
python -m indusmind.deep
python -m indusmind.deep_repeats
python -m indusmind.deep_report
python -m unittest discover -s tests
```

Training prefers MPS when available. Set FD_DEVICE=cpu to force CPU. On an MPS Mac, run `python -m indusmind.device_bench` after training. This measures warm optimizer steps on a resident batch of 512 examples, reporting the median per-step time over five blocks of ten, excluding data loading. Four CPU threads use native kernels because the optimized CPU backend failed on single-window LSTM inference here. Local speedups depend on configuration.

Outputs are under artifacts/fd001/deep. For trusted checkpoints call `indusmind.infer_deep.predict_last(path, history)` with a dataframe containing engine, cycle and the sensor columns. It uses the last 30 readings for one engine and the saved training statistics. No API deployment is included.
