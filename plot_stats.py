import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


# set up matplotlib
is_ipython = 'inline' in matplotlib.get_backend()
if is_ipython:
    from IPython import display

training_stats = []
n_plots = 3
figure, _ = plt.subplots(nrows=n_plots, figsize=(9,6))
# Set plot details here

def plot_stats(training_stats, show_result=False, best_move_picked=None, live_stats=None):
    #global first
    # plt.figure(1, clear=True)
    for i in range(n_plots):
        figure.axes[i].clear()

    training_stats = pd.DataFrame.from_records(index="batch_id", data=training_stats[-50:])

    training_stats["score"] = (training_stats["score"] - training_stats["score"].mean()) / training_stats["score"].std()

    def plot_table(x: pd.DataFrame, 
                   subplot_id: int,
                   rolling_period: int = 10,
                   rolling_min_records: int = 2):
        x = x.replace(0, np.nan)
        x = x.rolling(rolling_period, min_periods=rolling_min_records).mean()
        x.plot(ax=figure.axes[subplot_id],
               legend="lower left")

    #for i, col in enumerate(training_stats.columns):
    #    training_stats[col] = (training_stats[col] - training_stats[col].mean()) / training_stats[col].std()
    plot_table(training_stats.drop(columns=["state_prediction_loss", "temperature", "score"]), subplot_id=0)
    plot_table(training_stats[["state_prediction_loss"]], subplot_id=1)
    plot_table(training_stats[["temperature", "score"]], subplot_id=2)

    x = pd.DataFrame(list([i[0][0].item() for i in best_move_picked]), columns=["best_move_picked"])
    # x["best_move_picked"].rolling(10, min_periods=2).mean().plot(ax=figure.axes[0], color="black", linestyle="--", label="best_move_picked")

    if len(live_stats) != 0:
        # figure 3: live stats
        live_stats = pd.DataFrame.from_records(index="decision_id", data=live_stats)
        for i in live_stats.columns:
            live_stats[i] = live_stats[i].apply(lambda x: x.item())
            live_stats[i] = (live_stats[i] - live_stats[i].mean()) / live_stats[i].std()
        plot_table(live_stats, subplot_id=2)

    plt.pause(0.001)  # pause a bit so that plots are updated
    if is_ipython:
        if not show_result:
            display.display(plt.gcf())
            display.clear_output(wait=True)
        else:
            display.display(plt.gcf())