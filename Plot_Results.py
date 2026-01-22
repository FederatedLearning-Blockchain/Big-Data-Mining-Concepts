import numpy as np
import warnings
from matplotlib import pylab
from prettytable import PrettyTable
import matplotlib.pyplot as plt
import pylab
from matplotlib.lines import Line2D

warnings.filterwarnings("ignore")


def stats(val):
    v = np.zeros(5)
    v[0] = max(val)
    v[1] = min(val)
    v[2] = np.mean(val)
    v[3] = np.median(val)
    v[4] = np.std(val)
    return v


def Plot_Conv():
    Fitness = np.load('Fitness.npy', allow_pickle=True)
    Algorithm = ['Terms', 'FOA-SA-ARBiL', 'SFOA-SA-ARBiL', 'DOA-SA-ARBiL', 'SOA-SA-ARBiL', 'EGSOA-SA-ARBiL']
    Terms = ['Worst', 'Best', 'Mean', 'Median', 'Std']
    Conv_Graph = np.zeros((Fitness.shape[-2], 5))
    for j in range(len(Algorithm) - 1):
        Conv_Graph[j, :] = stats(Fitness[j, :])
    Table = PrettyTable()
    Table.add_column(Algorithm[0], Terms)
    for j in range(len(Algorithm) - 1):
        Table.add_column(Algorithm[j + 1], Conv_Graph[j, :])
    print('-------------------------------------------------- Statistical Report',
          ' --------------------------------------------------')

    print(Table)
    length = np.arange(Fitness.shape[-1])
    Conv_Graph = Fitness
    plt.plot(length, Conv_Graph[0, :], color='#e50000', linewidth=3, markersize=12, label=Algorithm[1])
    plt.plot(length, Conv_Graph[1, :], color='#0504aa', linewidth=3, markersize=12, label=Algorithm[2])
    plt.plot(length, Conv_Graph[2, :], color='#76cd26', linewidth=3, markersize=12, label=Algorithm[3])
    plt.plot(length, Conv_Graph[3, :], color='#b0054b', linewidth=3, markersize=12, label=Algorithm[4])
    plt.plot(length, Conv_Graph[4, :], color='k', linewidth=3, markersize=12, label=Algorithm[5])
    plt.xlabel('Iteration')
    plt.ylabel('Cost Function')
    plt.legend(loc=1)
    plt.savefig("./Results/Convergence.png")
    fig = pylab.gcf()
    fig.canvas.manager.set_window_title('Convergence Curve ')
    # plt.show()
    plt.show(block=False)
    plt.pause(2)
    plt.close()


def Plot_SPE():
    eval = np.load('Eval_all_SPE.npy', allow_pickle=True)  # Eval_all_LF Eval_all_Loss
    Terms = ['Total Tour Cost', 'Cost per Kilometer', 'Cost per Person', 'Total Tour Duration', 'Idle Time',
             'Total Distance Traveled', 'Detour Ratio', 'Vehicle Utilization Rate',
             'Customer Satisfaction Score (CSAT)',
             'Tour Completion Rate', 'Complaint Rate', 'Carbon Emissions per Tour']
    Terms_units = ['Total Tour Cost (INR)', 'Cost per Kilometer (INR/km)', 'Cost per Person (INR/person)',
                   'Total Tour Duration (hours)',
                   'Idle Time (hours / %)', 'Total Distance Traveled (km)', 'Detour Ratio',
                   'Vehicle Utilization Rate (%)',
                   'Customer Satisfaction Score (CSAT) (%)',
                   'Tour Completion Rate (%)', 'Complaint Rate (%)', 'Carbon Emissions per Tour (kg CO₂)']
    Graph_Terms = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]

    Algorithms = ['FOA-SA-ARBiL', 'SFOA-SA-ARBiL', 'DOA-SA-ARBiL', 'SOA-SA-ARBiL', 'EGSOA-SA-ARBiL']
    Classifiers = ['DBSCAN', 'RNN', 'Bi-LSTM', 'SA-ARBiL', 'EGSOA-SA-ARBiL']
    SPE = ['20 Steps per Epoch', '40 Steps per Epoch', '60 Steps per Epoch', '80 Steps per Epoch',
           '100 Steps per Epoch']
    custom_colors = ['#f57c00', '#5c6bc0', '#ce93d8']

    for j in range(len(Graph_Terms)):
        Graphs = eval[Graph_Terms[j], :, :5]
        Graph = np.transpose(Graphs)
        Alg_Graph = Graph[:3, :5]
        bar_width = 0.25
        y_pos = np.arange(len(Algorithms))
        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.barh(y_pos - bar_width, Alg_Graph[0], height=bar_width, label=SPE[0], color='#f57c00')
        bars2 = ax.barh(y_pos, Alg_Graph[1], height=bar_width, label=SPE[1], color='#5c6bc0')
        bars3 = ax.barh(y_pos + bar_width, Alg_Graph[2], height=bar_width, label=SPE[2], color='#ce93d8')
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                width = bar.get_width()
                ax.text(width * 0.98, bar.get_y() + bar.get_height() / 2, f'{width:.3f}',
                        va='center', ha='right', fontsize=10, color='white', fontweight='bold')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(Algorithms, fontsize=12, fontweight='bold')
        ax.invert_yaxis()
        ax.set_xlabel(Terms_units[Graph_Terms[j]], fontsize=12, fontweight='bold')
        circle_markers = [Line2D([0], [0], marker='o', color='w', markerfacecolor=custom_colors[i], markersize=10)
                          for i in range(len(SPE[:3]))]
        legend = ax.legend(circle_markers, SPE[:3], title="", fontsize=12, loc='upper center',
                           bbox_to_anchor=(0.5, 1.1), frameon=False, ncol=3)
        ax.grid(False)
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        plt.tight_layout()
        path = "./Results/SPE %s Alg.png" % (Terms[Graph_Terms[j]])
        fig = pylab.gcf()
        fig.canvas.manager.set_window_title('Steps Per Epoch vs ' + Terms[Graph_Terms[j]] + ' of Algorithms')
        plt.savefig(path)
        # plt.show()
        plt.show(block=False)
        plt.pause(2)
        plt.close()

        # Method Comparison
        Mtd_Graph = Graph[:3, 5:]
        bar_width = 0.25
        y_pos = np.arange(len(Classifiers))
        fig, ax = plt.subplots(figsize=(10, 6))
        bars1 = ax.barh(y_pos - bar_width, Mtd_Graph[0], height=bar_width, label=SPE[0], color='#f57c00')
        bars2 = ax.barh(y_pos, Mtd_Graph[1], height=bar_width, label=SPE[1], color='#5c6bc0')
        bars3 = ax.barh(y_pos + bar_width, Mtd_Graph[2], height=bar_width, label=SPE[2], color='#ce93d8')
        for bars in [bars1, bars2, bars3]:
            for bar in bars:
                width = bar.get_width()
                ax.text(width * 0.98, bar.get_y() + bar.get_height() / 2, f'{width:.3f}',
                        va='center', ha='right', fontsize=10, color='white', fontweight='bold')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(Classifiers, fontsize=12, fontweight='bold')
        ax.invert_yaxis()
        ax.set_xlabel(Terms_units[Graph_Terms[j]], fontsize=12, fontweight='bold')
        circle_markers = [Line2D([0], [0], marker='o', color='w', markerfacecolor=custom_colors[i], markersize=10)
                          for i in range(len(SPE[:3]))]
        legend = ax.legend(circle_markers, SPE[:3], title="", fontsize=12, loc='upper center',
                           bbox_to_anchor=(0.5, 1.1), frameon=False, ncol=3)
        ax.grid(False)
        ax.spines['right'].set_visible(False)
        ax.spines['top'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        plt.tight_layout()
        path = "./Results/SPE %s Mtd.png" % (Terms[Graph_Terms[j]])
        fig = pylab.gcf()
        fig.canvas.manager.set_window_title('Step Per Epoch vs ' + Terms[Graph_Terms[j]] + ' of Classifier')
        plt.savefig(path)
        # plt.show()
        plt.show(block=False)
        plt.pause(2)
        plt.close()


def Plot_Hidden_Neurons():
    eval = np.load('Eval_All_HN_error.npy', allow_pickle=True)
    Terms = ['MPE', 'SMAPE', 'RMSE', 'MASE', 'MAE', 'MSE', 'NMSE', 'ONENORM', 'TWONORM', 'INFINITYNORM', 'MAPE',
             'Accuracy']
    Table_Term = [0, 1, 2, 3, 4, 5, 6, 10, 11]
    HN = ['20', '40', '60', '80', '100']
    Algorithm = ['TERMS', 'FOA-SA-ARBiL', 'SFOA-SA-ARBiL', 'DOA-SA-ARBiL', 'SOA-SA-ARBiL', 'EGSOA-SA-ARBiL']
    Classifier = ['TERMS', 'DBSCAN', 'RNN', 'Bi-LSTM', 'SA-ARBiL', 'EGSOA-SA-ARBiL']
    for k in range(eval.shape[0]):
        value = eval[k, :, :]
        Table = PrettyTable()
        Table.add_column(Algorithm[0], (np.asarray(Terms))[np.asarray(Table_Term)])
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], value[j, Table_Term])
        print('-------------------------------------------------- ', str(HN[k]), ' Hidden Neurons ',
              'Algorithm Comparison --------------------------------------------------')
        print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], (np.asarray(Terms))[np.asarray(Table_Term)])
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value[len(Algorithm) + j - 1, Table_Term])
        print('-------------------------------------------------- ', str(HN[k]), ' Hidden Neurons ',
              'Classifier Comparison --------------------------------------------------')
        print(Table)


if __name__ == '__main__':
    Plot_Conv()
    Plot_SPE()
    Plot_Hidden_Neurons()

