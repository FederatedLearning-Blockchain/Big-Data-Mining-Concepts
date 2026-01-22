import numpy as np
from numpy import matlib
from BLOCK_CHAIN import *
from DOA import DOA
from FOA import FOA
from Global_vars import Global_vars
from Model_BILSTM import Model_BILSTM
from Model_DBSCAN import Model_DBSCAN
from Model_RNN import Model_RNN
from Model_SA_ARes_Bi_LSTM import Model_SA_ARes_Bi_LSTM
from PROPOSED import PROPOSED
from Plot_Results import *
from SFOA import SFOA
from SOA import SOA
from objfun import objfun_cls
import pandas as pd
import pickle


def BLOCKCHAIN(no_of_blocks, data, Target):
    blockchain = Blockchain()
    blockType = []
    for i in range(no_of_blocks):
        block_data = {
            "Data": data,
            "Target": Target,
        }
        new_block = Block(i + 1, block_data, blockchain.chain[-1].hash)
        blockchain.add_block(new_block)
        blockType.append(1 if i % 5 == 0 else 0)
    return blockchain, blockType


def convert_to_numeric(df, columns):
    for col in columns:
        unique_values = df[col].unique()
        value_map = {val: idx for idx, val in enumerate(unique_values)}
        df[col] = df[col].map(value_map)
    return df


# Read the Dataset
an = 0
if an == 1:
    Datasets = './Datasets/tourism_resource_dataset.csv'
    df = pd.read_csv(Datasets)
    columns_to_convert = ['timestamp', 'location_id', 'season', 'resource_allocation']
    tar = df['resource_prediction']
    df = df.drop('resource_prediction', axis=1)
    Datas = convert_to_numeric(df, columns_to_convert)
    Datas = np.asarray(Datas).astype('float')
    Target = np.asarray(tar).reshape(-1, 1)
    np.save('Datas.npy', Datas)
    np.save('Targets.npy', Target)

# Block Chain
an = 0
if an == 1:
    Feat = np.load('Datas.npy', allow_pickle=True)  # Load the
    Target = np.load('Targets.npy', allow_pickle=True)  # Load the Target
    NoOfBlocks = 1
    blockChain, blockType = BLOCKCHAIN(NoOfBlocks, Feat, Target)
    with open("Blockchain.pkl", "wb") as f:
        pickle.dump(blockChain, f)

# Optimization for Prediction
an = 0
if an == 1:
    with open("blockchain.pkl", "rb") as f:
        BlockChain = pickle.load(f)
    NoOfBlocks = 1
    Feat = BlockChain.chain[NoOfBlocks].data['Data']
    Target = BlockChain.chain[NoOfBlocks].data['Target']
    Global_vars.Feat = Feat
    Global_vars.Target = Target
    Npop = 10
    Chlen = 3  # hidden neuron count, Learning rate, Epoch in SA-ARes-Bi-LSTM
    xmin = matlib.repmat(np.asarray([5, 0.01, 5]), Npop, 1)
    xmax = matlib.repmat(np.asarray([255, 0.99, 50]), Npop, 1)
    fname = objfun_cls
    initsol = np.zeros((Npop, Chlen))
    for p1 in range(initsol.shape[0]):
        for p2 in range(initsol.shape[1]):
            initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
    Max_iter = 50

    print("FOA...")
    [bestfit1, fitness1, bestsol1, time1] = FOA(initsol, fname, xmin, xmax, Max_iter)  # FOA

    print("SFOA...")
    [bestfit2, fitness2, bestsol2, time2] = SFOA(initsol, fname, xmin, xmax, Max_iter)  # SFOA

    print("DOA...")
    [bestfit3, fitness3, bestsol3, time3] = DOA(initsol, fname, xmin, xmax, Max_iter)  # DOA

    print("SOA...")
    [bestfit4, fitness4, bestsol4, time4] = SOA(initsol, fname, xmin, xmax, Max_iter)  # SOA

    print("PROPOSED...")
    [bestfit5, fitness5, bestsol5, time5] = PROPOSED(initsol, fname, xmin, xmax, Max_iter)  # PROPOSED

    BestSol_CLS = [bestsol1.squeeze(), bestsol2.squeeze(), bestsol3.squeeze(), bestsol4.squeeze(), bestsol5.squeeze()]
    fitness = [fitness1.squeeze(), fitness2.squeeze(), fitness3.squeeze(), fitness4.squeeze(), fitness5.squeeze()]

    np.save('Fitness.npy', np.asarray(fitness))
    np.save('BestSol_cls.npy', np.asarray(BestSol_CLS))  # Save the Bestsol

# Classification
an = 0
if an == 1:
    with open("blockchain.pkl", "rb") as f:
        BlockChain = pickle.load(f)
    NoOfBlocks = 1
    Feat = BlockChain.chain[NoOfBlocks].data['Data']
    Target = BlockChain.chain[NoOfBlocks].data['Target']
    BestSol = np.load('BestSol_cls.npy', allow_pickle=True)  # Load the BestSol
    EVAL = []
    Step_per_Epoch = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85]
    for SPE in range(len(Step_per_Epoch)):
        learnperc = round(Feat.shape[0] * 0.75)
        Train_Data = Feat[:learnperc, :]
        Train_Target = Target[:learnperc, :]
        Test_Data = Feat[learnperc:, :]
        Test_Target = Target[learnperc:, :]
        Eval = np.zeros((10, 12))
        Eval_Tour = np.zeros((10, 12))
        for j in range(BestSol.shape[0]):
            sol = BestSol[j, :]
            Eval[j, :], pred = Model_SA_ARes_Bi_LSTM(Train_Data, Train_Target, Test_Data, Test_Target, sol=sol,
                                                     SPE=Step_per_Epoch[SPE])
        Eval[5, :], pred1 = Model_DBSCAN(Train_Data, Train_Target, Test_Data, Test_Target, SPE=Step_per_Epoch[SPE])
        Eval[6, :], pred2 = Model_BILSTM(Train_Data, Train_Target, Test_Data, Test_Target, SPE=Step_per_Epoch[SPE])
        Eval[7, :], pred3 = Model_RNN(Train_Data, Train_Target, Test_Data, Test_Target, SPE=Step_per_Epoch[SPE])
        Eval[8, :], pred4 = Model_SA_ARes_Bi_LSTM(Train_Data, Train_Target, Test_Data, Test_Target,
                                                  SPE=Step_per_Epoch[SPE])
        Eval[9, :] = Eval[4, :]
        EVAL.append(Eval)
    np.save('Eval_ALL_SPE.npy', np.asarray(EVAL))  # Save the Eval_all

Plot_Conv()
Plot_SPE()
Plot_Hidden_Neurons()
