import numpy as np
from Classificaltion_Evaluation import Tour_formulas, evaluate_error
from Global_vars import Global_vars
from Model_SA_ARes_Bi_LSTM import Model_SA_ARes_Bi_LSTM


def objfun_cls(Soln):
    Feat = Global_vars.Feat
    Tar = Global_vars.Target
    Fitn = np.zeros(Soln.shape[0])
    dimension = len(Soln.shape)
    if dimension == 2:
        learnper = round(Feat.shape[0] * 0.75)
        for i in range(Soln.shape[0]):
            sol = np.round(Soln[i, :]).astype(np.int16)
            Train_Data = Feat[:learnper, :]
            Train_Target = Tar[:learnper, :]
            Test_Data = Feat[learnper:, :]
            Test_Target = Tar[learnper:, :]
            Eval, pred = Model_SA_ARes_Bi_LSTM(Train_Data, Train_Target, Test_Data, Test_Target, sol=sol)
            Eval = evaluate_error(Test_Target, pred)
            Datas = np.concatenate((Train_Data, Test_Data), axis=0)
            Tour_Eval = Tour_formulas(Datas)
            Fitn[i] = Tour_Eval[4] + Tour_Eval[1]  # Total Tour Duration + Total Tour Cost
        return Fitn
    else:
        learnper = round(Feat.shape[0] * 0.75)
        sol = np.round(Soln).astype(np.int16)
        Train_Data = Feat[:learnper, :]
        Train_Target = Tar[:learnper, :]
        Test_Data = Feat[learnper:, :]
        Test_Target = Tar[learnper:, :]
        Eval, pred = Model_SA_ARes_Bi_LSTM(Train_Data, Train_Target, Test_Data, Test_Target, sol=sol)
        Eval = evaluate_error(Test_Target, pred)
        Datas = np.concatenate((Train_Data, Test_Data), axis=0)
        Tour_Eval = Tour_formulas(Datas)
        Fitn = Tour_Eval[4] + Tour_Eval[1]  # Total Tour Duration + Total Tour Cost
        return Fitn

