from keras.src.models import Sequential
from keras.src.layers import LSTM, Dense, Bidirectional
import numpy as np
from keras.src.optimizers import Adam
from Classificaltion_Evaluation import evaluate_error


def Model_BILSTM(train_data, train_target, test_data, test_target, SPE=None, BS=None):
    if BS is None:
        BS = 32
    if SPE is None:
        SPE = 10
    input_shape = (train_target.shape[1], 1)  # Time steps, Features
    classes = train_target.shape[-1]

    Train_X = np.zeros((train_data.shape[0], input_shape[0], input_shape[1]))
    for i in range(train_data.shape[0]):
        temp = np.resize(train_data[i], (input_shape[0], input_shape[1]))
        Train_X[i] = np.reshape(temp, (input_shape[0], input_shape[1]))

    Test_X = np.zeros((test_data.shape[0], input_shape[0], input_shape[1]))
    for i in range(test_data.shape[0]):
        temp = np.resize(test_data[i], (input_shape[0], input_shape[1]))
        Test_X[i] = np.reshape(temp, (input_shape[0], input_shape[1]))

    model = Sequential()
    model.add(Bidirectional(LSTM(64, return_sequences=False), input_shape=input_shape))  # Output is (None, 128)
    model.add(Dense(128, activation='relu'))
    model.add(Dense(classes, activation='softmax'))  # Output shape = (None, num_classes)

    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])
    model.summary()
    model.fit(Train_X, train_target, epochs=10, batch_size=BS, steps_per_epoch=SPE, verbose=2, validation_data=(Test_X, test_target))
    pred = model.predict(Test_X)
    Eval = evaluate_error(test_target, pred)
    return Eval, pred
