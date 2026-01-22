import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, LSTM, Dense, Bidirectional, Add, Multiply, Permute,
    Activation, Lambda, Concatenate
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K
from Classificaltion_Evaluation import evaluate_error


def spatial_attention(inputs):
    """
    Spatial Attention mechanism.
    Computes attention weights across time steps (spatial dimension).
    """
    # inputs: (batch, timesteps, features)
    attention = Dense(1, activation='tanh')(inputs)  # shape (batch, timesteps, 1)
    attention = Activation('softmax', name='attention_weights')(attention)
    attention = Multiply()([inputs, attention])  # apply weights
    attended_output = Lambda(lambda x: K.sum(x, axis=1))(attention)  # sum over timesteps
    return attended_output


def Model_SA_ARes_Bi_LSTM(train_data, train_target, test_data, test_target, sol=None, SPE=None, BS=None):
    if BS is None:
        BS = 32
    if SPE is None:
        SPE = 10
    if sol is None:
        sol = [5, 0.01, 5]

    time_steps = train_target.shape[1]
    features = 1
    classes = train_target.shape[-1]

    # Prepare data
    Train_X = np.zeros((train_data.shape[0], time_steps, features))
    for i in range(train_data.shape[0]):
        temp = np.resize(train_data[i], (time_steps, features))
        Train_X[i] = np.reshape(temp, (time_steps, features))

    Test_X = np.zeros((test_data.shape[0], time_steps, features))
    for i in range(test_data.shape[0]):
        temp = np.resize(test_data[i], (time_steps, features))
        Test_X[i] = np.reshape(temp, (time_steps, features))

    inputs = Input(shape=(time_steps, features))

    # --- BiLSTM layer 1 ---
    x1 = Bidirectional(LSTM(64, return_sequences=True))(inputs)

    # --- BiLSTM layer 2 with residual connection ---
    x2 = Bidirectional(LSTM(64, return_sequences=True))(x1)
    x_res = Add()([x1, x2])  # Residual connection

    # --- Spatial Attention ---
    att_output = spatial_attention(x_res)

    # --- Adaptive Fusion (concatenate with global context) ---
    global_avg = Lambda(lambda x: K.mean(x, axis=1))(x_res)
    fused = Concatenate()([att_output, global_avg])

    # --- Classification head ---
    dense1 = Dense(int(sol[0]), activation='relu')(fused)
    outputs = Dense(classes, activation='softmax')(dense1)
    model = Model(inputs=inputs, outputs=outputs, name="SA_ARes_BiLSTM")
    model.compile(optimizer=Adam(learning_rate=sol[1]), loss='categorical_crossentropy', metrics=['accuracy'])  # 0.001
    model.summary()
    model.fit(Train_X, train_target, epochs=int(sol[2]), batch_size=BS, steps_per_epoch=SPE, verbose=2, validation_data=(Test_X, test_target))
    pred = model.predict(Test_X)
    Eval = evaluate_error(test_target, pred)
    return Eval, pred
