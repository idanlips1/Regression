###### Your ID ######
# ID1: 322657271
# ID2: 209961929
#####################

# imports 
import numpy as np
import pandas as pd

def preprocess(X,y):
    """
    Perform Standardization on the features and true labels.

    Input:
    - X: Input data (m instances over n features).
    - y: True labels (m instances).

    Returns:
    - X: The Standardized input data.
    - y: The Standardized true labels.
    """
    x_mean = np.mean(X, axis=0)
    x_std = np.std(X, axis=0)
    y_mean = np.mean(y)
    y_std = np.std(y)

    X = (X - x_mean) / x_std
    y = (y - y_mean) / y_std

    return X, y

def apply_bias_trick(X):
    """
    Applies the bias trick to the input data.

    Input:
    - X: Input data (n instances over p features).

    Returns:
    - X: Input data with an additional column of ones in the
        zeroth position (n instances over p+1).
    """
    X = np.atleast_2d(X)
    if X.shape[0] == 1:
        X = X.T
    ones = np.ones((X.shape[0], 1))
    X = np.hstack((ones,X))


    return X

def compute_loss(X, y, theta):
    """
    Computes the average squared difference between an observation's actual and
    predicted values for linear regression.  

    Input:
    - X: Input data (n instances over p features).
    - y: True labels (n instances).
    - theta: the parameters (weights) of the model being learned.

    Returns:
    - J: the loss associated with the current set of parameters (single number).
    """
    
    J = 0  # We use J for the loss.
    y_hat = np.dot(X,theta)
    diff = y_hat - y
    diff_squared = diff ** 2
    total = np.sum(diff_squared)
    J = total / (2 * len(y))
    return J

def gradient_descent(X, y, theta, eta, num_iters):
    """
    Learn the parameters of the model using gradient descent using 
    the training set. Gradient descent is an optimization algorithm 
    used to minimize some (loss) function by iteratively moving in 
    the direction of steepest descent as defined by the negative of 
    the gradient. We use gradient descent to update the parameters
    (weights) of our model.

    Input:
    - X: Input data (n instances over p features).
    - y: True labels (n instances).
    - theta: The parameters (weights) of the model being learned.
    - eta: The learning rate of your model.
    - num_iters: The number of updates performed.

    Returns:
    - theta: The learned parameters of your model.
    - J_history: the loss value for every iteration.
    """
    
    theta = theta.copy() # optional: theta outside the function will not change
    J_history = [] # Use a python list to save the loss value in every iteration
    for i in range(0,num_iters):
        diff = (np.dot(X,theta) - y)
        gradient = (1 / len(X)) * np.dot(X.T,diff)
        gradient = np.clip(gradient, -1e3, 1e3)
        theta = theta - (eta * gradient)
        theta = np.clip(theta, -1e5, 1e5)

        J_history.append(compute_loss(X,y,theta))

    return theta, J_history

def compute_pinv(X, y):
    """
    Compute the optimal values of the parameters using the pseudoinverse
    approach as you saw in class using the training set.

    #########################################
    #### Note: DO NOT USE np.linalg.pinv ####
    #########################################

    Input:
    - X: Input data (n instances over p features).
    - y: True labels (n instances).

    Returns:
    - pinv_theta: The optimal parameters of your model.
    """
    
    pinv_theta = []
    Xtx_inverse = np.linalg.inv(np.dot(X.T,X))
    Xty = np.dot(X.T,y)
    pinv_theta = np.dot(Xtx_inverse,Xty)

    return pinv_theta

def gradient_descent_stop_condition(X, y, theta, eta, max_iter, epsilon=1e-8):
    """
    Learn the parameters of your model using the training set, but stop 
    the learning process once the improvement of the loss value is smaller 
    than epsilon. This function is very similar to the gradient descent 
    function you already implemented.

    Input:
    - X: Input data (n instances over p features).
    - y: True labels (n instances).
    - theta: The parameters (weights) of the model being learned.
    - eta: The learning rate of your model.
    - max_iter: The maximum number of iterations.
    - epsilon: The threshold for the improvement of the loss value.
    Returns:
    - theta: The learned parameters of your model.
    - J_history: the loss value for every iteration.
    """


    theta = theta.copy()  # optional: theta outside the function will not change
    J_history = []  # Use a python list to save the loss value in every iteration
    for i in range(max_iter):
        diff = (np.dot(X, theta) - y)
        gradient = (1 / (X.shape[0])) * np.dot(X.T, diff)
        theta = theta - (eta * gradient)
        loss = compute_loss(X, y, theta)
        if loss > 1e10 or np.isnan(loss):
            print(f"Early stop at iteration {i}, loss too high.")
            break
        J_history.append(loss)
        if i > 0 and J_history[i-1] - J_history[i] < epsilon:
            break



    return theta, J_history

def find_best_learning_rate(X_train, y_train, X_val, y_val, iterations):
    """
    Iterate over the provided values of eta and train a model using 
    the training dataset. Maintain a python dictionary with eta as the 
    key and the loss on the validation set as the value.

    You should use the efficient version of gradient descent for this part. 

    Input:
    - X_train, y_train, X_val, y_val: the training and validation data
    - iterations: maximum number of iterations

    Returns:
    - eta_dict: A python dictionary - {eta_value : validation_loss}
    """
    
    etas = [0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 2, 3]
    eta_dict = {} # {eta_value: validation_loss}

    for eta in etas:
        theta_init = np.ones(X_train.shape[1])
        theta, _ = gradient_descent(X_train,y_train,theta_init,eta,iterations)
        loss = compute_loss(X_val, y_val, theta)
        eta_dict[eta] = loss

    return eta_dict

def forward_feature_selection(X_train, y_train, X_val, y_val, best_eta, iterations):
    """
    Forward feature selection is a greedy, iterative algorithm used to 
    select the most relevant features for a predictive model. The objective 
    of this algorithm is to improve the model's performance by identifying 
    and using only the most relevant features, potentially reducing overfitting, 
    improving accuracy, and reducing computational cost.

    You should use the efficient version of gradient descent for this part. 

    Input:
    - X_train, y_train, X_val, y_val: the input data without bias trick
    - best_eta: the best learning rate previously obtained
    - iterations: maximum number of iterations for gradient descent

    Returns:
    - selected_features: A list of selected top 5 feature indices
    """
    selected_features = []
    rows, numofFeatures = X_train.shape
    features_indices = set(range(numofFeatures))

    while len(selected_features) < min(5,numofFeatures):
        min_loss = float("inf")
        curr_best_index = -1
        curr_indices = features_indices - set(selected_features)
        if not curr_indices:
            break
        for i in curr_indices:
            curr_columns = selected_features + [i]
            train_matrix = apply_bias_trick(X_train[:,curr_columns])
            val_matrix = apply_bias_trick(X_val[:, curr_columns])
            theta_init = np.ones(train_matrix.shape[1])
            theta, _ = gradient_descent_stop_condition(train_matrix,y_train,theta_init,best_eta,iterations)
            loss = compute_loss(val_matrix,y_val,theta)
            if loss < min_loss:
                min_loss = loss
                curr_best_index = i
        if curr_best_index != -1:
            selected_features.append(curr_best_index)

    return selected_features

def create_square_features(df):
    """
    Create square features for the input data.

    Input:
    - df: Input data (n instances over p features) as a dataframe.

    Returns:
    - df_poly: The input data with polynomial features added as a dataframe
               with appropriate feature names
    """

    df_poly = df.copy()
    df_poly_parts = [df.copy()]


    for col in df.columns:
        squared = pd.DataFrame({f"{col}^2": df[col] ** 2})
        df_poly_parts.append(squared)


    cols = df.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            name = f"{cols[i]}*{cols[j]}"
            interaction = pd.DataFrame({name: df[cols[i]] * df[cols[j]]})
            df_poly_parts.append(interaction)


    df_poly = pd.concat(df_poly_parts, axis=1).copy()


    return df_poly