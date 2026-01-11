import numpy as np
from sklearn.neural_network import MLPClassifier
import matplotlib.pyplot as plt

X = [[0, 0], 
     [0, 1], 
     [1, 0], 
     [1, 1]]

X_trian = np.array(X)

Y = [0, 0, 0, 1]
hidden = 8
Y_trian = np.array(Y)

model = MLPClassifier(hidden_layer_sizes=(hidden),
                      random_state=1,verbose=True,
                      max_iter=1200)

model.fit(X_trian, Y_trian)

print("Score : ", model.score(X_trian, Y_trian))
print("predicted : ", model.predict(X_trian))
print("target : ",np.array(Y_trian))
print((coef.shape for coef in model.coefs_))

from mlxtend.plotting import plot_decision_regions
plt.figure(figsize=(4.5,3.5))
plot_decision_regions(X_trian,np.array(Y_trian),clf = model,legend = 2)
plt.title('MLP: 2 Classes (hidden layer: {})'.format(2))

plt.xticks([])
plt.yticks([])
plt.xlabel('x1')
plt.ylabel('x2')
plt.show()