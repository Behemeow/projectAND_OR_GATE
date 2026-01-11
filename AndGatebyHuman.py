import numpy as np

x = np.array([[0,0,1,1],[0,1,0,1]])
y = np.array([0,0,0,1])
w0 = -0.5
w1 = 0.5
w2 = 0.5

Sumf = x[0]*w1 + x[1]*w2 + w0
def binary_step(x):
    return np.where(x > 0, 1, 0)

def model(x):
    pre = binary_step(x)
    return pre

predict = model(Sumf)
print("Out label Y : ",y)
print("Out pridicted : ",predict)