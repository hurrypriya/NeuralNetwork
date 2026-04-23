import numpy as np


x1=[10,-1,8,-20]
x2=[12,5,16,-16]
y=[8,4,6,0]
n=len(x1)
alpha=0.001
iterations=100


def forward_pass(A,B):
    y_pred=[]
    total_error=0
    for i in range(n):
        yhat=A*x1[i]+B*x2[i]
        y_pred.append(yhat)
        E=(yhat-y[i])**2
        total_error+=E
    return y_pred,total_error
def update_weights(A,B,y_pred,y,alpha):
    dj_dA=0
    dj_dB=0

    for i in range(n):
        dj_dA=+2*(y_pred[i]-y[i])*x1[i]
        dj_dB=+2*(y_pred[i]-y[i])*x2[i]

    A=A-alpha*dj_dA
    B=B-alpha*dj_dB
    return A,B

np.random.seed(123)
random_init=np.random.randn(3)
A,B=random_init[0],random_init[1]
print(f"Initialised Weights: A{A}|B{B}")
error=[]
for iternum in range(iterations):
    y_pred,total_error=forward_pass(A,B)
    print(f"iteration:{iternum}|Error:{total_error}")
    error.append(total_error)
    #Early stopping condition
    if total_error<20:
        print("Early stopping as the error condition is met")
        break
    A,B=update_weights(A,B,y_pred,y,alpha)