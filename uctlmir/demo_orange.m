
clear;clc;close all

load navelorange
Xs = A9m2;
Xt = A9m1;

[n,p] = size(Xs);
n_test = floor(0.25 * n);

[train,test] = duplex(Xs,n_test);

Xs_train = Xs(train,:);
Xt_train = Xt(train,:);
y_train = y(train);
Xs_test = Xs(test,:);
Xt_test = Xt(test,:);
y_test = y(test);

Result_UCTLMIRmodel = UCTLMIRmodel(Xs_train, y_train, 7);
Result_UCTLMIRpredict = UCTLMIRpredict(Xt_test,Result_UCTLMIRmodel,1);
y_hat = Result_UCTLMIRpredict.yt_hat;
RMSEP =  rmse(y_test,y_hat);
RPDP = rpd(y_test,y_hat);