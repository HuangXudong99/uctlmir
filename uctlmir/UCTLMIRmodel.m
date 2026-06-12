% -------------------------------------------------------------------------
% Function: Result = UCTLMIRmodel(Xs, ys, LVs)
% 
% Aim:
% unsupervised calibration transfer 
% via likelihood maximization inverse regression
% 
% Input:
% Xs, matrix (ns,p), source domain spectra
% ys, vector (ns,1), source domain reference value
% LVs, number of latent variables
% 
% Output:
% ys_hat, vector (ns,1), source domain prediction value
% RMSE, root mean square error in source domain;
% RPD, residual prediction deviation in source domain;

% Example: 
% Result_UCTLMIRmodel = UCTLMIRmodel(Xs, ys, 7);
% Result_UCTLMIRpredict = UCTLMIRpredict(Xt,Result_UCTLMIRmodel,1);

% Written by Xudong Huang
% https://github.com/HuangXudong99/uctlmir

function Result = UCTLMIRmodel(Xs, ys, LVs)

pc = LVs;
ns = size(Xs,1);

[~,~,~,~,~,~,~,stats] = plsregress(Xs,ys,LVs);
Xs_pc = bsxfun(@minus, Xs, mean(Xs)) * stats.W;

y_exp_vector = linspace(min(ys),max(ys),1000)';

Xs_pred = zeros(ns,pc);
X_pred_LMIR = zeros(1000, pc);
models = zeros(2,pc);
y_exp_vector1 = [ones(1000,1),y_exp_vector];
for i = 1:pc
    xs_i = Xs_pc(:,i);
    model = fitlm(ys, xs_i);
    Xs_pred(:,i) = predict(model,ys);
    models(:,i) = model.Coefficients.Estimate;
    X_pred_LMIR(:,i) = y_exp_vector1 * models(:,i);
end

E = Xs_pc - Xs_pred;
covE = cov(E);

ys_hat = zeros(ns,1);
for i = 1:ns
    Errs = X_pred_LMIR - repmat(Xs_pc(i,:),1000,1);
    LLs = Errs / covE * Errs';
    LLs = diag(LLs);
    [~,inds] = min(LLs);
    ys_hat(i) = y_exp_vector(inds);
end

Result.ys_hat = ys_hat;
Result.RMSE =  rmse(ys,ys_hat);
Result.RPD = rpd(ys,ys_hat);

Result.Xs_pc = Xs_pc;
Result.X_pred_LMIR = X_pred_LMIR;
Result.y_exp_vector = y_exp_vector;
Result.LVs = LVs;
Result.models = models;
Result.E =E;
Result.covE = covE;
Result.Ws = stats.W;

end
