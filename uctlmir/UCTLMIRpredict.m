% -------------------------------------------------------------------------
% Function: Result = UCTLMIRpredict(Xt,model,add)
% 
% Aim:
% unsupervised calibration transfer 
% via likelihood maximization inverse regression
% 
% Input:
% Xt, matrix (nt,p), target domain spectra
% model, calibration model of UCT-LMIR (function UCTLMIRmodel.m)
% add, if add == 1, the difference information between the source and
% target domain spectra is used, if add == 0, it is not used
% 
% Output:
% yt_hat, vector (nt,1), target domain prediction value

% Example: 
% Result_UCTLMIRmodel = UCTLMIRmodel(Xs, ys, 7);
% Result_UCTLMIRpredict = UCTLMIRpredict(Xt,Result_UCTLMIRmodel,1);

% Written by Xudong Huang
% https://github.com/HuangXudong99/uctlmir

function Result = UCTLMIRpredict(Xt,model,add)

Ws = model.Ws;
nt = size(Xt,1);

Xs_pc = model.Xs_pc;
Xt_pc = bsxfun(@minus, Xt, mean(Xt)) * Ws;

if add == 1
    ns = size(Xs_pc,1);
    [grid_Xt_pc, grid_Xs_pc] = meshgrid(1:nt,1:ns);
    Xt_pc_rows = Xt_pc(grid_Xt_pc,:);
    Xs_pc_rows = Xs_pc(grid_Xs_pc,:);
    R = Xt_pc_rows - Xs_pc_rows;
    cov_add = cov(R);
elseif add == 0
    cov_add = 0;
end

covE = model.covE;
covt = covE + cov_add;

X_pred_LMIR = model.X_pred_LMIR;
y_exp_vector = model.y_exp_vector;
yt_hat = zeros(nt,1);
for i = 1:nt
    Errt = X_pred_LMIR - repmat(Xt_pc(i,:),1000,1);
    LLt = Errt / covt * Errt';
    LLt = diag(LLt);
    [~,indt] = min(LLt);
    yt_hat(i) = y_exp_vector(indt);
end

Result.yt_hat = yt_hat;

Result.cov_add = cov_add;
Result.Xt_pc = Xt_pc;

end