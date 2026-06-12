function result = rpd(y,yhat)

    sd = std(y);
    rmse = sqrt(mean((y-yhat).^2));

    result = sd / rmse;

end