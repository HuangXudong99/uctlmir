function result = rmse(y,yhat)

    result = sqrt(mean((y-yhat).^2));

end