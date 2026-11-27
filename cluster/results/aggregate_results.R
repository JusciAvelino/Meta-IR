library(devtools)
library(nloptr)
library(rpart)

install_github("nunompmoniz/IRon", dependencies = TRUE, INSTALL_opts = '--no-lock')

library(IRon)

regressors <- list("BaggingRegressor", "DecisionTreeRegressor", "MLPRegressor", "RandomForestRegressor", "SVR", "XGBRegressor")
data_set <- Sys.glob(file.path("/home/juscimara/Documentos/NOVOSRESULTADOS/DS-3/*.csv"))

df_total <- data.frame()
df_total_mean <- data.frame()

for (d in data_set){
  
  ds_vec <- c()
  #df_1 <- data.frame()
  ds <- read.csv(d)
  y <- ds$target
  ds_n <- basename(d)
  #print(ds_n)

  for(r in regressors){
    df_1 <- data.frame()
    df_mean <- data.frame()
    
    Precision <- c()
    Recall <- c()
    F1_score <- c()
    SERA <- c()
    
    config_vec <- c()
    
    std_Precision <- c()
    std_Recall <- c()
    std_F1_score <- c()
    std_SERA <- c()
    
    true = sprintf("/home/juscimara/Documentos/NOVOSRESULTADOS/RESULTADOS/NONE/%s/BaggingRegressor", ds_n)
    predict = sprintf("/home/juscimara/Documentos/NOVOSRESULTADOS/RESULTADOS/NONE/%s/%s", ds_n, r)
    
    #urls_count = 0
    perc <- list('None')
    noise <- list('0.1', '0.5', '0.05')
    #while (urls_count < 120){
      for (x in perc){
        print(x)
        #for (n in noise){
          print(n)
          prec_vec <- c()
          rec_vec <- c()
          f1_vec <- c()
          sera_vec <- c()
          
          config <- sprintf("%s_None_(%s)", r, x)
          config_vec <- c(config_vec, config)
          
          for (i in 1:20){
            print(i)
            #count = 0
            
            test_ <- sprintf("%s/Test%s_None_None_BaggingRegressor.csv", true, i)
            fold <- sprintf("Fold - %s", i)
            print(test_)
            #print(test_)
            pred_ <- sprintf("%s/Pred%s_None_%s_%s.csv", predict, i, x, r)
            print(pred_)
            
            test <- read.csv(test_)
            ind <- test[, c("X0")]
            ind <- ind+1
            test <- test[, c("X1")]
            
            pred <- read.csv(pred_)
            pred <- pred[, c("X1")]
            
            #print(test)
            #print(pred)
            
            ds_test <- ds[ind,]
            
            #print(ind)
            #print(ds_test)
            #print("1 - AQUI")
            
            ph <- phi.control(y)
            ls <- loss.control(y)
            #print("2 - AQUI")
            phi.trues <- phi(ds_test$target,ph)
            #print("3 - AQUI")
            prec <- util(pred,test,ph,ls,util.control(umetric="P",event.thr=0.8))
            rec  <- util(pred,test,ph,ls,util.control(umetric="R",event.thr=0.8))
            F1   <- util(pred,test,ph,ls,util.control(umetric="Fm",beta=1,event.thr=0.8))
            sera <- sera(test, pred, phi.trues = phi.trues)
            
            
            prec_vec <- c(prec_vec, prec)
            rec_vec <- c(rec_vec, rec)
            f1_vec <- c(f1_vec, F1)
            sera_vec <- c(sera_vec, sera)
            
            print("AQUI")
            print(f1_vec)
            
            df <- data.frame(fold, ds_n, config, prec, rec, F1, sera)
            #print(df)
            df_1 <- bind_rows(df_1, df)
            df <- data.frame()
            
            #print(df_1)
          
            #count <- count + 1
            #if (count < 6)
             # count <- 0
          #  urls_count <- urls_count + 1
          
          }  
          
          #print(fold)
          #print(prec_vec)
          #print(rec_vec)
          #print(f1_vec)
          #print(sera_vec)
          
          print(fold)
          print("DEPOIS AQUI")
          print(f1_vec)
          
          mean_prec <- mean(prec_vec)
          Precision <- c(Precision, mean_prec)
          
          std_prec <- sd(prec_vec)
          std_Precision <- c(std_Precision, std_prec)
          #print(std_Precision)
          
          mean_rec <- mean(rec_vec)
          Recall <- c(Recall, mean_rec)
          
          std_rec <- sd(rec_vec)
          std_Recall <- c(std_Recall, std_rec)
          
          
          mean_f1 <- mean(f1_vec)
          print(mean_f1)
          F1_score <- c(F1_score, mean_f1)
          print(F1_score)
          
          std_f1 <- sd(f1_vec)
          std_F1_score <- c(std_F1_score, std_f1)
          
          
          mean_sera <- mean(sera_vec)
          SERA <- c(SERA, mean_sera)
          
          std_sera <- sd(sera_vec)
          std_SERA <- c(std_SERA, std_sera)
          
          
        #}
      }
    print(F1_score)
    df_mean <- data.frame(ds_n, config_vec, Precision, std_Precision, Recall, std_Recall, F1_score, std_F1_score, SERA, std_SERA)
    df_total_mean <- bind_rows(df_total_mean, df_mean)
    
    df_total <- bind_rows(df_total, df_1)
  }
}

write.csv(df_total,"/home/juscimara/Documentos/NOVOSRESULTADOS/RESULTADOS/None_.csv")
write.csv(df_total_mean,"/home/juscimara/Documentos/NOVOSRESULTADOS/RESULTADOS/None_mean.csv")

