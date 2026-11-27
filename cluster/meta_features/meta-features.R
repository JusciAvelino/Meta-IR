library("ECoL")

data_sets <- Sys.glob(file.path("ds_time/*.csv"))

for(i in data_sets){
   start.time <- Sys.time()
   print(i)
   ds <- read.csv(i)
   ds_n <- basename(i)

   l <- linearity(target~ ., ds, summary=c("mean", "min", "max", "sd"))
   d <- dimensionality(target~ ., ds, summary=c("mean", "min", "max", "sd"))
   c <- correlation(target~ ., ds, summary=c("mean", "min", "max", "sd"))
   s <- smoothness(target~ ., ds, summary=c("mean", "min", "max", "sd"))

   myList <- list(l=l, d=d, c=c, s=s)
   df <- data.frame(matrix(unlist(myList), nrow=40, byrow=TRUE),stringsAsFactors=FALSE)
   #w = sprintf("meta-features_extreme/%s", ds_n)
   #write.csv(df, w, row.names = FALSE)
   end.time <- Sys.time()
   time.taken <- end.time - start.time
   print(difftime(end.time, start.time, units = "secs"))
   time.taken
}


