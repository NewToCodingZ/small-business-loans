############################### Project 3###########################
###################################################################
#####Create Models Based off SBA Loans and see what variables are mostly like to defalt. 
#Step 1- CLean data and inspect for any NAs. Drop columns if needed. missing vlaues or outliers
#Step 2- Build models Knn, Naive Bayes, Classification, bagging, boosting, random, and Logistic regression
#step 3-Examine the models; which one's are the best? Why? Graph them using lift charts, ROC and matrixces

##############KNN Model#####################################################
###############################################################################
############  Step One #######################################################

#Import the Data
library(readr)
SBAcase <- read_csv("D:/R/Project 2/SBAcase.csv")

#Drop the columns that have no effect or should not be in data 
SBAcase <- subset(SBAcase, select = -c(Selected, LoanNr_ChkDgt, Name, City, State, Zip, Bank, BankState,
                                       NAICS, ApprovalDate, ApprovalFY, FranchiseCode, ChgOffDate, 
                                       DisbursementDate, DisbursementGross, MIS_Status, ChgOffPrinGr,
                                       GrAppv, New, RealEstate,Portion, Recession,daysterm, LowDoc ))

# lets see if there is any duplicates and drop them if needed starting obs at 2102
duplicated_rows <- SBAcase[duplicated(SBAcase), ] # looks like we have 0
SBAcase <- SBAcase[!duplicated(SBAcase), ]  # we have 0 duplicates

#lets see if there is any NA's
any(is.na(SBAcase))  # if true then we have NA's 
sum(is.na(SBAcase))  # we have 12 NA's 
colSums(is.na(SBAcase)) #lets see what columns have the NAs In 

#Since the data that has the NA's we will just drop those rows since the data is less then 5 % of it overall
SBAcase <- na.omit(SBAcase)

str(SBAcase) # looking at D types

#########################################################################################
############Step 2 #####################################################################

# data prep, we will make default into a factor
SBAcase$Default <- as.factor(SBAcase$Default)

#load packages 
library(caret)
library(klaR)
library(gains)
library(pROC)

###############################################################################
##########################KNN (Scale Data Quantitative)#############################
#data prep
SBAcase$Default<-as.factor(SBAcase$Default)

#data partition
set.seed(1)
myIndex<-createDataPartition(SBAcase$Default, p=0.7, list=FALSE)
trainSet<-SBAcase[c(myIndex),]
validationSet<-SBAcase[-myIndex,]

# build the model
myCtrl<-trainControl(method="cv", number=10)
myGrid<-expand.grid(.k=c(1:10))

set.seed(1)
KNN_fit<-train(Default~., data=trainSet, method="knn", trControl=myCtrl, tuneGrid=myGrid)
KNN_fit

##### Performance Metrics #####

#make predictions
KNN_Class<-predict(KNN_fit, newdata=validationSet)
confusionMatrix(KNN_Class, validationSet$Default, positive="1")
validationSet$Default <- factor(validationSet$Default, levels = levels(trainSet$Default))

#alternative cutoff
KNN_Class_prob<-predict(KNN_fit, newdata=validationSet, type="prob")
KNN_Class_prob
confusionMatrix(as.factor(ifelse(KNN_Class_prob[,2]>0.7,"1","0")),validationSet$Default, positive="1")
#want a highter threshold with fewer false positives but higher false negatives

###### Performance Charts #####
#convert dv to numeric
validationSet$Default<-as.numeric(as.character(validationSet$Default))

#Create gains table
gains_table<-gains(validationSet$Default, KNN_Class_prob[,2])
gains_table

# Cumulative Lift Chart
plot(c(0, gains_table$cume.pct.of.total*sum(validationSet$Default))~c(0, gains_table$cume.obs),
     xlab="# of cases", ylab="Cumulative", main="Cumulative Lift Chart", type="l")
lines(c(0,sum(validationSet$Default))~c(0,dim(validationSet)[1]),col="red",lty=2)

# Decile-Wise Lift Chart
barplot(gains_table$mean.resp/mean(validationSet$Default), names.arg=gains_table$depth, 
        xlab="Percentile", ylab="Lift", ylim=c(0,3), main="Decile-Wise Lift Chart")

# Obtain the lift of the leftmost bar (top decile)
leftmost_bar_lift <- gains_table$mean.resp[1] / mean(validationSet$Default)
leftmost_bar_lift2 <- gains_table$mean.resp[2] / mean(validationSet$Default)
# ROC
roc_object<-roc(validationSet$Default, KNN_Class_prob[,2])
plot.roc(roc_object)
auc(roc_object)

############################################################################################

############################################################################################

####################################Model 2- Naive Bayes ###################################


#Import the Data
library(readr)
SBAcase2 <- read_csv("D:/R/Project 2/SBAcase.csv")

#Drop the columns that have no effect or should not be in data 
SBAcase2 <- subset(SBAcase2, select = -c(Selected, LoanNr_ChkDgt, Name, City, State, Zip, Bank, BankState,
                                         NAICS, ApprovalDate, ApprovalFY, FranchiseCode, ChgOffDate, 
                                         DisbursementDate, DisbursementGross, MIS_Status, ChgOffPrinGr,
                                         GrAppv, New, RealEstate,Portion, Recession,daysterm, LowDoc))

#Since the data that has the NA's we will just drop those rows since the data is less then 5 % of it overall
SBAcase2 <- na.omit(SBAcase2)



#########################################################################################
############Step 2 #####################################################################

# data prep, we will make default into a factor
SBAcase2$Default <- as.factor(SBAcase2$Default)

#load packages 
library(caret)
library(klaR)
library(gains)
library(pROC)

############################################################################################



#data prep
SBAcase2$Default<-as.factor(SBAcase2$Default)

#data partition
set.seed(1)
myIndex2<-createDataPartition(SBAcase2$Default, p=0.6, list=FALSE)
trainSet2<-SBAcase2[myIndex2,]
validationSet2<-SBAcase2[-myIndex2,]

# build model
myCtrl2<-trainControl(method='cv',number=10)
set.seed(1)
nb_fit2<-train(Default~., data=trainSet2, method="nb", trControl=myCtrl2)
nb_fit2

##### Performance Metrics #####
nb_class2<-predict(nb_fit2, newdata=validationSet2)
confusionMatrix(nb_class2, validationSet2$Default, positive="1")

#adjust cutoff
nb_class_prob2<-predict(nb_fit2, validationSet2, type="prob")
#want more precision fewer flase positives by may decrease recall (more false negatives).
confusionMatrix(as.factor(ifelse(nb_class_prob2[,2]>0.75,"1","0")),validationSet2$Default, positive="1")

##### Performance Charts #####
nb_class_prob2<-predict(nb_fit2, validationSet2, type="prob")
validationSet2$Default<-as.numeric(as.character(validationSet2$Default))

#make gains table
gains_table2<-gains(validationSet2$Default, nb_class_prob2[,2])
gains_table2

# cumulative lift chart
plot(c(0,gains_table2$cume.pct.of.total*sum(validationSet2$Default))~
       c(0, gains_table2$cume.obs),
     xlab="# of cases", ylab="Cumulative", type="l")
lines(c(0, sum(validationSet2$Default))~c(0,dim(validationSet2)[1]), col="red",lty=2)

#Decile-Wise Lift Chart
barplot(gains_table2$mean.resp/mean(validationSet2$Default),
        names.arg=gains_table2$depth, xlab="Percentile", ylab="Lift",
        ylim=c(0,1.5), main="Decile-Wise Lift Chart")

# Obtain the lift of the leftmost bar (top decile)
leftmost_bar_lift <- gains_table2$mean.resp[1] / mean(validationSet2$Default)
leftmost_bar_lift2 <- gains_table2$mean.resp[2] / mean(validationSet2$Default)



# ROC
roc_object2<-roc(validationSet2$Default, nb_class_prob2[,2])
plot.roc(roc_object2)
auc(roc_object2)


######################################################################################

######################################################################################

#################################Classification Tree ####################################


suppressWarnings(RNGversion("3.5.3"))

#  Import the data from the HELOC_Data file
library(readr)
SBAcase3 <- read_csv("D:/R/Project 2/SBAcase.csv")

#Drop the columns that have no effect or should not be in data 
SBAcase3 <- subset(SBAcase3, select = -c(Selected, LoanNr_ChkDgt, Name, City, State, Zip, Bank, BankState,
                                         NAICS, ApprovalDate, ApprovalFY, FranchiseCode, ChgOffDate, 
                                         DisbursementDate, DisbursementGross, MIS_Status, ChgOffPrinGr,
                                         GrAppv, New, RealEstate,Portion, Recession,daysterm, LowDoc ))

#Since the data that has the NA's we will just drop those rows since the data is less then 5 % of it overall
SBAcase3 <- na.omit(SBAcase3)

any(is.na(SBAcase3))  # if true then we have NA's 

#########################################################################################
############Step 2 #####################################################################

# data prep, we will make default into a factor
SBAcase3$Default <- as.factor(SBAcase3$Default)

#load packages 
library(caret)
library(klaR)
library(gains)
library(pROC)
#Load libraries
library(rpart)
library(rpart.plot)


# data prep
SBAcase3$Default<-as.factor(SBAcase3$Default)

# partition the data
set.seed(1)
myIndex3<-createDataPartition(SBAcase3$Default, p=0.7, list=FALSE)
trainSet3<-SBAcase3[myIndex3,]
validationSet3<-SBAcase3[-myIndex3,]

#build model
set.seed(1)
default_tree<-rpart(Default~., data=trainSet3, method="class")
summary(default_tree)
nb_fit3 <- train(Default~., data = trainSet3, method = "nb", trControl= default_tree)

#plot model
prp(default_tree, type=1, extra=1, under=TRUE)

#Full Tree
set.seed(1)
full_tree<-rpart(Default~., data=trainSet3, method="class", cp=0, minsplit=2, minbucket=1)
prp(full_tree, type=1, extra=1, under=TRUE)

#Examine cp
printcp(full_tree)

#prune tree
pruned_tree<-prune(full_tree, cp=0.01455301)
prp(pruned_tree, type=1, extra=1, under=TRUE)

########################################################################

#evaluate performacne
myCtrl3<-trainControl(method='cv',number=10)
nb_fit3<-train(Default~., data=trainSet3, method="nb", trControl=myCtrl3)
nb_class3<-predict(nb_fit3, validationSet3, type="prob")

# Predict on the validation set
tree_predictions <- predict(pruned_tree, validationSet3, type = "class")

# Generate confusion matrix
conf_matrix <- confusionMatrix(tree_predictions, validationSet3$Default)

# Print confusion matrix
print(conf_matrix)

# Predict probabilities (ensure they are for the positive class)
predicted_prob <- predict(pruned_tree, validationSet3, type="prob")[,2]

# Create gains table (decile-wise)
gains_table <- gains(as.numeric(validationSet3$Default) - 1, predicted_prob)
gains_table
#######################################################################################
#####################################################################################
#Decile-Wise Lift Chart
plot(c(0, gains_table$cume.pct.of.total * sum(validationSet3$Default == "1")) ~ 
       c(0, gains_table$cume.obs), type="l", col="red", lwd=2, 
     xlab="Number of Cases", ylab="Cumulative Defaults Captured",
     main="Cumulative Lift Chart (Decile-wise)")

leftmost_bar_lift <- gains_table$mean.resp[1] / mean(as.numeric(as.character(validationSet3$Default)))
leftmost_bar_lift2 <- gains_table$mean.resp[2] / mean(as.numeric(as.character(validationSet3$Default)))


# ROC
roc_object3<-roc(validationSet3$Default, nb_class3[,2])
plot.roc(roc_object3)
auc(roc_object3)





####################################################################################################

###################################################################################################

############################# Bagging  ################################################
#import data
#load packages
library(caret)
library(gains)
library(pROC)
library(randomForest)

#  Import the data from the HELOC_Data file
library(readr)
SBAcase4 <- read_csv("D:/R/Project 2/SBAcase.csv")

#Drop the columns that have no effect or should not be in data 
SBAcase4 <- subset(SBAcase4, select = -c(Selected, LoanNr_ChkDgt, Name, City, State, Zip, Bank, BankState,
                                         NAICS, ApprovalDate, ApprovalFY, FranchiseCode, ChgOffDate, 
                                         DisbursementDate, DisbursementGross, MIS_Status, ChgOffPrinGr,
                                         GrAppv, New, RealEstate,Portion, Recession,daysterm, LowDoc ))

#Since the data that has the NA's we will just drop those rows since the data is less then 5 % of it overall
SBAcase4 <- na.omit(SBAcase4)


#data prep
SBAcase4$Default<-as.factor(SBAcase4$Default)


#data partition
set.seed(1)
myIndex4<-createDataPartition(SBAcase4$Default, p=0.7, list=FALSE)
trainSet4<-SBAcase4[myIndex4,]
validationSet4<-SBAcase4[-myIndex4,]

### Bagging Tree
#build model
set.seed(1)
bagging_tree<-randomForest(Default~., data=trainSet4, ntree=100, mtry=3, importance=TRUE)
#examine variable importance
varImpPlot(bagging_tree, type=1)
#examine performance
predicted_class<-predict(bagging_tree, validationSet4)
confusionMatrix(predicted_class, validationSet4$Default, positive="1")

#performance charts
predicted_prob<-predict(bagging_tree, validationSet4, type="prob")
validationSet4$Default<-as.numeric(as.character(validationSet4$Default))

gains_table4<-gains(validationSet4$Default, predicted_prob[,2])

plot(c(0, gains_table4$cume.pct.of.total*sum(validationSet4$Default))~c(0, gains_table4$cume.obs),
     xlab="# of cases", ylab="Cumulative", main="Cumulative Lift Chart", type="l")
lines(c(0,sum(validationSet4$Default))~c(0,dim(validationSet4)[1]),col="red",lty=2)

leftmost_bar_lift <- gains_table4$mean.resp[1] / mean(as.numeric(as.character(validationSet4$Default)))
leftmost_bar_lift2 <- gains_table4$mean.resp[2] / mean(as.numeric(as.character(validationSet4$Default)))

barplot(gains_table4$mean.resp/mean(validationSet4$Default), names.arg=gains_table4$depth, 
        xlab="Percentile", ylab="Lift", ylim=c(0,3), main="Decile-Wise Lift Chart")

roc_object4<-roc(validationSet4$Default, predicted_prob[,2])
plot.roc(roc_object4)
auc(roc_object4)






###################################################################################################

#################################################################################################

###########################Boosting Tree 

#import data
#load packages
library(caret)
library(gains)
library(pROC)
library(adabag)
library(randomForest)

#  Import the data from the file
library(readr)
SBAcase5 <- read_csv("D:/R/Project 2/SBAcase.csv")

#Drop the columns that have no effect or should not be in data 
SBAcase5 <- subset(SBAcase5, select = -c(Selected, LoanNr_ChkDgt, Name, City, State, Zip, Bank, BankState,
                                         NAICS, ApprovalDate, ApprovalFY, FranchiseCode, ChgOffDate, 
                                         DisbursementDate, DisbursementGross, MIS_Status, ChgOffPrinGr,
                                         GrAppv, New, RealEstate,Portion, Recession,daysterm, LowDoc,
                                         NewExist, CreateJob, RetainedJob, BalanceGross))

#Since the data that has the NA's we will just drop those rows since the data is less then 5 % of it overall
SBAcase5 <- na.omit(SBAcase5)


#data prep
SBAcase5$Default<-as.factor(SBAcase5$Default)

#partition data
set.seed(1)
myIndex5<-createDataPartition(SBAcase5$Default, p=0.7, list=FALSE)
trainSet5<-SBAcase5[myIndex5,]
validationSet5<-SBAcase5[-myIndex5,]

set.seed(1)
boosting_tree<-boosting(Default~., data=trainSet5, mfinal=10)
##########################################################################


mydata <- SBAcase5[, -c(4,6)]

myIndex5<-createDataPartition(mydata$Default, p=0.7, list=FALSE)
trainSet5<-mydata[myIndex5,]
validationSet5<-mydata[-myIndex5,]

set.seed(1)
boosting_tree<-boosting(Default~., data=trainSet5, mfinal=10)

###################################################################################

#evaluate performance
prediction<-predict(boosting_tree, validationSet5)
confusionMatrix(as.factor(prediction$class), validationSet5$Default, positive="1")

#performance charts
validationSet5$Default<-as.numeric(as.character(validationSet5$Default))
gains_table5<-gains(validationSet6$Default, prediction$prob[,2])
gains_table5
plot(c(0,gains_table5$cume.pct.of.total*sum(validationSet5$Default)), 
     c(0,gains_table5$cume.obs), xlab="# cases", ylab="Cumulative", 
     type="l")
lines(c(0,sum(validationSet5$Default))~c(0,dim(validationSet5)[1]),
      col="red", lty=2)

barplot(gains_table5$mean.resp/mean(validationSet5$Default),
        names.arg=gains_table5$depth, xlab="Percentile", ylab="Lift",
        ylim=c(0,3), main="Decile-Wise Lift Chart")

roc_object5<-roc(validationSet5$Default, prediction$prob[,2])
plot(roc_object5)
auc(roc_object5)





##########################################################################################

#############################Random Forest #####################################################

#import data
#load packages
library(caret)
library(gains)
library(pROC)
library(adabag)
library(randomForest)

#  Import the data from the file
library(readr)
SBAcase6 <- read_csv("D:/R/Project 2/SBAcase.csv")

#Drop the columns that have no effect or should not be in data 
SBAcase6 <- subset(SBAcase6, select = -c(Selected, LoanNr_ChkDgt, Name, City, State, Zip, Bank, BankState,
                                         NAICS, ApprovalDate, ApprovalFY, FranchiseCode, ChgOffDate, 
                                         DisbursementDate, DisbursementGross, MIS_Status, ChgOffPrinGr,
                                         GrAppv, New, RealEstate,Portion, Recession,daysterm, LowDoc ))

#Since the data that has the NA's we will just drop those rows since the data is less then 5 % of it overall
SBAcase6 <- na.omit(SBAcase6)

#data prep
SBAcase6$Default<-as.factor(SBAcase6$Default)

myIndex6<-createDataPartition(SBAcase6$Default, p=0.7, list=FALSE)
trainSet6<-SBAcase6[myIndex6,]
validationSet6<-SBAcase6[-myIndex6,]

set.seed(1)
randomforest_tree<-randomForest(Default~., data=trainSet6, ntree=100, mtry=2, importance=TRUE)

varImpPlot(randomforest_tree, type=1)

#examine performance
predicted_class<-predict(randomforest_tree, validationSet6)
confusionMatrix(predicted_class, validationSet6$Default, positive="1")

#performance charts
predicted_prob<-predict(randomforest_tree, validationSet6, type="prob")
validationSet6$Default<-as.numeric(as.character(validationSet6$Default))

gains_table6<-gains(validationSet6$Default, predicted_prob[,2])

plot(c(0, gains_table6$cume.pct.of.total*sum(validationSet6$Default))~c(0, gains_table6$cume.obs),
     xlab="# of cases", ylab="Cumulative", main="Cumulative Lift Chart", type="l")
lines(c(0,sum(validationSet6$Default))~c(0,dim(validationSet6)[1]),col="red",lty=2)

barplot(gains_table6$mean.resp/mean(validationSet6$Default), names.arg=gains_table6$depth, 
        xlab="Percentile", ylab="Lift", ylim=c(0,3), main="Decile-Wise Lift Chart")

leftmost_bar_lift <- gains_table6$mean.resp[1] / mean(as.numeric(as.character(validationSet6$Default)))
leftmost_bar_lift2 <- gains_table6$mean.resp[2] / mean(as.numeric(as.character(validationSet6$Default)))

roc_object6<-roc(validationSet6$Default, predicted_prob[,2])
plot.roc(roc_object6)
auc(roc_object6)






######################################################################################################

######################################################################################################

#############################################Regression Logistic
#  Import the data from the HELOC_Data file
library(readr)
SBAcase7 <- read_csv("D:/R/Project 2/SBAcase.csv")

#Drop the columns that have no effect or should not be in data 
SBAcase7 <- subset(SBAcase7, select = -c(Selected, LoanNr_ChkDgt, Name, City, State, Zip, Bank, BankState,
                                         NAICS, ApprovalDate, ApprovalFY, FranchiseCode, ChgOffDate, 
                                         DisbursementDate, DisbursementGross, MIS_Status, ChgOffPrinGr,
                                         GrAppv, New, RealEstate,Portion, Recession,daysterm, LowDoc ))

#Since the data that has the NA's we will just drop those rows since the data is less then 5 % of it overall
SBAcase7 <- na.omit(SBAcase7)

any(is.na(SBAcase7))  # if true then we have NA's 


#Gap maodel will look take trends of loan types and characteristics of them 
Gap_model <- glm(Default ~ Term + NoEmp + NewExist + UrbanRural + CreateJob + RetainedJob + RevLineCr
                  + SBA_Appv + xx, 
                  family = binomial, data = SBAcase7)
summary(Gap_model)

TData<- SBAcase7[1:1675,]
VData <- SBAcase7[1676: 2093, ]

Pred <-predict(Gap_model, VData)
rmse <- sqrt(mean((VData$Default-Pred)^2, na.rm = TRUE))

Pred_Prob <- predict(Gap_model, VData, type = "response")  # Get probabilities
Pred_Class <- ifelse(Pred_Prob > 0.7, 1, 0)  # Convert probabilities to binary classes
conf_matrix <- table(Pred_Class, VData$Default)
print(conf_matrix)

accuracy <- sum(diag(conf_matrix)) / sum(conf_matrix)
print(paste("Accuracy:", round(accuracy, 4)))
sensitivity <- conf_matrix[2,2] / sum(conf_matrix[,2])
print(paste("Sensitivity:", round(sensitivity, 4)))
specificity <- conf_matrix[1,1] / sum(conf_matrix[,1])
print(paste("Specificity:", round(specificity, 4)))



# Create gains table
gains_table <- gains(VData$Default, Pred_Prob)
print(gains_table)

# Plot Gains Chart
plot(c(0, gains_table$cume.pct.of.total * sum(VData$Default == 1)) ~ 
       c(0, gains_table$cume.obs), type = "l", col = "red", lwd = 2, 
     main = "Cumulative Lift Chart (Decile-wise)")

# Get Leftmost Bar Lift
leftmost_bar_lift <- gains_table$mean.resp[1] / mean(VData$Default)
leftmost_bar_lift2 <- gains_table$mean.resp[2] / mean(VData$Default)

# Compute ROC and AUC
roc_curve <- roc(VData$Default, Pred_Prob)
plot.roc(roc_curve, col = "Red", main = "ROC Curve")
auc_value <- auc(roc_curve)



