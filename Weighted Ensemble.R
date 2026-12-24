library(tidyverse)
library(pROC)
library(randomForest)
library(caret)
library(xgboost)

cap_fit <- function(x) {
  Q1 <- quantile(x, 0.25, na.rm = TRUE)
  Q3 <- quantile(x, 0.75, na.rm = TRUE)
  IQR_val <- Q3 - Q1
  list(lower = Q1 - 3 * IQR_val, upper = Q3 + 3 * IQR_val)
}
cap_apply <- function(x, b) {
  x[x < b$lower] <- b$lower
  x[x > b$upper] <- b$upper
  x
}

url <- "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
df <- read.csv(url, header = FALSE, sep = ",")
colnames(df) <- c("age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", 
                  "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num")

df[df == "?"] <- NA
df$ca <- as.numeric(as.character(df$ca))
df$thal <- as.numeric(as.character(df$thal))

df <- df %>%
  mutate(target = factor(if_else(num > 0, "Sick", "Healthy"), levels = c("Healthy", "Sick"))) %>%
  select(-num)

set.seed(42)
idx <- createDataPartition(df$target, p = 0.75, list = FALSE)
train <- df[idx, ]
test <- df[-idx, ]
fit_ensemble <- function(train, test, rounds = NULL, valid_y = NULL) {

med_ca <- median(train$ca, na.rm = TRUE)
mode_thal <- as.numeric(names(sort(table(train$thal), decreasing = TRUE))[1])

train$ca[is.na(train$ca)] <- med_ca
test$ca[is.na(test$ca)]   <- med_ca
train$thal[is.na(train$thal)] <- mode_thal
test$thal[is.na(test$thal)]   <- mode_thal

outlier_cols <- c("trestbps", "chol", "thalach", "oldpeak")
for (cn in outlier_cols) {
  b <- cap_fit(train[[cn]])
  train[[cn]] <- cap_apply(train[[cn]], b)
  test[[cn]]  <- cap_apply(test[[cn]],  b)
}

to_factor <- c("sex", "cp", "fbs", "restecg", "exang", "slope", "thal")

train[to_factor] <- lapply(train[to_factor], factor)

for (cn in to_factor) {
  test[[cn]] <- factor(test[[cn]],
                       levels = levels(train[[cn]]))
}

stopifnot(!anyNA(test[to_factor]))

vars <- setdiff(names(train), "target")

ohe <- dummyVars(~ ., data = train[vars], fullRank = TRUE)

train_x <- predict(ohe, newdata = train[vars])
test_x  <- predict(ohe, newdata = test[vars])

colnames(train_x) <- make.names(colnames(train_x))
colnames(test_x)  <- make.names(colnames(test_x))

train_y <- as.numeric(train$target) - 1
pos_weight <- sum(train_y == 0) / sum(train_y == 1)
dtrain <- xgb.DMatrix(train_x, label = train_y)

# XGBoost
params <- list(objective = "binary:logistic", eta = 0.05, max_depth = 3,
               scale_pos_weight = pos_weight, eval_metric = "auc", nthread = 1)
set.seed(42)
if (is.null(rounds)) {
  valid <- xgb.DMatrix(test_x, label = as.integer(valid_y == "Sick"))
  probe <- xgb.train(
    params = params, data = dtrain, nrounds = 1000,
    evals = list(valid = valid), early_stopping_rounds = 50,
    maximize = TRUE, verbose = 0
  )
  return(which.max(attr(probe, "evaluation_log")$valid_auc))
}

xgb_mod <- xgb.train(params = params, data = dtrain,
                     nrounds = rounds, verbose = 0)


# Random Forest
set.seed(42)
rf_mod <- randomForest(x = train_x, y = train$target, ntree = 1000)

# Logistic Regression
log_mod <- glm(target ~ ., data = as.data.frame(train_x) %>% mutate(target = train$target), 
               family = "binomial")

# (Ensemble) ----
p_xgb <- predict(xgb_mod, test_x)
p_rf  <- predict(rf_mod, test_x, type = "prob")[, "Sick"]
p_log <- predict(log_mod, as.data.frame(test_x), type = "response")

f_probs <- (0.45 * p_xgb + 0.30 * p_rf + 0.25 * p_log)

list(p_xgb = p_xgb, p_rf = p_rf, p_log = p_log, f_probs = f_probs)
}

predict_ensemble <- function(train, newdata) {
  set.seed(42)
  i <- createDataPartition(train$target, p = 0.80, list = FALSE)
  vars <- setdiff(names(train), "target")
  rounds <- fit_ensemble(train[i, ], train[-i, vars],
                         valid_y = train$target[-i])
  fit_ensemble(train, newdata[vars], rounds = rounds)
}

set.seed(42)
folds <- createFolds(train$target, k = 5)
oof <- rep(NA_real_, nrow(train))
for (i in folds) {
  oof[i] <- predict_ensemble(train[-i, ], train[i, ])$f_probs
}
stopifnot(!anyNA(oof))

roc_oof <- roc(train$target, oof,
               levels = c("Healthy", "Sick"),
               direction = "<",
               quiet = TRUE)

thr <- coords(roc_oof, "best",
              best.method = "youden",
              ret = "threshold",
              transpose = FALSE)$threshold[1]
pred <- predict_ensemble(train, test[setdiff(names(test), "target")])
f_probs <- pred$f_probs
get_roc <- function(p) {
  pROC::roc(test$target, p, levels = c("Healthy", "Sick"),
            direction = "<", quiet = TRUE)
}
roc_ens <- get_roc(f_probs)

f_preds <- factor(ifelse(f_probs >= thr, "Sick", "Healthy"), levels = c("Healthy", "Sick"))

print(confusionMatrix(f_preds, test$target, positive = "Sick"))

plot(roc_ens, col = "black", lwd = 4, main = "Weighted Ensemble ROC Curve")
lines(get_roc(pred$p_xgb), col = "purple", lty = 2)
lines(get_roc(pred$p_rf), col = "green", lty = 2)
lines(get_roc(pred$p_log), col = "red", lty = 2)
legend("bottomright", legend = c("Ensemble", "XGBoost", "RF", "LogReg"), 
       col = c("black", "purple", "green", "red"), lwd = c(4, 1, 1, 1), lty = c(1, 2, 2, 2))

print(paste("Final Ensemble AUC:", round(roc_ens$auc, 4)))