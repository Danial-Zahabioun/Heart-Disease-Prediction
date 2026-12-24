library(pROC)
library(randomForest)
library(caret)
library(vip)
library(tidyr)
library(dplyr)

get_mode <- function(x) {
  observed <- na.omit(x)
  
  if (length(observed) == 0) {
    stop("Cannot calculate mode: all values are missing.")
  }
  
  values <- unique(observed)
  values[which.max(tabulate(match(observed, values)))]
}

get_cap_bounds <- function(x) {
  q1 <- quantile(x, 0.25, na.rm = TRUE, names = FALSE)
  q3 <- quantile(x, 0.75, na.rm = TRUE, names = FALSE)
  iqr_value <- q3 - q1
  
  c(
    lower = q1 - 3 * iqr_value,
    upper = q3 + 3 * iqr_value
  )
}

apply_cap <- function(x, bounds) {
  pmin(
    pmax(x, unname(bounds["lower"])),
    unname(bounds["upper"])
  )
}

df <- read.csv(
  "processed.cleveland.data",
  header = FALSE,
  sep = ",",
  na.strings = "?"
)

colnames(df) <- c(
  "age", "sex", "cp", "trestbps", "chol", "fbs",
  "restecg", "thalach", "exang", "oldpeak",
  "slope", "ca", "thal", "num"
)

df$ca <- as.numeric(df$ca)
df$thal <- as.numeric(df$thal)

df <- df %>%
  mutate(
    target = factor(
      if_else(num > 0, 1, 0),
      levels = c(0, 1),
      labels = c("Healthy", "Sick")
    )
  ) %>%
  select(-num)

set.seed(42)

index <- createDataPartition(
  df$target,
  p = 0.75,
  list = FALSE
)

train <- df[index, ]
test <- df[-index, ]

median_ca <- median(train$ca, na.rm = TRUE)
mode_thal <- get_mode(train$thal)

train <- train %>%
  mutate(
    ca = replace_na(ca, median_ca),
    thal = replace_na(thal, mode_thal)
  )

test <- test %>%
  mutate(
    ca = replace_na(ca, median_ca),
    thal = replace_na(thal, mode_thal)
  )

outlier_cols <- c("trestbps", "chol", "thalach", "oldpeak")

cap_bounds <- lapply(
  train[outlier_cols],
  get_cap_bounds
)

for (column in outlier_cols) {
  train[[column]] <-
    apply_cap(train[[column]], cap_bounds[[column]])
  
  test[[column]] <-
    apply_cap(test[[column]], cap_bounds[[column]])
}

convert_factors <- function(data) {
  data %>%
    mutate(
      sex = factor(
        sex,
        levels = c(0, 1),
        labels = c("female", "male")
      ),
      cp = factor(
        cp,
        levels = c(1, 2, 3, 4),
        labels = c(
          "typical angina",
          "atypical angina",
          "non-anginal pain",
          "asymptomatic"
        )
      ),
      fbs = factor(
        fbs,
        levels = c(0, 1),
        labels = c("<= 120 mg/dl", "> 120 mg/dl")
      ),
      restecg = factor(
        restecg,
        levels = c(0, 1, 2),
        labels = c(
          "normal",
          "ST-T wave abnormality",
          "left ventricular hypertrophy"
        )
      ),
      exang = factor(
        exang,
        levels = c(0, 1),
        labels = c("no angina", "angina induced")
      ),
      slope = factor(
        slope,
        levels = c(1, 2, 3),
        labels = c("upsloping", "flat", "downsloping")
      ),
      thal = factor(
        thal,
        levels = c(3, 6, 7),
        labels = c("normal", "fixed defect", "reversable defect")
      )
    )
}

train <- convert_factors(train)
test <- convert_factors(test)


dummy_encoder <- dummyVars(
  target ~ .,
  data = train,
  fullRank = TRUE
)

train_predictors <- predict(
  dummy_encoder,
  newdata = train
) %>%
  as.data.frame()

test_predictors <- predict(
  dummy_encoder,
  newdata = test
) %>%
  as.data.frame()

train_data<- train_predictors %>%
  mutate(target = train$target)

test_data <- test_predictors %>%
  mutate(target = test$target)

#Accuracy optimization ----

cv_control_acc <- trainControl(
  method = "cv", 
  number = 5, 
  classProbs = TRUE, 
  savePredictions = "final"
)

set.seed(42)
RF_model<- train(
  target ~ ., 
  data = train_data, 
  method = "rf", 
  trControl = cv_control_acc, 
  tuneGrid = expand.grid(mtry = c(2, 4, 6, 8, 10)),
  metric = "Accuracy", 
  ntree = 1000,
  importance = TRUE
)

best_mtry <- RF_model$bestTune$mtry
cv_probs <- RF_model$pred %>%
  filter(mtry == best_mtry)

thresholds <- seq(0.1, 0.9, by = 0.01)
acc_values <- sapply(thresholds, function(t) {
  preds <- ifelse(cv_probs$Sick >= t, "Sick", "Healthy")
  mean(preds == cv_probs$obs)
})
best_threshold <- thresholds[which.max(acc_values)]

cv_preds_optimal <- factor(
  ifelse(cv_probs$Sick >= best_threshold, "Sick", "Healthy"), 
  levels = c("Healthy", "Sick")
)

cat("\n--- [RESULTS ON CROSS-VALIDATION] ---\n")
cat("Best mtry (Optimized by Accuracy):", best_mtry, "\n")
cat("Optimal Threshold for Max Accuracy:", best_threshold, "\n")
print(confusionMatrix(cv_preds_optimal, cv_probs$obs, positive = "Sick"))


test_probs <- predict(RF_model, newdata = test_data, type = "prob")

test_preds_optimal <- factor(
  ifelse(test_probs$Sick >= best_threshold, "Sick", "Healthy"), 
  levels = c("Healthy", "Sick")
)

cat("\n--- [FINAL RESULTS ON TEST DATA] ---\n")
test_stats <- confusionMatrix(test_preds_optimal, test_data$target, positive = "Sick")
print(test_stats)


p1 <- vip(RF_model$finalModel, num_features = 10, geom = "point") + 
  theme_minimal() + 
  ggtitle("Top 10 Predictors (Accuracy Optimized)")

roc_test <- pROC::roc(
  response = test_data$target,
  predictor = test_probs[["Sick"]],
  levels = c("Healthy", "Sick"),
  direction = "<",
  quiet = TRUE
)

plot(roc_test, col = "darkgreen", lwd = 2, main = paste("Test Set ROC (AUC =", round(auc(roc_test), 3), ")"))
print(p1)
