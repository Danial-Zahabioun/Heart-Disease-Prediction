library(tidyverse)
library(caret)
library(class)
library(pROC)


get_mode <- function(v) {
  uniqv <- unique(na.omit(v))
  uniqv[which.max(tabulate(match(v, uniqv)))]
}

cap_outliers <- function(x, ref) {
  Q1 <- quantile(ref, 0.25)
  Q3 <- quantile(ref, 0.75)
  IQR_val <- Q3 - Q1
  lower_bound <- Q1 - 3 * IQR_val 
  upper_bound <- Q3 + 3 * IQR_val
  
  x[x < lower_bound] <- lower_bound
  x[x > upper_bound] <- upper_bound
  return(x)
}


df <- read.csv("processed.cleveland.data", header = FALSE, sep = ",")
colnames(df) <- c("age", "sex", "cp", "trestbps", "chol", "fbs",
                  "restecg", "thalach", "exang", "oldpeak",
                  "slope", "ca", "thal", "num")


df[df == "?"] <- NA
df$ca <- as.numeric(df$ca)
df$thal <- as.numeric(df$thal)

set.seed(42)
index <- createDataPartition(factor(df$num > 0), p = 0.75, list = FALSE)

median_ca <- median(df$ca[index], na.rm = TRUE)
df$ca <- replace_na(df$ca, median_ca)

mode_thal <- get_mode(df$thal[index])
df$thal <- replace_na(df$thal, mode_thal)


df <- df %>%
  mutate(
    sex = factor(sex, levels = c(0, 1), labels = c("female", "male")),
    cp = factor(cp, levels = c(1, 2, 3, 4), 
                labels = c("typical angina", "atypical angina", "non-anginal pain", "asymptomatic")),
    fbs = factor(fbs, levels = c(0, 1), labels = c("< 120 mg/dl", "> 120 mg/dl")),
    restecg = factor(restecg, levels = c(0, 1, 2), 
                     labels = c("normal", "ST-T wave abnormality", "left ventricular hypertrophy")),
    exang = factor(exang, levels = c(0, 1), labels = c("no angina", "angina induced")),
    slope = factor(slope, levels = c(1, 2, 3), labels = c("upsloping", "flat", "downsloping")),
    thal = factor(thal, levels = c(3, 6, 7), labels = c("normal", "fixed defect", "reversable defect"))
  )


df <- df %>%
  mutate(
    target_disease = if_else(num > 0, 1, 0)
  ) %>%
  select(-num)

outlier_cols <- c("trestbps", "chol", "thalach", "oldpeak")
df <- df %>%
  mutate(across(all_of(outlier_cols),
                ~ cap_outliers(.x, .x[index])))

df$target_disease <- as.numeric(df$target_disease) 

dummy_cols <- model.matrix(target_disease ~ . - target_disease, data = df) %>% 
  as.data.frame() %>%
  select(-1)

df_encoded <- cbind(dummy_cols, target = df$target_disease)

df_encoded$target <- factor(df_encoded$target, levels = c(0, 1), labels = c("Healthy", "Sick"))

train_val_data <- df_encoded[index, ]
final_test_data <- df_encoded[-index, ]



train_control <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)


k_grid <- data.frame(k = seq(3, 81, 2))

set.seed(42)
knn_model <- train(
  target ~ .,
  data = train_val_data,
  method = "knn",
  metric = "ROC",
  trControl = train_control,
  preProcess = c("center", "scale"),
  tuneGrid = k_grid
)

print(knn_model)
best_k <- knn_model$bestTune$k
cat("Best k selected:", best_k, "\n")




test_pred_class <- predict(knn_model, newdata = final_test_data)
test_pred_prob  <- predict(knn_model, newdata = final_test_data, type = "prob")


cm <- confusionMatrix(test_pred_class, final_test_data$target, positive = "Sick")
print(cm)



probs_sick <- test_pred_prob$Sick


roc_knn <- roc(final_test_data$target, probs_sick,
               levels = c("Healthy", "Sick"),
               direction = "<")

cat("KNN Test AUC:", auc(roc_knn), "\n")


plot(roc_knn, 
     main = paste("KNN ROC Curve (Best k =", best_k, ")"), 
     col = "darkgreen", 
     lwd = 3, 
     print.auc = TRUE) 
