library(caret)
library(dplyr)
library(tidyverse)
library(scales)
library(pROC)

#preprocess----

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
  x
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

train_control <- trainControl(method = "cv", number = 5)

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
  mutate(across(all_of(outlier_cols), ~ cap_outliers(.x, .x[index])))

df$target_disease <- as.numeric(df$target_disease) 

dummy_cols <- model.matrix(target_disease ~ . - target_disease, data = df) %>% 
  as.data.frame() %>%
  select(-1)

df_encoded <- cbind(dummy_cols, target = df$target_disease)
df_encoded$target <- factor(df_encoded$target, levels = c(0, 1), labels = c("Healthy", "Sick"))

train_val_data <- df_encoded[index, ]
final_test_data <- df_encoded[-index, ]

#logistic model----

model_1 <- glm(target ~ ., data = train_val_data, family = binomial)
summary(model_1)

model1_backward <- step(model_1, direction = "backward", trace = 0) 
summary(model1_backward)

final_formula <- formula(model1_backward)

logistic_model_optimized <- train(final_formula, 
                                  data = train_val_data, 
                                  method = "glm",
                                  family = binomial,
                                  preProcess = c("center", "scale"), 
                                  trControl = train_control)
print(logistic_model_optimized$results)

#Interactions----

final_formula_base <- final_formula

logistic_model_interaction <- train(update(final_formula_base, . ~ . + oldpeak:slopeflat), 
                                    data = train_val_data, method = "glm", family = binomial,
                                    preProcess = c("center", "scale"), trControl = train_control)
print(logistic_model_interaction$results)

logistic_model_interaction_2 <- train(update(final_formula_base, . ~ . + cpasymptomatic:`thalreversable defect`), 
                                      data = train_val_data, method = "glm", family = binomial,
                                      preProcess = c("center", "scale"), trControl = train_control)
print(logistic_model_interaction_2$results)

logistic_model_interaction_3 <- train(update(final_formula_base, . ~ . + ca:`thalreversable defect`), 
                                      data = train_val_data, method = "glm", family = binomial,
                                      preProcess = c("center", "scale"), trControl = train_control)
print(logistic_model_interaction_3$results)

logistic_model_interaction_4 <- train(update(final_formula_base, . ~ . + age*sexmale), 
                                      data = train_val_data, method = "glm", family = binomial,
                                      preProcess = c("center", "scale"), trControl = train_control)
print(logistic_model_interaction_4$results)

final_formula_with_age_sex <- target ~ sexmale + cpasymptomatic + trestbps + chol + 
  thalach + oldpeak + slopeflat + ca + `thalreversable defect` + age*sexmale

logistic_model_interaction_5 <- train(update(final_formula_with_age_sex, . ~ . + cpasymptomatic:ca), 
                                      data = train_val_data, method = "glm", family = binomial,
                                      preProcess = c("center", "scale"), trControl = train_control)
print(logistic_model_interaction_5$results)

logistic_model_interaction_6 <- train(update(final_formula_with_age_sex, . ~ . + trestbps:chol), 
                                      data = train_val_data, method = "glm", family = binomial,
                                      preProcess = c("center", "scale"), trControl = train_control)
print(logistic_model_interaction_6$results)

#Optimal Threshold for model1_backward----

probabilities_m1_train <- predict(logistic_model_optimized, newdata = train_val_data, type = "prob")$Sick
roc_obj_m1 <- roc(train_val_data$target, probabilities_m1_train, levels = levels(train_val_data$target), quiet = TRUE)

best_threshold_youden <- as.numeric(coords(roc_obj_m1, "best", ret = "threshold", best.method = "youden"))[1]

predicted_classes_train_m1 <- factor(ifelse(probabilities_m1_train >= best_threshold_youden, "Sick", "Healthy"),
                                     levels = levels(train_val_data$target))

train_confusion_matrix_m1 <- confusionMatrix(predicted_classes_train_m1, train_val_data$target, positive = "Sick")
print(train_confusion_matrix_m1)

#Optimal Threshold for model4----

probabilities_model4_train <- predict(logistic_model_interaction_4, newdata = train_val_data, type = "prob")$Sick
roc_curve_model4 <- roc(train_val_data$target, probabilities_model4_train, levels = levels(train_val_data$target), quiet = TRUE)

optimal_threshold_m4 <- as.numeric(coords(roc_curve_model4, "best", ret = "threshold", best.method = "youden"))[1]

predicted_classes_train_m4 <- factor(ifelse(probabilities_model4_train >= optimal_threshold_m4, "Sick", "Healthy"), 
                                     levels = levels(train_val_data$target))

train_confusion_matrix_m4 <- confusionMatrix(predicted_classes_train_m4, train_val_data$target, positive = "Sick")
print(train_confusion_matrix_m4)

#Test Data Predictions----

probabilities_model1_test <- predict(logistic_model_optimized, newdata = final_test_data, type = "prob")$Sick
probabilities_model4_test <- predict(logistic_model_interaction_4, newdata = final_test_data, type = "prob")$Sick

#Confusion Matrices (ROC based)
predicted_classes_m1_roc <- factor(ifelse(probabilities_model1_test >= best_threshold_youden, "Sick", "Healthy"), levels = levels(final_test_data$target))
final_confusion_matrix_model1 <- confusionMatrix(predicted_classes_m1_roc, final_test_data$target, positive = "Sick")

predicted_classes_m4_roc <- factor(ifelse(probabilities_model4_test >= optimal_threshold_m4, "Sick", "Healthy"), levels = levels(final_test_data$target))
final_confusion_matrix_4 <- confusionMatrix(predicted_classes_m4_roc, final_test_data$target, positive = "Sick")

#Accuracy function----

get_best_accuracy_threshold <- function(probabilities, actual_class) {
  thresholds <- seq(0, 1, by = 0.01)
  accuracies <- sapply(thresholds, function(thr){
    predicted <- factor(ifelse(probabilities >= thr, "Sick", "Healthy"), levels = levels(actual_class))
    mean(predicted == actual_class)
  })
  thresholds[which.max(accuracies)]
}

best_thr_acc_m1 <- get_best_accuracy_threshold(probabilities_m1_train, train_val_data$target)
predicted_test_m1_acc <- factor(ifelse(probabilities_model1_test >= best_thr_acc_m1, "Sick", "Healthy"), levels = levels(final_test_data$target))
conf_matrix_test_model1_acc <- confusionMatrix(predicted_test_m1_acc, final_test_data$target, positive = "Sick")

best_thr_acc_m4 <- get_best_accuracy_threshold(probabilities_model4_train, train_val_data$target)
predicted_test_m4_acc <- factor(ifelse(probabilities_model4_test >= best_thr_acc_m4, "Sick", "Healthy"), levels = levels(final_test_data$target))
conf_matrix_test_model4_acc <- confusionMatrix(predicted_test_m4_acc, final_test_data$target, positive = "Sick")

#AUC Calculation----

auc_m1 <- as.numeric(auc(roc(final_test_data$target, probabilities_model1_test, levels = levels(final_test_data$target), quiet = TRUE)))
auc_m4 <- as.numeric(auc(roc(final_test_data$target, probabilities_model4_test, levels = levels(final_test_data$target), quiet = TRUE)))

auc_values <- list(
  "Model1_Backward_ROC" = auc_m1,
  "Model4_ROC" = auc_m4,
  "Model1_Backward_Accuracy" = auc_m1,
  "Model4_Accuracy" = auc_m4
)

#Compare Table----

conf_matrices <- list(
  "Model1_Backward_ROC" = final_confusion_matrix_model1,
  "Model4_ROC" = final_confusion_matrix_4,
  "Model1_Backward_Accuracy" = conf_matrix_test_model1_acc,
  "Model4_Accuracy" = conf_matrix_test_model4_acc
)

compare_table <- bind_rows(
  lapply(names(conf_matrices), function(name) {
    cm = conf_matrices[[name]]
    data.frame(
      Model = name,
      Accuracy = round(cm$overall['Accuracy'], 3),
      AUC = round(auc_values[[name]], 3),
      Kappa = round(cm$overall['Kappa'], 3),
      Sensitivity = round(cm$byClass['Sensitivity'], 3),
      Specificity = round(cm$byClass['Specificity'], 3)
    )
  })
)


print(compare_table)