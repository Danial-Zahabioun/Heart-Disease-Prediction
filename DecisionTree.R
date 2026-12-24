library(caret)
library(dplyr)
library(tidyr)
library(pROC)
library(rpart)
library(rpart.plot)

# preprocess----

# --- Helper functions ---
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
  c(lower = q1 - 3 * iqr_value, upper = q3 + 3 * iqr_value)
}

apply_cap <- function(x, bounds) {
  pmin(pmax(x, bounds["lower"]), bounds["upper"])
}

# 1. Load data
# Keep processed.cleveland.data in the working directory.
df <- read.csv(
  "processed.cleveland.data",
  header = FALSE,
  sep = ",",
  na.strings = "?",
  stringsAsFactors = FALSE
)

if (ncol(df) != 14) {
  stop("The input file must contain exactly 14 columns.")
}

colnames(df) <- c(
  "age", "sex", "cp", "trestbps", "chol", "fbs",
  "restecg", "thalach", "exang", "oldpeak",
  "slope", "ca", "thal", "num"
)

# Explicit numeric conversion.  Some Cleveland files contain spaces or are
# imported as character columns, so convert every numeric field explicitly.
numeric_cols <- c(
  "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
  "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"
)
df[numeric_cols] <- lapply(df[numeric_cols], function(x) {
  as.numeric(trimws(as.character(x)))
})

na_counts <- vapply(df[numeric_cols], function(x) sum(is.na(x)), integer(1))
print(na_counts[na_counts > 0])

expected_missing <- c("ca", "thal")
unexpected_missing <- setdiff(
  names(na_counts[na_counts > 0]),
  expected_missing
)
if (length(unexpected_missing) > 0) {
  stop(
    "Unexpected missing/non-numeric values in: ",
    paste(unexpected_missing, collapse = ", "),
    ". Check the data file."
  )
}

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
index <- createDataPartition(df$target, p = 0.75, list = FALSE)
train_val_raw <- df[index, , drop = FALSE]
final_test_raw <- df[-index, , drop = FALSE]
prepare_pair <- function(train_val_raw, final_test_raw) {

median_ca <- median(train_val_raw$ca, na.rm = TRUE)
mode_thal <- get_mode(train_val_raw$thal)

train_val_raw <- train_val_raw %>%
  mutate(
    ca = replace_na(ca, median_ca),
    thal = replace_na(thal, mode_thal)
  )

final_test_raw <- final_test_raw %>%
  mutate(
    ca = replace_na(ca, median_ca),
    thal = replace_na(thal, mode_thal)
  )

outlier_cols <- c("trestbps", "chol", "thalach", "oldpeak")
cap_bounds <- lapply(train_val_raw[outlier_cols], get_cap_bounds)

for (column in outlier_cols) {
  train_val_raw[[column]] <- apply_cap(
    train_val_raw[[column]], cap_bounds[[column]]
  )
  final_test_raw[[column]] <- apply_cap(
    final_test_raw[[column]], cap_bounds[[column]]
  )
}

convert_factors <- function(data) {
  data %>%
    mutate(
      sex = factor(sex, levels = c(0, 1), labels = c("female", "male")),
      cp = factor(cp, levels = c(1, 2, 3, 4), labels = c(
        "typical angina", "atypical angina", "non-anginal pain", "asymptomatic"
      )),
      fbs = factor(fbs, levels = c(0, 1), labels = c(
        "<= 120 mg/dl", "> 120 mg/dl"
      )),
      restecg = factor(restecg, levels = c(0, 1, 2), labels = c(
        "normal", "ST-T wave abnormality", "left ventricular hypertrophy"
      )),
      exang = factor(exang, levels = c(0, 1), labels = c(
        "no angina", "angina induced"
      )),
      slope = factor(slope, levels = c(1, 2, 3), labels = c(
        "upsloping", "flat", "downsloping"
      )),
      thal = factor(thal, levels = c(3, 6, 7), labels = c(
        "normal", "fixed defect", "reversible defect"
      ))
    )
}

train_val_raw <- convert_factors(train_val_raw)
final_test_raw <- convert_factors(final_test_raw)

# 7. Prepare model data
train_val_data <- train_val_raw %>%
  mutate(target = factor(target, levels = c("Healthy", "Sick")))

final_test_data <- final_test_raw %>%
  mutate(target = factor(target, levels = c("Healthy", "Sick")))

if (anyNA(train_val_data) || anyNA(final_test_data)) {
  bad_train <- names(which(vapply(train_val_data, function(x) anyNA(x), logical(1))))
  bad_test <- names(which(vapply(final_test_data, function(x) anyNA(x), logical(1))))
  stop(
    "NA values remain after preprocessing. Train columns: ",
    paste(bad_train, collapse = ", "),
    "; test columns: ", paste(bad_test, collapse = ", ")
  )
}
list(fit = train_val_data, assessment = final_test_data)
}

final_pair <- prepare_pair(train_val_raw, final_test_raw)

train_val_data <- final_pair$fit
final_test_data <- final_pair$assessment
set.seed(42)
fold_index <- createFolds(train_val_raw$target, k = 5, returnTrain = TRUE)
train_control <- trainControl(method = "none", classProbs = TRUE)

manual_grid <- expand.grid(cp = c(0.001, 0.005, 0.01, 0.02))

fit_tree <- function(data, cp_value) {
  caret::train(
    x = dplyr::select(data, -target),
    y = data$target,
    method = "rpart",
    trControl = train_control,
    tuneGrid = data.frame(cp = cp_value)
  )
}

oof <- matrix(NA_real_, nrow(train_val_raw), nrow(manual_grid))
for (i in fold_index) {
  fold <- prepare_pair(train_val_raw[i, ], train_val_raw[-i, ])
  x_valid <- dplyr::select(fold$assessment, -target)
  for (j in seq_len(nrow(manual_grid))) {
    model <- fit_tree(fold$fit, manual_grid$cp[j])
    oof[-i, j] <- round(predict(model, newdata = x_valid, type = "prob")$Sick, 12)
  }
}
stopifnot(all(is.finite(oof)))

observed <- train_val_raw$target
cv_rocs <- lapply(seq_len(ncol(oof)), function(j) {
  pROC::roc(observed, oof[, j], levels = c("Healthy", "Sick"),
            direction = "<", quiet = TRUE)
})

closest_half <- function(x) x[which.min(abs(x - 0.5))]
accuracy_results <- do.call(rbind, lapply(seq_len(ncol(oof)), function(j) {
  cuts <- cv_rocs[[j]]$thresholds
  accuracy <- vapply(cuts, function(threshold) {
    mean((oof[, j] >= threshold) == (observed == "Sick"))
  }, numeric(1))
  data.frame(
    cp = manual_grid$cp[j],
    threshold = closest_half(cuts[accuracy == max(accuracy)]),
    accuracy = max(accuracy)
  )
}))
roc_values <- vapply(cv_rocs, function(r) as.numeric(pROC::auc(r)), numeric(1))
print(data.frame(accuracy_results, OOF_AUC = roc_values))

best_index <- order(-accuracy_results$accuracy, -manual_grid$cp)[1]
optimal_threshold_accuracy <- accuracy_results$threshold[best_index]

roc_index <- order(-roc_values, -manual_grid$cp)[1]
best_coords <- pROC::coords(cv_rocs[[roc_index]], x = "best",
                            best.method = "youden", ret = "threshold",
                            transpose = FALSE)
optimal_threshold_roc <- closest_half(best_coords$threshold)

final_pair <- prepare_pair(train_val_raw, final_test_raw)
train_val_data <- final_pair$fit
final_test_data <- final_pair$assessment
best_model_accuracy <- fit_tree(train_val_data, manual_grid$cp[best_index])
best_model_roc <- fit_tree(train_val_data, manual_grid$cp[roc_index])

print(levels(train_val_data$target))
print(table(train_val_data$target))
print(table(final_test_data$target))

png("optimized_decision_tree_accuracy.png", width = 1000, height = 800)
prp(
  best_model_accuracy$finalModel,
  type = 4,
  extra = 106,
  fallen.leaves = TRUE,
  box.palette = "RdBu",
  shadow.col = "gray",
  branch = 1,
  main = paste0(
    "Decision Tree Selected by Accuracy (CP = ",
    round(best_model_accuracy$bestTune$cp, 5), ")"
  )
)
dev.off()

png("optimized_decision_tree_roc.png", width = 1000, height = 800)
prp(
  best_model_roc$finalModel,
  type = 4,
  extra = 109,
  fallen.leaves = TRUE,
  box.palette = "RdBu",
  shadow.col = "gray",
  branch = 1,
  main = paste0(
    "Decision Tree Selected by ROC (CP = ",
    round(best_model_roc$bestTune$cp, 5), ")"
  )
)
dev.off()

# testing----

score_model <- function(model, threshold) {
  probabilities <- round(
    predict(model, newdata = final_test_data,
            type = "prob")$Sick,
    12
  )
  predictions <- factor(
    ifelse(probabilities >= threshold, "Sick", "Healthy"),
    levels = c("Healthy", "Sick")
  )
  
  confusion <- confusionMatrix(
    predictions,
    final_test_data$target,
    positive = "Sick"
  )
  
  roc_test <- roc(
    final_test_data$target,
    probabilities,
    levels = c("Healthy", "Sick"),
    direction = "<",
    quiet = TRUE
  )
  
  list(
    probabilities = probabilities,
    predictions = predictions,
    confusion = confusion,
    roc = roc_test
  )
}

results_accuracy <- score_model(best_model_accuracy, optimal_threshold_accuracy)
results_roc <- score_model(best_model_roc, optimal_threshold_roc)

# print results----

cat("Optimal threshold based on CV Accuracy:",
    round(optimal_threshold_accuracy, 4), "\n")
cat("Optimal threshold based on CV ROC:",
    round(optimal_threshold_roc, 4), "\n\n")

cat("Best model selected by Accuracy:\n")
print(best_model_accuracy$bestTune)

cat("\nBest model selected by ROC:\n")
print(best_model_roc$bestTune)

performance <- rbind(
  data.frame(
    Model = "Selected by Accuracy",
    Threshold = optimal_threshold_accuracy,
    AUC = as.numeric(auc(results_accuracy$roc)),
    Accuracy = unname(results_accuracy$confusion$overall["Accuracy"]),
    Kappa = unname(results_accuracy$confusion$overall["Kappa"]),
    Sensitivity = unname(results_accuracy$confusion$byClass["Sensitivity"]),
    Specificity = unname(results_accuracy$confusion$byClass["Specificity"])
  ),
  data.frame(
    Model = "Selected by ROC",
    Threshold = optimal_threshold_roc,
    AUC = as.numeric(auc(results_roc$roc)),
    Accuracy = unname(results_roc$confusion$overall["Accuracy"]),
    Kappa = unname(results_roc$confusion$overall["Kappa"]),
    Sensitivity = unname(results_roc$confusion$byClass["Sensitivity"]),
    Specificity = unname(results_roc$confusion$byClass["Specificity"])
  )
)

print(performance)

cat("\nConfusion matrix for model selected by Accuracy:\n")
print(results_accuracy$confusion$table)

cat("\nConfusion matrix for model selected by ROC:\n")
print(results_roc$confusion$table)

# ROC curves----

plot(
  results_accuracy$roc,
  main = "Test ROC Curves",
  col = "#2196F3",
  lwd = 3
)
lines(results_roc$roc, col = "#E53935", lwd = 3)
legend(
  "bottomright",
  legend = c("Selected by Accuracy", "Selected by ROC"),
  col = c("#2196F3", "#E53935"),
  lwd = 3
)
