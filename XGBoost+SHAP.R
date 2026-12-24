library(tidyverse)
library(xgboost)
library(caret)
library(pROC)
library(ggplot2)
library(scales)
library(SHAPforxgboost)

# helpers -------------------------------------------------------------
get_mode <- function(v) {
  uniqv <- unique(na.omit(v))
  uniqv[which.max(tabulate(match(v, uniqv)))]
}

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

fix_factors <- function(df) {
  df %>%
    mutate(
      sex = factor(sex, levels = c(0, 1), labels = c("female", "male")),
      cp = factor(cp, levels = c(1, 2, 3, 4),
                  labels = c("typical angina", "atypical angina", "non-anginal pain", "asymptomatic")),
      fbs = factor(fbs, levels = c(0, 1), labels = c("<= 120 mg/dl", "> 120 mg/dl")),
      restecg = factor(restecg, levels = c(0, 1, 2),
                       labels = c("normal", "ST-T wave abnormality", "left ventricular hypertrophy")),
      exang = factor(exang, levels = c(0, 1), labels = c("no angina", "angina induced")),
      slope = factor(slope, levels = c(1, 2, 3), labels = c("upsloping", "flat", "downsloping")),
      thal = factor(thal, levels = c(3, 6, 7), labels = c("normal", "fixed defect", "reversible defect"))
    )
}

align_to <- function(X, ref_cols) {
  miss <- setdiff(ref_cols, colnames(X))
  extra <- setdiff(colnames(X), ref_cols)
  if (length(miss) > 0) X <- cbind(X, matrix(0, nrow(X), length(miss), dimnames = list(NULL, miss)))
  if (length(extra) > 0) X <- X[, setdiff(colnames(X), extra), drop = FALSE]
  X[, ref_cols, drop = FALSE]
}

# data ----------------------------------------------------------------
df <- read.csv("processed.cleveland.data", header = FALSE, sep = ",")
colnames(df) <- c("age", "sex", "cp", "trestbps", "chol", "fbs",
                  "restecg", "thalach", "exang", "oldpeak",
                  "slope", "ca", "thal", "num")

df[df == "?"] <- NA
df$ca   <- as.numeric(df$ca)
df$thal <- as.numeric(df$thal)

df <- df %>%
  mutate(target = if_else(num > 0, 1L, 0L)) %>%
  select(-num)

# split ---------------------------------------------------------------
set.seed(42)
idx_train <- as.vector(
  createDataPartition(factor(df$target), p = 0.75, list = FALSE)
)
idx_test <- setdiff(seq_len(nrow(df)), idx_train)

train_df <- df[idx_train, , drop = FALSE]
test_df  <- df[idx_test,  , drop = FALSE]

# preprocessing ----
prepare_pair <- function(train_df, test_df) {
  median_ca <- median(train_df$ca, na.rm = TRUE)
  thal_mode <- get_mode(train_df$thal)
  
  train_df$ca   <- replace_na(train_df$ca, median_ca)
  test_df$ca    <- replace_na(test_df$ca, median_ca)
  train_df$thal <- replace_na(train_df$thal, thal_mode)
  test_df$thal  <- replace_na(test_df$thal, thal_mode)
  
  train_df <- fix_factors(train_df)
  test_df  <- fix_factors(test_df)
  
  outlier_cols <- c("trestbps", "chol", "thalach", "oldpeak")
  bounds <- setNames(lapply(outlier_cols, \(cn) cap_fit(train_df[[cn]])), outlier_cols)
  
  for (cn in outlier_cols) {
    train_df[[cn]] <- cap_apply(train_df[[cn]], bounds[[cn]])
    test_df[[cn]]  <- cap_apply(test_df[[cn]], bounds[[cn]])
  }
  
  X_train <- model.matrix(target ~ ., data = train_df)[, -1, drop = FALSE]
  X_test  <- model.matrix(target ~ ., data = test_df)[, -1, drop = FALSE]
  X_test  <- align_to(X_test, colnames(X_train))
  
  y_train <- train_df$target
  y_test  <- test_df$target
  stopifnot(nrow(X_train) == length(y_train), nrow(X_test) == length(y_test),
            identical(colnames(X_train), colnames(X_test)))
  
  list(dtrain = xgb.DMatrix(X_train, label = y_train),
       X_test = X_test, y_test = y_test,
       spw = sum(y_train == 0) / sum(y_train == 1))
}

# model training ----
params <- list(
  booster = "gbtree",
  objective = "binary:logistic",
  eval_metric = "auc",
  max_depth = 3,
  eta = 0.05,
  subsample = 0.8,
  colsample_bytree = 0.8,
  min_child_weight = 3,
  gamma = 0,
  nthread = 1
)

set.seed(42)
folds <- createFolds(factor(train_df$target), k = 5, returnTrain = TRUE)
max_rounds <- 3000L

fold_auc <- vapply(folds, function(i) {
  fold <- prepare_pair(train_df[i, ], train_df[-i, ])
  fold_params <- params
  fold_params$scale_pos_weight <- fold$spw
  valid <- xgb.DMatrix(fold$X_test, label = fold$y_test)
  
  fit <- xgb.train(params = fold_params, data = fold$dtrain,
                   nrounds = max_rounds, evals = list(valid = valid), verbose = 0)
  attr(fit, "evaluation_log")$valid_auc
}, numeric(max_rounds))

mean_auc <- rowMeans(fold_auc)
best_rounds <- which.max(mean_auc)
cat("Selected rounds:", best_rounds, "| Mean CV AUC:",
    round(mean_auc[best_rounds], 4), "\n")

final <- prepare_pair(train_df, test_df)
dtrain <- final$dtrain
X_test <- final$X_test
y_test <- final$y_test
dtest <- xgb.DMatrix(X_test)
params$scale_pos_weight <- final$spw

set.seed(42)
model <- xgb.train(params = params, data = dtrain,
                   nrounds = best_rounds, verbose = 0)

# test evaluation -----------------------------------------------------
p_test    <- predict(model, dtest)
pred_test <- ifelse(p_test >= 0.5, 1L, 0L)
print(table(Pred = pred_test, True = y_test))
cat("Test Accuracy:", mean(pred_test == y_test), "\n")

pred_test_factor <- factor(if_else(p_test >= 0.5, "Sick", "Healthy"),
                           levels = c("Healthy", "Sick"))
y_test_factor <- factor(if_else(y_test == 1, "Sick", "Healthy"),
                        levels = c("Healthy", "Sick"))

conf_matrix <- confusionMatrix(pred_test_factor, y_test_factor, positive = "Sick")
print(conf_matrix)

roc_obj <- roc(y_test, p_test, levels = c(0, 1), direction = "<", quiet = TRUE)
cat("AUC Value:", auc(roc_obj), "\n")

plot(roc_obj, main = "XGBoost ROC Curve", col = "#2c3e50", lwd = 4)

# SHAP: global --------------------------------------------------------
shap_contrib <- predict(model, dtest, predcontrib = TRUE)
shap_score   <- as.data.frame(shap_contrib[, -ncol(shap_contrib)])

plot_data <- shap_score %>%
  mutate(index = row_number()) %>%
  pivot_longer(cols = -index, names_to = "column", values_to = "value")

feature_imp <- plot_data %>%
  group_by(column) %>%
  summarise(importance = mean(abs(value))) %>%
  arrange(desc(importance))

p_bar <- ggplot(feature_imp, aes(x = reorder(column, importance), y = importance)) +
  geom_bar(stat = "identity", fill = "#34495e") +
  coord_flip() +
  theme_minimal() +
  labs(title = "SHAP feature importance", x = "variables", y = "Mean |SHAP| (log-odds)")

ca_values <- as.data.frame(X_test) %>% mutate(index = row_number()) %>% select(index, ca)
dep_data <- plot_data %>%
  filter(column == "ca") %>%
  left_join(ca_values, by = "index")

p_dep <- ggplot(dep_data, aes(x = factor(ca), y = value)) +
  geom_hline(yintercept = 0, colour = "grey70") +
  geom_point(position = position_jitter(width = 0.12, height = 0, seed = 42),
             colour = "#3498db", alpha = 0.6) +
  stat_summary(fun = median, geom = "point", shape = 95, size = 10) +
  theme_minimal() +
  labs(title = "SHAP dependence on ca",
       x = "ca (number of major vessels)",
       y = "SHAP contribution (log-odds)",
       subtitle = "Black marks show group medians")

data_long_prep <- shap.prep(shap_contrib = as.data.frame(shap_score),
                            X_train = as.data.frame(X_test))
p_summary <- shap.plot.summary(data_long_prep) + ggtitle("SHAP Summary Plot")

# SHAP: individual patients -------------------------------------------
stopifnot(max(abs(plogis(rowSums(shap_contrib)) - p_test)) < 1e-5)

sick_rows <- which(y_test == 1L)
idx_list <- unique(c(head(sick_rows[order(abs(p_test[sick_rows] - 0.5))], 3),
                     sick_rows[2]))
idx_list <- idx_list[!is.na(idx_list)]

shap_plot_patient <- function(idx) {
  baseline <- shap_contrib[idx, ncol(shap_contrib)]
  vals <- shap_contrib[idx, -ncol(shap_contrib)]
  d <- data.frame(feature = names(vals), shap = as.numeric(vals))
  
  ggplot(d, aes(x = shap, y = reorder(feature, abs(shap)), fill = shap > 0)) +
    geom_col(width = 0.75) +
    geom_vline(xintercept = 0, colour = "grey30") +
    scale_fill_manual(values = c(`TRUE` = "#e74c3c", `FALSE` = "#3498db"),
                      guide = "none") +
    theme_minimal(base_size = 13) +
    labs(title = paste("SHAP contributions - Cleveland row", idx_test[idx]),
         subtitle = sprintf("Baseline %.1f%% | Model %.1f%% | Observed %s",
                            100 * plogis(baseline),
                            100 * p_test[idx],
                            ifelse(y_test[idx] == 1L, "Sick", "Healthy")),
         x = "Contribution to log-odds of Sick",
         y = NULL)
}

patient_plots <- lapply(idx_list, shap_plot_patient)

# output ----
plots <- c(list(p_bar, p_dep, p_summary), patient_plots)

if (interactive()) {
  for (p in plots) print(p)
}

pdf("plots.pdf", width = 12, height = 10)
tryCatch({
  plot(roc_obj, main = "XGBoost ROC Curve", col = "#2c3e50", lwd = 4)
  for (p in plots) print(p)
}, finally = dev.off())
