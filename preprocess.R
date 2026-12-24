library(caret)
library(dplyr)
library(tidyr)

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
  q1 <- quantile(x, 0.25, na.rm = TRUE)
  q3 <- quantile(x, 0.75, na.rm = TRUE)
  iqr_value <- q3 - q1
  
  c(
    lower = q1 - 3 * iqr_value,
    upper = q3 + 3 * iqr_value
  )
}

apply_cap <- function(x, bounds) {
  pmin(pmax(x, bounds["lower"]), bounds["upper"])
}

# 1. Load data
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

# Explicit numeric conversion
df$ca <- as.numeric(df$ca)
df$thal <- as.numeric(df$thal)

# 2. Create target before splitting
# This does not use information from other observations.
df <- df %>%
  mutate(
    target = factor(
      if_else(num > 0, 1, 0),
      levels = c(0, 1),
      labels = c("Healthy", "Sick")
    )
  ) %>%
  select(-num)

# 3. Split raw data before calculating preprocessing statistics
set.seed(42)

index <- createDataPartition(
  df$target,
  p = 0.75,
  list = FALSE
)

train_val_raw <- df[index, ]
final_test_raw <- df[-index, ]

# 4. Learn imputation values from training data only
median_ca <- median(train_val_raw$ca, na.rm = TRUE)
mode_thal <- get_mode(train_val_raw$thal)

# Apply the training-derived values to both datasets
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

# 5. Learn outlier bounds from training data only
outlier_cols <- c("trestbps", "chol", "thalach", "oldpeak")

cap_bounds <- lapply(
  train_val_raw[outlier_cols],
  get_cap_bounds
)

# Apply identical bounds to training and test data
for (column in outlier_cols) {
  train_val_raw[[column]] <-
    apply_cap(train_val_raw[[column]], cap_bounds[[column]])
  
  final_test_raw[[column]] <-
    apply_cap(final_test_raw[[column]], cap_bounds[[column]])
}

# 6. Convert categorical variables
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
        labels = c("< 120 mg/dl", "> 120 mg/dl")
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

train_val_raw <- convert_factors(train_val_raw)
final_test_raw <- convert_factors(final_test_raw)

# 7. Fit one-hot encoder on training data only
dummy_encoder <- dummyVars(
  target ~ .,
  data = train_val_raw,
  fullRank = TRUE
)

train_predictors <- predict(
  dummy_encoder,
  newdata = train_val_raw
) %>%
  as.data.frame()

test_predictors <- predict(
  dummy_encoder,
  newdata = final_test_raw
) %>%
  as.data.frame()

train_val_data <- train_predictors %>%
  mutate(target = train_val_raw$target)

final_test_data <- test_predictors %>%
  mutate(target = final_test_raw$target)

# 8. Cross-validation configuration
train_control <- trainControl(
  method = "cv",
  number = 5,
  classProbs = TRUE,
  summaryFunction = twoClassSummary,
  savePredictions = "final"
)